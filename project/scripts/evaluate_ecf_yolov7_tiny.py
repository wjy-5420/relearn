"""Evaluate a completed ECF diagnostic run with item-level score thresholds."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from evaluate_rtdetrv2_diagnostic import classify_errors, filter_at
from train_ecf_yolov7_tiny import (HYP, MODEL_ID, ROOT, SPEC, VARIANT, Manifest,
                                  build_dataset, git, load_config, predictions, verify_cohort)


def metrics(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1), f1=2*tp / max(2*tp+fp+fn, 1))


def calibrate(records, details, items, floor):
    support = Counter()
    points = defaultdict(Counter)
    hits = defaultdict(Counter)
    for (_, _, labels, _, predicted, scores), detail in zip(records, details, strict=True):
        support.update(items[int(cls)] for cls in labels)
        for idx, (cls, score) in enumerate(zip(predicted, scores, strict=True)):
            points[items[int(cls)]][float(score)] += 1
        for idx in detail["tp_indices"]:
            hits[items[int(predicted[idx])]][float(scores[idx])] += 1
    selected = {}
    for item in sorted(set(items.values())):
        tp = fp = 0
        candidates = [dict(threshold=1.0, **metrics(0, 0, support[item]))]
        for threshold in sorted(points[item], reverse=True):
            tp += hits[item][threshold]
            fp += points[item][threshold] - hits[item][threshold]
            candidates.append(dict(threshold=threshold, **metrics(tp, fp, support[item]-tp)))
        eligible = [p for p in candidates if p["f1"] >= floor]
        order = ("recall", "f1", "threshold") if eligible else ("f1", "recall", "threshold")
        selected[item] = dict(max(eligible or candidates, key=lambda p: tuple(p[key] for key in order)),
                              meets_floor=bool(eligible))
    return selected


def aggregate(per, group):
    return metrics(*(sum(per[str(i)][key] for i in group) for key in ("tp", "fp", "fn")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--data-config", type=Path, default=ROOT / "project/configs/data.47.local.json")
    p.add_argument("--upstream", type=Path, default=ROOT / "workspace/third_party/ecf_yolov7_tiny")
    p.add_argument("--mv-root", type=Path, default=ROOT.parent / "MV")
    a = p.parse_args()
    sys.path[:0] = [str(a.upstream.resolve()), str(a.mv_root.resolve())]
    import train as official
    from utils.general import non_max_suppression
    from mv_analysis.experiments.contracts import atomic_json, digest, file_sha256
    from mv_analysis.experiments.detection import coco_metrics, counts, iou_matrix
    from mv_analysis.experiments.training_storage import require_training_space

    require_training_space(a.output, {}, "startup")
    run = json.loads((a.run / "run.json").read_text())
    config_path = a.run / "config.json"
    conf = json.loads(config_path.read_text())
    if (run["evidence"] != "Full training and diagnostic Validation" or not run["training_executed"]
            or file_sha256(config_path) != run["config_sha256"]):
        raise ValueError("Expected verified completed diagnostic training")
    selection = json.loads((a.run / f"selection_{conf['epochs']-1:04d}.json").read_text())
    artifact = selection["checkpoint"]
    checkpoint = a.run / Path(artifact["path"]).name
    if file_sha256(checkpoint) != artifact["sha256"]:
        raise ValueError("Best checkpoint SHA mismatch")
    if git(a.upstream, "rev-parse", "HEAD") != SPEC["commit"] or git(a.upstream, "status", "--porcelain"):
        raise ValueError("Expected pinned clean upstream")
    manifest = Manifest.read(load_config(a.data_config))
    verify_cohort(manifest)
    if (manifest.digest != conf["manifest_sha256"] or manifest.config.get("crop_to_roi")
            or file_sha256(manifest.config["class_map"]) != conf["class_mapping_sha256"]
            or digest([(r.image_id, r.annotations) for r in manifest.records]) != conf["annotation_sha256"]):
        raise ValueError("Manifest, annotation or class map differs from training")
    manifest.config["diagnostic_unverified_detection_targets"] = True
    model = official.Model(str(a.upstream / VARIANT), ch=3, nc=47,
                           anchors=yaml.safe_load((a.upstream / HYP).read_text()).get("anchors"))
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(state["ema"])
    del state
    device = torch.device("cuda")
    model = model.to(device).eval()
    a.output.mkdir(parents=True, exist_ok=False)

    def predict(split, contract_key):
        dataset = build_dataset(MODEL_ID, manifest, split, augment=False)
        source = {str(r.image_path): r for r in dataset.source.records}
        if digest(sorted(r.image_id for r in source.values())) != conf["evaluation_ids_sha256"][contract_key]:
            raise ValueError(f"{split} cohort mismatch")
        loader = DataLoader(dataset, batch_size=1, collate_fn=dataset.collate)
        ranked = []
        for i, row in enumerate(predictions(model, loader, device, source, non_max_suppression), 1):
            ranked.append(row)
            if i % 500 == 0:
                print(f"{split} {i}/{len(dataset)}", flush=True)
        return ranked, dataset.source

    require_training_space(a.output, {}, "Validation")
    val, source = predict("val", "validation")
    classes = source.classes.classes
    names = {i: e["name"] for i, e in sorted(classes.items())}
    items = {i: e["item"] for i, e in sorted(classes.items())}
    _, _, details = counts(val, 0, names)
    chosen = calibrate(val, details, items, .70)
    thresholds = {i: chosen[item]["threshold"] for i, item in items.items()}
    val_total, val_class, _ = counts(list(filter_at(val, thresholds)), 0, names)
    for item, point in chosen.items():
        assert aggregate(val_class, [i for i in items if items[i] == item])["f1"] == point["f1"]
    atomic_json(a.output / "thresholds.json", dict(source="validation", floor=.70,
                validation_ids_sha256=conf["evaluation_ids_sha256"]["validation"],
                checkpoint_sha256=artifact["sha256"], items=chosen, thresholds=thresholds))
    del val, details
    require_training_space(a.output, {}, "final Test")
    test, source = predict("test", "test")
    filtered = list(filter_at(test, thresholds))
    overall, per, details = counts(filtered, 0, names)
    by_id = {r.image_id: r for r in source.records}
    fields = "error_type image_id item class_id class_name class_kind score x0 y0 x1 y1 reason review_required".split()
    misses = []
    defects = [i for i, e in classes.items() if e["kind"] == "defect"]
    with (a.output / "error_list.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for row, raw, detail in zip(filtered, test, details, strict=True):
            image_id = detail["image_id"]
            for kind, cls, box, score, reason in classify_errors(row, raw, detail, thresholds, iou_matrix):
                fn = kind == "false_negatives"
                writer.writerow(["FN" if fn else "FP", image_id, items[cls], cls, names[cls],
                                 classes[cls]["kind"], score, *box.tolist(), reason,
                                 by_id[image_id].detection_target_review_required])
            for i in detail["tp_indices"]:
                if int(row[4][i]) in defects:
                    misses.append([image_id, int(row[4][i]), *row[3][i].tolist()])
    atomic_json(a.output / "matched_defect_predictions.json", misses)
    out = dict(overall=overall, defect=aggregate(per, defects), validation_overall=val_total,
               per_class=per, classes=classes,
               items={item: aggregate(per, [i for i in items if items[i] == item]) for item in chosen},
               defect_items={item: aggregate(per, [i for i in defects if items[i] == item]) for item in chosen},
               test_unverified=sum(r.detection_target_review_required for r in source.records),
               validation_unverified=sum(r.detection_target_review_required for r in manifest.select("val")),
               test_images=len(test), checkpoint_epoch=artifact["epoch"] + 1, checkpoint_sha256=artifact["sha256"],
               best_validation_map=selection["score"], training_hours=run["session_seconds"]/3600,
               coco=coco_metrics(test, {name: i for i, name in names.items()}))
    atomic_json(a.output / "metrics.json", out)


if __name__ == "__main__":
    main()
