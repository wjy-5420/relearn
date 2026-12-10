"""Freeze recall-first per-class thresholds and evaluate the RT-DETRv2 diagnostic cohort."""

import argparse
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
import shutil
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from relearn.adapters.registry import build_dataset
from relearn.data.manifest import Manifest, load_config
from relearn.data.transforms import prepare
from train_rtdetrv2_s import (ROOT, SPEC, UPSTREAM_CONFIG, ValidationSamples, collate_validation,
                              git, restored_boxes, validation_records, verify_cohort)


def threshold_by_class(records, classes, counts, min_f1=0.0):
    _, _, details = counts(records, 0.0, classes)
    minima = {}
    support = Counter()
    ranked_by_class = {cls: [] for cls in classes} if min_f1 else None
    for (_, _, labels, _, predicted, scores), detail in zip(records, details):
        support.update(labels.tolist())
        if ranked_by_class is not None:
            matched = set(detail["tp_indices"])
            for index, (cls, score) in enumerate(zip(predicted, scores)):
                ranked_by_class[int(cls)].append((float(score), int(index in matched)))
        for index in detail["tp_indices"]:
            cls, score = int(predicted[index]), float(scores[index])
            minima[cls] = min(minima.get(cls, 1.0), score)
    disabled = float(np.nextafter(1.0, np.inf))
    if ranked_by_class is None:
        return {cls: minima.get(cls, disabled) for cls in classes}, support
    thresholds = {}
    for cls, predictions in ranked_by_class.items():
        thresholds[cls] = disabled
        if not predictions or not support[cls]:
            continue
        values = np.asarray(predictions)
        values = values[np.argsort(-values[:, 0], kind="stable")]
        ends = np.r_[np.flatnonzero(values[:-1, 0] != values[1:, 0]), len(values) - 1]
        tp = values[:, 1].cumsum()[ends]
        f1 = 2 * tp / (ends + 1 + support[cls])
        feasible = np.flatnonzero(f1 >= min_f1)
        if feasible.size:
            best = feasible[np.argmax(tp[feasible])]
            thresholds[cls] = float(values[ends[best], 0])
    return thresholds, support


def optimize_defect_recall(records, classes, counts, floor=0.70):
    from fractions import Fraction
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix, csr_matrix, vstack

    _, _, details = counts(records, 0.0, classes)
    support = Counter()
    by_class = {cls: [] for cls in classes}
    for (_, _, labels, _, predicted, scores), detail in zip(records, details):
        support.update(labels.tolist())
        matched = set(detail["tp_indices"])
        for index, (cls, score) in enumerate(zip(predicted, scores)):
            by_class[int(cls)].append((float(score), int(index in matched)))
    choices = []
    for cls, predictions in by_class.items():
        if not predictions:
            raise ValueError(f"Class {cls} has no Validation candidate to activate")
        values = np.asarray(predictions)
        values = values[np.argsort(-values[:, 0], kind="stable")]
        indices = np.r_[np.flatnonzero(values[:-1, 0] != values[1:, 0]), len(values) - 1]
        tp = values[:, 1].cumsum()[indices].astype(int)
        # Increasing recall only changes at a TP. For the same TP count, retain
        # the highest score and smallest FP count, including tied predictions.
        useful = np.r_[True, np.diff(tp) > 0]
        for i, true in zip(indices[useful], tp[useful]):
            choices.append((cls, float(values[i, 0]), int(true), int(i + 1 - true)))

    indices = {cls: i for i, cls in enumerate(classes)}
    columns = len(choices)
    one_per_class = coo_matrix((np.ones(columns),
                                ([indices[c] for c, *_ in choices], np.arange(columns))),
                               shape=(len(classes), columns)).tocsr()
    ratio = Fraction(str(floor))
    tp = np.array([x[2] for x in choices])
    fp = np.array([x[3] for x in choices])
    defect = np.array([x[2] if x[0] < 37 else 0 for x in choices])
    surplus = (2 * ratio.denominator - ratio.numerator) * tp - ratio.numerator * fp
    target = ratio.numerator * sum(support.values())
    matrix = vstack((one_per_class, csr_matrix(surplus.reshape(1, -1))), format="csr")
    lb, ub = [1] * len(classes) + [target], [1] * len(classes) + [np.inf]

    def solve(objective, constraints):
        result = milp(objective, integrality=np.ones(columns), bounds=Bounds(0, 1),
                      constraints=constraints, options={"mip_rel_gap": 0.0})
        if not result.success:
            raise ValueError(f"Cannot certify threshold optimum: {result.message}")
        return result.x > .5

    first = solve(-defect, LinearConstraint(matrix, lb, ub))
    best_defect_tp = int(defect[first].sum())
    matrix = vstack((matrix, csr_matrix(defect.reshape(1, -1))), format="csr")
    second = solve(fp, LinearConstraint(matrix, lb + [best_defect_tp], ub + [best_defect_tp]))
    thresholds = {choices[i][0]: choices[i][1] for i in np.flatnonzero(second)}
    if set(thresholds) != set(classes) or surplus[second].sum() < target or defect[second].sum() != best_defect_tp:
        raise ValueError("Solver result violates the exact integer constraints")
    info = {"validation_defect_tp_optimum": best_defect_tp,
            "validation_defect_gt": sum(support[c] for c in classes if c < 37),
            "validation_fp_at_optimum": int(fp[second].sum()), "solver": "SciPy HiGHS MILP, zero optimality gap"}
    return dict(sorted(thresholds.items())), support, info


def filter_at(records, thresholds):
    values = np.asarray(list(thresholds.values()), dtype=np.float64)
    for g, gt, labels, boxes, predicted, scores in records:
        mask = scores >= values[predicted]
        yield g, gt, labels, boxes[mask], predicted[mask], scores[mask]


def measure_speed(model, post, test, device, thresholds, checkpoint, load_seconds, benchmark):
    selected = np.linspace(0, len(test) - 1, 50, dtype=int).tolist()
    batch_geometry = None
    source = test.adapter.source

    def prep(index):
        nonlocal batch_geometry
        record = source.records[index]
        with Image.open(record.image_path) as original:
            raw = original.convert("RGB")
        pixels, _, _, batch_geometry = prepare(raw, None, np.empty((0, 4), dtype=np.float32),
                                               record, source.manifest.config)
        return torch.from_numpy(pixels).unsqueeze(0).to(device)

    def postprocess(raw):
        prediction, = post(raw, torch.full((1, 2), 448, device=device))
        boxes = restored_boxes(prediction["boxes"], batch_geometry)
        keep = np.flatnonzero((boxes[:, 2:] > boxes[:, :2]).all(axis=1))[:100]
        labels = prediction["labels"].cpu().numpy()[keep]
        scores = prediction["scores"].cpu().numpy()[keep]
        active = scores >= np.asarray(list(thresholds.values()))[labels]
        return boxes[keep][active], labels[active], scores[active]

    return benchmark(model, selected, input_ids=[source.records[i].image_id for i in selected],
                     preprocess=prep, postprocess=postprocess, device=device, batch_size=1, warmup=10,
                     repetitions=len(selected), checkpoint=checkpoint, model_load_seconds=load_seconds)


def write_json(path, value):
    from mv_analysis.experiments.contracts import atomic_json

    atomic_json(path, value)


def classify_errors(record, ranked, detail, thresholds, iou_matrix):
    _, gt, labels, boxes, predicted, scores = record
    _, _, _, raw_boxes, raw_labels, raw_scores = ranked
    ious = iou_matrix(boxes, gt)
    raw_ious = iou_matrix(raw_boxes, gt)
    for j in detail["fn_indices"]:
        cls = int(labels[j])
        same = predicted == cls
        if thresholds[cls] > 1:
            reason = "class_disabled"
        elif np.any(same & (ious[:, j] >= .5)):
            reason = "assignment_conflict"
        elif np.any((raw_labels == cls) & (raw_ious[:, j] >= .5) & (raw_scores < thresholds[cls])):
            reason = "below_threshold"
        elif np.any(ious[:, j] >= .5):
            reason = "wrong_class_overlap"
        elif np.any(same & (ious[:, j] >= .1)):
            reason = "localization"
        else:
            reason = "no_close_detection"
        yield "false_negatives", cls, gt[j], None, reason
    for i in detail["fp_indices"]:
        cls = int(predicted[i])
        same = labels == cls
        if np.any(same & (ious[i] >= .5)):
            reason = "duplicate_or_conflict"
        elif np.any(ious[i] >= .5):
            reason = "wrong_class_overlap"
        elif np.any(same & (ious[i] >= .1)):
            reason = "localization"
        else:
            reason = "no_matching_gt"
        yield "false_positives", cls, boxes[i], float(scores[i]), reason


def galleries(output, records, ranked, details, source, names, thresholds, iou_matrix):
    from contextlib import ExitStack

    index = {}
    summary = {}
    with ExitStack() as stack:
        writers = {}
        for kind in ("false_negatives", "false_positives"):
            folder = output / kind
            (folder / "overlays").mkdir(parents=True)
            writer = csv.writer(stack.enter_context((folder / "boxes.csv").open("w", newline="", encoding="utf-8")))
            writer.writerow(["image_id", "class_id", "class_name", "score", "x0", "y0", "x1", "y1", "reason"])
            index[kind] = []
            summary[kind] = Counter()
            writers[kind] = writer

        for record, raw, detail in zip(records, ranked, details):
            image_id = detail["image_id"]
            grouped = {"false_negatives": [], "false_positives": []}
            for kind, cls, box, score, reason in classify_errors(record, raw, detail, thresholds, iou_matrix):
                writers[kind].writerow([image_id, cls, names[cls], score, *[float(x) for x in box], reason])
                summary[kind][reason] += 1
                grouped[kind].append((cls, box, score, reason))
            if not any(grouped.values()):
                continue
            with Image.open(source[image_id].image_path) as original:
                thumbnail = original.convert("RGB")
            width, height = thumbnail.size
            thumbnail.thumbnail((432, 432))
            sx, sy = thumbnail.width / width, thumbnail.height / height
            def coords(box):
                return [float(box[0]) * sx, float(box[1]) * sy, float(box[2]) * sx, float(box[3]) * sy]
            for kind, errors in grouped.items():
                if not errors:
                    continue
                view = thumbnail.copy()
                draw = ImageDraw.Draw(view)
                for box in record[1]:
                    draw.rectangle(coords(box), outline="#52e39b", width=2)
                for cls, box, score, reason in errors[:20]:
                    region = coords(box)
                    draw.rectangle(region, outline="#ff5454", width=2)
                    label = f"{cls}" if score is None else f"{cls} {score:.2f}"
                    draw.text((region[0], max(0, region[1] - 12)), label, fill="white", stroke_width=1, stroke_fill="black")
                fn = f"{image_id}.jpg"
                view.save(output / kind / "overlays" / fn, quality=84)
                index[kind].append((fn, image_id, len(errors), Counter(item[3] for item in errors)))

    for kind, entries in index.items():
        folder = output / kind
        pages = (len(entries) + 95) // 96
        links = " · ".join(f'<a href="page_{n+1:03}.html">{n+1}</a>' for n in range(pages))
        header = ('<!doctype html><meta charset="utf-8"><title>RT-DETRv2 진단 검토</title>'
                  '<style>body{font:16px system-ui;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}img{width:100%}figure{margin:0}</style>')
        (folder / "index.html").write_text(header + f"<h1>{kind}</h1><p>{len(entries)}장. {links}</p>"
            "<p>녹색은 정답, 빨간색은 오류 후보입니다. 이미지에는 최대 20건, boxes.csv에는 모든 오류를 기록했습니다.</p>", encoding="utf-8")
        for n in range(pages):
            items = []
            for fn, image_id, number, reasons in entries[n*96:(n+1)*96]:
                caption = escape(f"{image_id} · {number} · {dict(reasons)}")
                items.append(f'<figure><a href="overlays/{fn}"><img loading="lazy" src="overlays/{fn}"></a><figcaption>{caption}</figcaption></figure>')
            (folder / f"page_{n+1:03}.html").write_text(header + f'<p><a href="index.html">목록</a> · {links}</p><main>' +
                                                         "".join(items) + "</main>", encoding="utf-8")
    return {k: {"images": len(index[k]), "reasons": dict(v)} for k, v in summary.items()}


def check_existing_galleries(output, totals):
    result = {}
    for kind, metric in (("false_negatives", "fn"), ("false_positives", "fp")):
        folder = output / kind
        image_ids = set()
        reasons = Counter()
        with (folder / "boxes.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                reasons[row["reason"]] += 1
                image_ids.add(row["image_id"])
        images = {path.stem for path in (folder / "overlays").glob("*.jpg")}
        if sum(reasons.values()) != totals[metric] or images != image_ids or not (folder / "index.html").is_file():
            raise ValueError(f"Previously generated {kind} does not match this Test evaluation")
        result[kind] = {"images": len(images), "reasons": dict(reasons)}
    return result


def figures(output, names, per, val_per, confusion):
    labels = [f"{i:02d} {names[i]}" for i in names]
    positions = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.barh(positions, [per[str(i)]["recall"] for i in names], height=.68, label="Test recall", color="#9dc6e0")
    ax.barh(positions, [per[str(i)]["f1"] for i in names], height=.36, label="Test F1", color="#16547d")
    ax.scatter([val_per[str(i)]["recall"] for i in names], positions, s=14, color="#d35400", label="Validation recall")
    ax.set(yticks=positions, yticklabels=labels, xlim=(0, 1.05), xlabel="Score", title="RT-DETRv2-S diagnostic | recall-first thresholds")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(output / "class_recall_f1.png", dpi=180)
    plt.close(fig)
    from matplotlib.colors import LogNorm
    matrix = np.asarray(confusion["matrix"])
    fig, ax = plt.subplots(figsize=(13, 12))
    picture = ax.imshow(np.ma.masked_equal(matrix, 0), norm=LogNorm(vmin=1, vmax=max(2, matrix.max())), cmap="Blues")
    ticks = [f"{i:02d}" for i in names] + ["BG"]
    ax.set(xticks=np.arange(len(ticks)), yticks=np.arange(len(ticks)), xticklabels=ticks, yticklabels=ticks,
           xlabel="Predicted class", ylabel="Ground-truth class", title="RT-DETRv2-S diagnostic | Test confusion counts")
    ax.tick_params(labelsize=7)
    fig.colorbar(picture, ax=ax, label="Count (log scale)")
    fig.tight_layout()
    fig.savefig(output / "test_confusion.png", dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--data-config", type=Path, default=ROOT / "project/configs/data.47.local.json")
    ap.add_argument("--mv-root", type=Path, default=ROOT.parent / "MV")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reuse-completed-galleries", action="store_true")
    policy_group = ap.add_mutually_exclusive_group()
    policy_group.add_argument("--min-validation-f1", type=float, default=0.0)
    policy_group.add_argument("--min-validation-micro-f1", type=float, default=0.0)
    ap.add_argument("--skip-galleries", action="store_true")
    args = ap.parse_args()
    if not (0 <= args.min_validation_f1 <= 1 and 0 <= args.min_validation_micro_f1 <= 1) or (
        args.skip_galleries and args.reuse_completed_galleries
    ):
        ap.error("Invalid F1 floor or gallery options")
    sys.path[:0] = [str(args.upstream.resolve() / "rtdetrv2_pytorch"), str(args.mv_root.resolve())]
    from src.core import YAMLConfig
    from mv_analysis.experiments.benchmark import benchmark
    from mv_analysis.experiments.contracts import digest, file_sha256
    from mv_analysis.experiments.detection import coco_metrics, confusion, counts, iou_matrix
    from mv_analysis.experiments.training_storage import require_training_space

    output = args.output.resolve()
    require_training_space(output, {}, "startup")
    output.mkdir(parents=True, exist_ok=args.reuse_completed_galleries)
    if git(args.upstream, "rev-parse", "HEAD") != SPEC["commit"] or git(args.upstream, "status", "--porcelain"):
        raise ValueError("Pinned clean upstream required")
    manifest = Manifest.read(load_config(args.data_config))
    verify_cohort(manifest)
    if manifest.config.get("crop_to_roi") or len(manifest.select("val")) != 4500 or len(manifest.select("test")) != 4500:
        raise ValueError("Expected full-frame diagnostic cohort")
    manifest.config["diagnostic_unverified_detection_targets"] = True
    source_config = json.loads((args.checkpoint.parent / "config.json").read_text())
    artifacts = json.loads((args.checkpoint.parent / "artifacts.json").read_text())["checkpoints"]
    sha = file_sha256(args.checkpoint)
    if not any(entry["sha256"] == sha and entry["role"] == "best_validation" for entry in artifacts):
        raise ValueError("Checkpoint does not match the recorded best-Validation artifact")
    if source_config["manifest_sha256"] != manifest.digest:
        raise ValueError("Manifest differs from training")
    if source_config["class_mapping_sha256"] != file_sha256(manifest.config["class_map"]):
        raise ValueError("Class map differs from training")
    device = torch.device(args.device)
    start = time.perf_counter()
    cfg = YAMLConfig(str(args.upstream / UPSTREAM_CONFIG), num_classes=47, remap_mscoco_category=False,
                     eval_spatial_size=[448, 448], PResNet={"pretrained": False})
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = cfg.model
    model.load_state_dict(state["ema"]["module"])
    model = model.to(device).eval()
    post = cfg.postprocessor.to(device).eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - start
    epoch = state["last_epoch"] + 1
    del state
    def dataset(split):
        adapter = build_dataset("rtdetrv2_s", manifest, split)
        return ValidationSamples(adapter, list(range(len(adapter))))
    def predict(data):
        return list(validation_records(model, post, DataLoader(data, batch_size=2, collate_fn=collate_validation),
                                       device, check_roundtrip=False))

    val = dataset("val")
    names = {i: entry["name"] for i, entry in sorted(val.adapter.source.classes.classes.items())}
    class_names = {name: i for i, name in names.items()}
    require_training_space(output, {}, "Validation")
    print("Validation inference", flush=True)
    val_ranked = predict(val)
    solver_info = None
    if args.min_validation_micro_f1:
        thresholds, support, solver_info = optimize_defect_recall(
            val_ranked, names, counts, args.min_validation_micro_f1
        )
    else:
        thresholds, support = threshold_by_class(val_ranked, names, counts, args.min_validation_f1)
    val_totals, val_per, _ = counts(list(filter_at(val_ranked, thresholds)), 0, names)
    active = [i for i in names if thresholds[i] <= 1]
    if solver_info:
        assert len(active) == len(names) and val_totals["f1"] >= args.min_validation_micro_f1
        assert sum(val_per[str(i)]["tp"] for i in names if i < 37) == solver_info["validation_defect_tp_optimum"]
        assert val_totals["fp"] == solver_info["validation_fp_at_optimum"]
        assert all(val_per[str(i)]["tp"] + val_per[str(i)]["fp"] > 0 for i in names)
    elif args.min_validation_f1:
        assert all(val_per[str(i)]["f1"] >= args.min_validation_f1 for i in active)
    else:
        unrestricted, val_max, _ = counts(val_ranked, 0, names)
        assert val_totals["tp"] == unrestricted["tp"]
        assert all(val_per[str(i)]["tp"] == val_max[str(i)]["tp"] for i in names)
    thresholds_data = {
        "rule": "highest threshold attaining maximum validation recall per class; IoU 0.50; >= threshold",
        "source_split": "validation", "validation_ids_sha256": digest(sorted(r[0]["image_id"] for r in val_ranked)),
        "checkpoint_sha256": sha, "thresholds": thresholds, "validation_gt_boxes": dict(support),
        "validation_micro": val_totals,
    }
    if args.min_validation_f1:
        thresholds_data.update(
            rule="per class: maximize Validation recall subject to Validation F1 floor; highest threshold on tie",
            min_validation_f1=args.min_validation_f1, active_class_ids=active,
            disabled_class_ids=[i for i in names if i not in active], validation_per_class=val_per,
        )
    if solver_info:
        thresholds_data.update(
            rule="maximize Validation defect TP subject to global Micro F1 floor and >=1 prediction per class; minimize total FP on tie",
            min_validation_micro_f1=args.min_validation_micro_f1, active_class_ids=active,
            validation_per_class=val_per, optimization=solver_info,
        )
    if thresholds_data["validation_ids_sha256"] != source_config["evaluation_ids_sha256"]["validation"]:
        raise ValueError("Validation image IDs differ from training contract")
    if args.reuse_completed_galleries and json.loads((output / "thresholds.json").read_text()) != json.loads(
        json.dumps(thresholds_data)
    ):
        raise ValueError("Previously generated galleries used a different threshold policy")
    write_json(output / "thresholds.json", thresholds_data)
    del val_ranked
    print(f"Thresholds frozen; Validation recall {val_totals['recall']:.4f}", flush=True)
    require_training_space(output, {}, "final Test evaluation")
    test = dataset("test")
    ranked = predict(test)
    if digest(sorted(r[0]["image_id"] for r in ranked)) != source_config["evaluation_ids_sha256"]["test"]:
        raise ValueError("Test image IDs differ from training contract")
    filtered = list(filter_at(ranked, thresholds))
    test_totals, per, details = counts(filtered, 0, names)
    matrix = confusion(filtered, 0, class_names)
    ap_scores = coco_metrics(ranked, class_names)
    print("Test metrics computed; measuring speed", flush=True)
    speed = measure_speed(model, post, test, device, thresholds, args.checkpoint, load_seconds, benchmark)
    write_json(output / "speed.json", speed)
    figures(output, names, per, val_per, matrix)
    errors = None
    if not args.skip_galleries:
        print("Checking local error galleries" if args.reuse_completed_galleries else "Writing local error galleries", flush=True)
        require_training_space(output, {}, "error galleries")
        if args.reuse_completed_galleries:
            errors = check_existing_galleries(output, test_totals)
        else:
            errors = galleries(output, filtered, ranked, details,
                               {record.image_id: record for record in test.adapter.source.records}, names, thresholds, iou_matrix)
    unsupported = Counter(int(i) for _, _, labs, *_ in ranked for i in labs)
    metrics = {"evaluation_mode": "diagnostic_unverified_normal_boxes", "checkpoint_epoch": epoch, "checkpoint_sha256": sha,
               "test_images": len(test), "test_unverified_normal_boxes": sum(r.detection_target_review_required for r in test.adapter.source.records),
               "micro": test_totals, "macro_f1": float(np.mean([per[str(i)]["f1"] for i in names if unsupported[i]])),
               "per_class": per, "coco": ap_scores, "errors": errors}
    if solver_info:
        tp, fp, fn = (sum(per[str(i)][key] for i in names if i < 37) for key in ("tp", "fp", "fn"))
        metrics["defect_micro"] = {
            "tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        }
        metrics["optimization"] = solver_info
    if args.min_validation_f1:
        tp, fp, fn = (sum(per[str(i)][key] for i in active) for key in ("tp", "fp", "fn"))
        metrics.update(active_class_ids=active, active_class_micro={
            "tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        })
    write_json(output / "metrics.json", metrics)
    with (output / "class_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_id", "class_name", "threshold", "validation_recall", "test_gt", "precision", "recall", "f1", "tp", "fp", "fn", "threshold_status", "validation_f1"])
        for i, name in names.items():
            v = per[str(i)]
            writer.writerow([i, name, thresholds[i], val_per[str(i)]["recall"], unsupported[i],
                             *[v[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")],
                             "active" if i in active else "disabled", val_per[str(i)]["f1"]])
    report(output, metrics, thresholds_data, per, names, unsupported, speed)
    print(f"Report: {output / 'report.md'}", flush=True)


def report(output, metrics, threshold_data, per, names, support, speed):
    total, coco = metrics["micro"], metrics["coco"]
    selection = threshold_data["validation_micro"]
    floor = threshold_data.get("min_validation_f1")
    micro_floor = threshold_data.get("min_validation_micro_f1")
    if micro_floor is not None:
        rule = (f"47클래스를 모두 활성화하고 Validation 전체 Micro F1 {micro_floor:.0%} 이상에서 "
                "불량 37클래스의 리콜을 최대화했다. 불량 정검 수 동률에서는 전체 오검이 가장 적은 해를 선택했다.")
        opt = threshold_data["optimization"]
        defect = metrics["defect_micro"]
        coverage = [
            f"- Validation 전체 Micro F1 **{selection['f1']:.2%}**. 불량 리콜 "
            f"**{opt['validation_defect_tp_optimum'] / opt['validation_defect_gt']:.2%}**.",
            f"- Test 불량 37클래스 리콜 **{defect['recall']:.2%}**, 정밀도 **{defect['precision']:.2%}**, "
            f"F1 **{defect['f1']:.2%}**. 정검 {defect['tp']:,}, 오검 {defect['fp']:,}, 미검 {defect['fn']:,}.",
            "- F1 하한은 Validation의 선택 제약이다. Test 결과로 임계값을 조정하지 않았다.",
        ]
    elif floor is None:
        rule = "클래스마다 Validation에서 리콜이 최대인 가장 높은 임계값을 선택했다."
        coverage = []
    else:
        rule = (f"클래스마다 Validation F1 {floor:.0%} 이상인 임계값 중 리콜이 가장 높은 값을 선택하고, "
                "동률이면 높은 값을 사용했다. 만족하는 임계값이 없는 클래스는 예측을 비활성화했다.")
        active = metrics["active_class_micro"]
        coverage = [
            f"- 활성 클래스 **{len(metrics['active_class_ids'])}/{len(names)}개**. 활성 클래스만의 Test "
            f"리콜 **{active['recall']:.2%}**, 정밀도 **{active['precision']:.2%}**, F1 **{active['f1']:.2%}**.",
            "- 47클래스 전체 지표에는 비활성 클래스의 미검도 포함한다. F1 하한은 Validation 선택 조건이다.",
        ]
    speed_lines = []
    for key, title in (("model_only", "모델 forward"), ("end_to_end", "이미지 읽기·전처리·forward·후처리")):
        item = speed[key]
        speed_lines.append(f"| {title} | {item['p50_ms']:.2f} | {item['p95_ms']:.2f} | {item['fps']:.1f} |")
    lines = [
        "# RT-DETRv2-S 47클래스 진단 Test 요약", "",
        f"Validation 최고 체크포인트는 **{metrics['checkpoint_epoch']}번째 에포크**다. "
        f"Test {metrics['test_images']:,}장 중 정상 박스 {metrics['test_unverified_normal_boxes']:,}장은 독립 미승인 MV 주석을 사용했다. "
        "정상 클래스 수치는 진단 비교에만 사용한다.", "",
        "## 임계값과 Test 지표", "",
        f"{rule} 검출 매칭은 IoU 0.50과 클래스 일치 기준을 사용하며, Test에는 임계값을 고정했다. "
        "COCO mAP는 클래스로 나누어 고정 임계값을 적용하기 전의 점수 순위 예측으로 계산했다.", "",
        f"- Validation micro recall **{selection['recall']:.2%}**, precision **{selection['precision']:.2%}**.",
        f"- Test micro recall **{total['recall']:.2%}**, precision **{total['precision']:.2%}**, F1 **{total['f1']:.2%}**, macro F1 **{metrics['macro_f1']:.2%}**.",
        f"- Test TP **{total['tp']:,}**, 미검 **{total['fn']:,}**, 오검 **{total['fp']:,}**.",
        f"- Test mAP@50–95 **{coco['map50_95']:.2%}**, mAP@50 **{coco['map50']:.2%}**.", *coverage, "",
        "## 속도", "",
        f"FP32, batch 1, 448×448, Test 표본 {speed['repetitions']}장, warmup {speed['warmup']}회. "
        f"장치 {speed['hardware']['selected_gpu']['name'] if speed['device'].startswith('cuda') else speed['hardware']['cpu']}. "
        "학습·지표 계산·갤러리 저장 시간은 속도 측정에서 제외했다.", "",
        "| 범위 | p50 ms | p95 ms | FPS |", "|---|---:|---:|---:|", *speed_lines, "",
        "## 클래스별 결과", "",
        "| ID | 클래스 | 임계값 | Test GT | Precision | Recall | F1 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for i, name in names.items():
        v = per[str(i)]
        threshold = threshold_data["thresholds"][i]
        threshold_text = f"{threshold:.6f}" if threshold <= 1 else "비활성"
        lines.append(f"| {i} | {name} | {threshold_text} | {support[i]} | "
                     f"{v['precision']:.2%} | {v['recall']:.2%} | {v['f1']:.2%} |")
    lines += ["", "## 제출용 집계 그래프", "", "- [클래스별 리콜과 F1](class_recall_f1.png)",
              "- [Test 오분류 행렬](test_confusion.png)", "", "## 로컬 오류 검토", ""]
    for k, title in ((("false_negatives", "미검"), ("false_positives", "오검")) if metrics["errors"] else ()):
        part = metrics["errors"][k]
        reason_names = {
            "class_disabled": "정책에 따른 클래스 비활성",
            "assignment_conflict": "일대일 매칭 경합", "below_threshold": "클래스 임계값 미달",
            "wrong_class_overlap": "다른 클래스로 검출", "localization": "위치 오차",
            "no_close_detection": "근접한 검출 없음", "duplicate_or_conflict": "중복 또는 매칭 경합",
            "no_matching_gt": "대응 정답 박스 없음",
        }
        groups = ", ".join(f"{reason_names[key]} {count:,}건"
                           for key, count in sorted(part["reasons"].items(), key=lambda t: -t[1]))
        lines.append(f"- [{title} 갤러리]({k}/index.html) {part['images']:,}장. {groups}.")
    for key, title in (("fn", "미검"), ("fp", "오검")):
        highest = sorted(names, key=lambda i: (-per[str(i)][key], i))[:5]
        groups = ", ".join(f"`{names[i]}` {per[str(i)][key]:,}건" for i in highest)
        lines.append(f"- {title} 건수가 많은 클래스 상위 5개는 {groups}다.")
    unsupported_recall = [names[i] for i in names if support[i] and not per[str(i)]["tp"]]
    if unsupported_recall:
        lines.append(f"- Test에서 매칭에 성공한 박스가 없는 클래스는 {', '.join(unsupported_recall)}이다.")
    if metrics["errors"]:
        lines.extend(["", "오류 사유는 박스 겹침과 클래스, 점수에 따라 분류한 검토 단서다. "
                      "제품 외형, 반사, 주석 범위의 영향은 원본과 대조해 판단해야 한다. "
                      "갤러리에는 실제 이미지가 포함되므로 집계 그래프와 구분해 로컬에 보관한다."])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    submission = output / "submission"
    submission.mkdir(exist_ok=True)
    shareable = [
        line.replace("[미검 갤러리](false_negatives/index.html)", "미검 이미지")
            .replace("[오검 갤러리](false_positives/index.html)", "오검 이미지")
        for line in lines
    ]
    (submission / "report.md").write_text("\n".join(shareable) + "\n", encoding="utf-8")
    for name in ("class_recall_f1.png", "test_confusion.png"):
        shutil.copy2(output / name, submission / name)


if __name__ == "__main__":
    main()
