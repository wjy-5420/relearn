"""Render Test error galleries using an existing frozen RT-DETRv2-S evaluation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from evaluate_rtdetrv2_diagnostic import filter_at, galleries, write_json
from train_rtdetrv2_s import (ROOT, SPEC, UPSTREAM_CONFIG, Manifest, ValidationSamples, build_dataset,
                              collate_validation, git, load_config, validation_records, verify_cohort)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, default=ROOT / "project/configs/data.47.local.json")
    parser.add_argument("--mv-root", type=Path, default=ROOT.parent / "MV")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    sys.path[:0] = [str(args.upstream.resolve() / "rtdetrv2_pytorch"), str(args.mv_root.resolve())]
    from mv_analysis.experiments.contracts import digest, file_sha256
    from mv_analysis.experiments.detection import counts, iou_matrix
    from mv_analysis.experiments.training_storage import require_training_space
    from src.core import YAMLConfig

    output = args.evaluation.resolve()
    destination = output / "galleries"
    if destination.exists():
        raise FileExistsError(destination)
    require_training_space(output, {}, "frozen Test replay")
    policy = json.loads((output / "thresholds.json").read_text())
    previous = json.loads((output / "metrics.json").read_text())
    checkpoint_hash = file_sha256(args.checkpoint)
    if checkpoint_hash != policy["checkpoint_sha256"] or checkpoint_hash != previous["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from the frozen evaluation")
    if git(args.upstream, "rev-parse", "HEAD") != SPEC["commit"] or git(args.upstream, "status", "--porcelain"):
        raise ValueError("Pinned clean upstream required")

    manifest = Manifest.read(load_config(args.data_config))
    verify_cohort(manifest)
    source_config = json.loads((args.checkpoint.parent / "config.json").read_text())
    if manifest.digest != source_config["manifest_sha256"] or manifest.config.get("crop_to_roi"):
        raise ValueError("Test manifest or image geometry differs from the recorded run")
    if file_sha256(manifest.config["class_map"]) != source_config["class_mapping_sha256"]:
        raise ValueError("Class map differs from training")
    if policy["source_split"] != "validation" or policy["validation_ids_sha256"] != source_config["evaluation_ids_sha256"]["validation"]:
        raise ValueError("Unexpected threshold provenance")
    manifest.config["diagnostic_unverified_detection_targets"] = True
    adapter = build_dataset("rtdetrv2_s", manifest, "test")
    source = {record.image_id: record for record in adapter.source.records}
    if digest(sorted(source)) != source_config["evaluation_ids_sha256"]["test"]:
        raise ValueError("Test IDs differ from training")
    thresholds = dict(sorted((int(key), value) for key, value in policy["thresholds"].items()))
    names = {i: entry["name"] for i, entry in sorted(adapter.source.classes.classes.items())}
    if set(names) != set(thresholds):
        raise ValueError("Frozen thresholds must cover all class IDs")
    loader = DataLoader(ValidationSamples(adapter, list(range(len(adapter)))),
                        batch_size=2, collate_fn=collate_validation)
    device = torch.device(args.device)
    cfg = YAMLConfig(str(args.upstream / UPSTREAM_CONFIG), num_classes=47, remap_mscoco_category=False,
                     eval_spatial_size=[448, 448], PResNet={"pretrained": False})
    model = cfg.model
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(state["ema"]["module"])
    del state
    model = model.to(device).eval()
    post = cfg.postprocessor.to(device).eval()
    print("Replaying Test with frozen thresholds", flush=True)
    ranked = list(validation_records(model, post, loader, device, check_roundtrip=False))
    filtered = list(filter_at(ranked, thresholds))
    totals, per_class, details = counts(filtered, 0, names)
    if totals != previous["micro"] or per_class != previous["per_class"]:
        raise ValueError("Replayed Test metrics differ from the recorded evaluation")
    del model, post, cfg
    print("GPU replay complete; rendering verified gallery rows on CPU", flush=True)
    require_training_space(output, {}, "error galleries")
    with TemporaryDirectory(prefix=".gallery-", dir=output) as work:
        staging = Path(work) / "galleries"
        errors = galleries(staging, filtered, ranked, details, source, names, thresholds, iou_matrix)
        for kind, key in (("false_negatives", "fn"), ("false_positives", "fp")):
            if sum(errors[kind]["reasons"].values()) != totals[key]:
                raise ValueError(f"Incomplete {kind} gallery")
        write_json(staging / "summary.json", {
            "checkpoint_sha256": checkpoint_hash, "thresholds_sha256": file_sha256(output / "thresholds.json"),
            "test_images": len(source), "totals": totals, "errors": errors,
            "errors_by_view": {kind: dict(Counter(source[d["image_id"]].view for d in details if d[key]))
                               for kind, key in (("false_negatives", "fn"), ("false_positives", "fp"))},
        })
        staging.rename(destination)
    print(destination, flush=True)


if __name__ == "__main__":
    main()
