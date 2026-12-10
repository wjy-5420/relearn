"""Run the official ECF-YOLOv7-tiny model/OTA training components on the Real-IAD cohort."""

from argparse import ArgumentParser
from contextlib import contextmanager
from itertools import islice
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.ops import box_convert
import yaml

from relearn.adapters.registry import build_dataset, build_loader
from relearn.data.manifest import Manifest, load_config
from relearn.data.transforms import Geometry
from train_rtdetrv2_s import verify_cohort


ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "ecf_yolov7_tiny"
SPEC = json.loads((ROOT / "project/configs/models.json").read_text())[MODEL_ID]
VARIANT = "cfg/training/ecf-yolov7-tiny.yaml"
HYP = "data/hyp.scratch.tiny.yaml"
AUGMENT = ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
           "flipud", "fliplr", "mosaic", "mixup", "copy_paste", "paste_in")
NMS = dict(conf_thres=0.001, iou_thres=0.65, multi_label=True)


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def to_images(images, device):
    if images.dtype != torch.uint8 or images.shape[1:] != (3, 448, 448):
        raise ValueError("Expected RGB uint8 NCHW batch at 448")
    return images.to(device).float().div_(255)


def geometry_for(shapes):
    (height, width), ((scale_y, scale_x), (pad_x, pad_y)) = shapes
    return Geometry(width, height, 0, 0, width, height, scale_x, scale_y, pad_x, pad_y, 448)


def sgd_for(model, hyp):
    groups = {"other": [], "weight": [], "bias": []}
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            key = "bias" if name == "bias" else (
                "weight" if name == "weight" and not isinstance(module, nn.BatchNorm2d) else "other"
            )
            groups[key].append(parameter)
    optimizer = torch.optim.SGD(groups["other"], lr=hyp["lr0"], momentum=hyp["momentum"], nesterov=True)
    optimizer.add_param_group({"params": groups["weight"], "weight_decay": hyp["weight_decay"]})
    optimizer.add_param_group({"params": groups["bias"]})
    return optimizer


@torch.inference_mode()
def predictions(model, loader, device, by_path, nms, *, roundtrip=False):
    model.eval()
    for images, targets, paths, shapes in loader:
        decoded = model(to_images(images, device))[0]
        if not torch.isfinite(decoded).all():
            raise ValueError("Nonfinite ECF Validation predictions")
        for i, path in enumerate(paths):
            record = by_path[path]
            geometry = geometry_for(shapes[i])
            ground = np.asarray([a["bbox"] for a in record.annotations], dtype=np.float32)
            labels = np.asarray([a["class_id"] for a in record.annotations], dtype=np.int64)
            if roundtrip:
                labeled = targets[targets[:, 0] == i]
                resized = box_convert(labeled[:, 2:], "cxcywh", "xyxy").numpy() * geometry.size
                np.testing.assert_allclose(geometry.inverse_boxes(resized), ground, atol=.002, rtol=0)
                np.testing.assert_array_equal(labeled[:, 1].numpy(), labels)
            result, = nms(decoded[i:i+1], **NMS)
            result = result.cpu().numpy()
            boxes = geometry.inverse_boxes(result[:, :4])
            keep = np.flatnonzero((boxes[:, 2:] > boxes[:, :2]).all(axis=1))[:100]
            image_info = dict(image_id=record.image_id, original_hw=(geometry.original_height, geometry.original_width))
            if roundtrip:
                probe, = nms(decoded[i:i+1], **(NMS | {"conf_thres": 1e-6}))
                probe_boxes = geometry.inverse_boxes(probe[:, :4].cpu().numpy())
                image_info.update(decoded_shape=list(decoded[i].shape),
                                  low_conf_probe_count=int((probe_boxes[:, 2:] > probe_boxes[:, :2]).all(axis=1).sum()))
            yield (image_info, ground, labels, boxes[keep], result[keep, 5].astype(np.int64), result[keep, 4])


@contextmanager
def storage_recording(recorder, storage_exhausted, report_disk_stop):
    recorder.start()
    try:
        yield
    except BaseException as error:
        disk_stop = storage_exhausted(error)
        try:
            recorder.finalize("INTERRUPTED" if disk_stop or isinstance(error, KeyboardInterrupt) else "FAILED",
                              evidence=str(error))
        except Exception as log_error:
            if not disk_stop or not storage_exhausted(log_error):
                raise
        if not disk_stop:
            raise
        report_disk_stop(error)


def run(args):
    from unittest.mock import patch

    upstream = args.upstream.resolve()
    if git(upstream, "rev-parse", "HEAD") != SPEC["commit"] or git(upstream, "status", "--porcelain"):
        raise ValueError(f"Expected clean official checkout at {SPEC['commit']}")
    sys.path[:0] = [str(upstream), str(args.mv_root.resolve())]
    import train as official

    from mv_analysis.experiments import ExperimentRecorder, contracts
    from mv_analysis.experiments.detection import coco_metrics
    from mv_analysis.experiments.training_storage import (
        prune_checkpoints, report_disk_stop, require_training_space, save_training_checkpoint, storage_exhausted,
    )

    if args.batch_size < 1 or args.epochs < 1 or (args.smoke and args.resume):
        raise ValueError("Positive batch/epochs required; smoke starts from initial weights")
    output = args.output.resolve()
    require_training_space(output, {}, "startup")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the official pinned OTA loss")
    device = torch.device("cuda")
    manifest = Manifest.read(load_config(args.data_config))
    verify_cohort(manifest)
    if manifest.config.get("crop_to_roi") or manifest.config.get("diagnostic_unverified_detection_targets"):
        raise ValueError("Use full frames; select unverified targets explicitly with --diagnostic")
    blocked = sum(r.detection_target_review_required for r in manifest.select("val"))
    if blocked and not (args.smoke or args.diagnostic):
        raise ValueError(f"Official validation requires {blocked} independently approved normal boxes; --diagnostic opts into MV approximations")
    manifest.config["diagnostic_unverified_detection_targets"] = args.diagnostic
    if any(not r.annotations for r in manifest.records):
        raise ValueError("Explicit original-frame annotations are required")
    train = build_loader(MODEL_ID, manifest, "train", args.batch_size, args.workers, augment=False)
    val = build_dataset(MODEL_ID, manifest, "val", augment=False)
    indices = list(range(len(val)))
    if args.smoke:
        records = val.source.records
        indices = [next(i for i, r in enumerate(records)
                        if r.image_label == cls and (args.diagnostic or not r.detection_target_review_required))
                   for cls in ((0, 1) if args.diagnostic else (1,))]
    validation = DataLoader(Subset(val, indices), batch_size=args.batch_size,
                            num_workers=args.workers, collate_fn=val.collate)
    by_path = {str(r.image_path): r for r in val.source.records}
    names = {entry["name"]: i for i, entry in train.dataset.source.classes.classes.items()}
    if set(names.values()) != set(range(47)):
        raise ValueError("Class names must cover canonical IDs 0–46")
    seed = int(manifest.config.get("seed", 42))
    official.init_seeds(seed)
    hyp = yaml.safe_load((upstream / HYP).read_text())
    hyp.update({key: 0.0 for key in AUGMENT})
    model = official.Model(str(upstream / VARIANT), ch=3, nc=47, anchors=hyp.get("anchors")).to(device)
    nl = model.model[-1].nl
    hyp["box"] *= 3 / nl
    hyp["cls"] *= 47 / 80 * 3 / nl
    hyp["obj"] *= (448 / 640) ** 2 * 3 / nl
    hyp["label_smoothing"] = 0.0
    model.nc, model.hyp, model.gr = 47, hyp, 1.0
    model.names = [name for name, _ in sorted(names.items(), key=lambda item: item[1])]
    optimizer = sgd_for(model, hyp)
    factor = official.one_cycle(1, hyp["lrf"], args.epochs)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    ema = official.ModelEMA(model)
    criterion = official.ComputeLossOTA(model)
    evaluation_ids = {name: contracts.digest(sorted(r.image_id for r in manifest.select(split)))
                      for name, split in (("validation", "val"), ("test", "test"))}
    repo = {"official_repo": SPEC["upstream"].removesuffix(".git"),
            "official_commit": SPEC["commit"], "model_family": "detection"}
    signature = dict(manifest=manifest.digest, class_map=contracts.file_sha256(manifest.config["class_map"]),
                     hyp=hyp, batch_size=args.batch_size, epochs=args.epochs, mode=args.diagnostic,
                     source=SPEC["commit"], seed=seed, variant=VARIANT)
    metadata = dict(
        experiment_id="ecf_yolov7_tiny_realiad_47", model_name=SPEC["name"], **repo,
        project_commit=git(ROOT, "rev-parse", "HEAD"), manifest_sha256=manifest.digest,
        annotation_sha256=contracts.digest([(r.image_id, r.annotations) for r in manifest.records]),
        class_mapping_sha256=signature["class_map"], evaluation_ids_sha256=evaluation_ids,
        evaluation_set_sha256=contracts.digest(evaluation_ids), split_version="realiad_10items_30000_seed42",
        crop_policy_version="original_full_letterbox_448",
        model_adapter_version=contracts.file_sha256(ROOT / "src/relearn/adapters/ecf_yolov7_tiny.py"),
        seed=seed, device=str(device), batch_size=args.batch_size, epochs=1 if args.smoke else args.epochs,
        optimizer="SGD, Nesterov, one update per batch", scheduler="official cosine + learning rate and momentum warmup",
        learning_rate=hyp["lr0"], input_resolution=[448, 448], normalization="RGB uint8 / 255 once",
        checkpoint_path=str(args.resume.resolve()) if args.resume else None,
        checkpoint_sha256=contracts.file_sha256(args.resume) if args.resume else None,
        data_kind="REAL", comparison_track="COMMON_INPUT", nms_policy=contracts.PROTOCOL["nms_policy"],
        reproduce_command=shlex.join([sys.executable, *sys.argv]), evaluation_mode="diagnostic" if args.diagnostic else "independent",
        unverified_validation_boxes=blocked, init="random", precision="FP32", smoke=args.smoke,
        variant=VARIANT, optimization_signature=contracts.digest(signature), nms=NMS,
    )
    with patch.object(contracts, "registry", return_value={**contracts.registry(), SPEC["name"]: repo}):
        recorder = ExperimentRecorder.create(output, metadata)
    print(f"Run directory: {recorder.path}", flush=True)

    def validate(epoch, checkpoint, best):
        require_training_space(recorder.path, recorder.config, "validation")
        rows = list(predictions(ema.ema, validation, device, by_path, official.test.non_max_suppression))
        metrics = coco_metrics(rows, names)
        score = metrics["map50_95"]
        if score is None:
            raise ValueError("Validation mAP is undefined")
        metrics.update(evaluation_mode=metadata["evaluation_mode"], validation_images=len(rows))
        recorder.artifact(f"validation_{epoch:04d}.json", metrics)
        recorder.log(epoch=epoch, step=0, phase="validation", metrics={"map50_95": score})
        if best is None or score > best["score"]:
            best = {"score": score, "checkpoint": recorder.checkpoint(checkpoint, epoch=epoch, role="best_validation")}
        recorder.artifact(f"selection_{epoch:04d}.json", best)
        return best

    with storage_recording(recorder, storage_exhausted, report_disk_stop):
        start, best = 0, None
        if args.resume:
            checkpoint = args.resume.resolve()
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if state["signature"] != metadata["optimization_signature"]:
                raise ValueError("Recovery settings differ from this run")
            start = state["epoch"] + 1
            if start >= args.epochs:
                raise ValueError("Recovery checkpoint already reached the requested epochs")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            ema.ema.load_state_dict(state["ema"])
            ema.updates = state["ema_updates"]
            best = state["previous_best"]
            selection = checkpoint.parent / f"selection_{start-1:04d}.json"
            best = json.loads(selection.read_text()) if selection.is_file() else validate(start-1, checkpoint, best)
            if contracts.file_sha256(best["checkpoint"]["path"]) != best["checkpoint"]["sha256"]:
                raise ValueError("Previous best checkpoint SHA-256 differs")
        warmup = max(round(hyp["warmup_epochs"] * len(train)), 1000)
        for epoch in range(start, 1 if args.smoke else args.epochs):
            model.train()
            train.generator.manual_seed(seed + epoch)
            if args.smoke:
                torch.cuda.reset_peak_memory_stats()
                before = model.model[-1].m[0].bias.detach().clone()
            totals = np.zeros(4)
            for i, (images, targets, paths, _) in enumerate(islice(train, 1) if args.smoke else train):
                step = epoch * len(train) + i
                if step <= warmup:
                    for group_index, group in enumerate(optimizer.param_groups):
                        group["lr"] = float(np.interp(step, (0, warmup), (
                            hyp["warmup_bias_lr"] if group_index == 2 else 0.0, group["initial_lr"] * factor(epoch),
                        )))
                        group["momentum"] = float(np.interp(step, (0, warmup),
                                                            (hyp["warmup_momentum"], hyp["momentum"])))
                images = to_images(images, device)
                targets = targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss, parts = criterion(model(images), targets, images)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite ECF loss at epoch {epoch + 1}, batch {i + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                optimizer.step()
                ema.update(model)
                totals += parts.detach().cpu().numpy()
                if not args.smoke and (i + 1) % 250 == 0:
                    print(f"Epoch {epoch+1}/{args.epochs} Train {i+1}/{len(train)} loss {totals[3]/(i+1):.5f}", flush=True)
            means = dict(zip(("box", "obj", "cls", "loss"), (totals / (i + 1)).tolist()))
            recorder.log(epoch=epoch, step=i+1, phase="train", metrics=means)
            if args.smoke:
                if torch.equal(before, model.model[-1].m[0].bias.detach()):
                    raise RuntimeError("SGD did not modify the trainable detection bias")
                require_training_space(recorder.path, recorder.config, "validation smoke")
                rows = list(predictions(ema.ema, validation, device, by_path, official.test.non_max_suppression,
                                        roundtrip=True))
                torch.cuda.synchronize()
                result = dict(loss=float(loss.detach()), loss_components=means, optimizer_updated=True,
                              batch_size=args.batch_size, train_classes=targets[:, 1].int().tolist(),
                              peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                              peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                              validation=[dict(x[0], classes=x[2].tolist(), predictions=len(x[3])) for x in rows],
                              validation_probe_confidence=1e-6,
                              validation_box_roundtrip=True, unverified_validation_boxes=blocked)
                recorder.artifact("smoke.json", result)
                print(json.dumps(result), flush=True)
                recorder.finalize("PARTIAL", training_executed=True, evidence="One SGD/OTA step and Validation inference")
                return
            scheduler.step()
            checkpoint = recorder.path / f"epoch_{epoch:04d}.pt"
            save_training_checkpoint(checkpoint, dict(
                signature=metadata["optimization_signature"], epoch=epoch, model=model.state_dict(),
                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), ema=ema.ema.state_dict(),
                ema_updates=ema.updates, previous_best=best,
            ), recorder.config)
            recorder.checkpoint(checkpoint, epoch=epoch, role="latest_recovery")
            prune_checkpoints(recorder, checkpoint, best)
            print(f"Epoch {epoch+1}/{args.epochs} Validation", flush=True)
            best = validate(epoch, checkpoint, best)
            prune_checkpoints(recorder, checkpoint, best)
        recorder.finalize("PARTIAL" if args.diagnostic else "COMPLETED", training_executed=True,
                          evidence="Full training and diagnostic Validation" if args.diagnostic else "Full training and independent Validation")


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--diagnostic", action="store_true", help="Use unverified MV normal products for diagnostic Validation")
    parser.add_argument("--upstream", type=Path, default=ROOT / "workspace/third_party/ecf_yolov7_tiny")
    parser.add_argument("--mv-root", type=Path, default=ROOT.parent / "MV")
    parser.add_argument("--data-config", type=Path, default=ROOT / "project/configs/data.47.local.json")
    parser.add_argument("--output", type=Path, default=ROOT / "workspace/ecf_yolov7_tiny_runs")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.mv_root.resolve()))
    from mv_analysis.experiments.training_storage import report_disk_stop, storage_exhausted

    try:
        run(args)
    except Exception as error:
        if not storage_exhausted(error):
            raise
        report_disk_stop(error)


if __name__ == "__main__":
    main()
