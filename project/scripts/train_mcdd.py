"""Train or evaluate the independent MCDD implementation on the fixed Real-IAD cohort."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from relearn.adapters.registry import build_dataset, build_loader
from relearn.data.manifest import Manifest, load_config, resolve_data_path
from relearn.models.mcdd import MCDD


ROOT = Path(__file__).resolve().parents[2]
COHORT = ROOT / "workspace/realiad_10items_30000_seed42.csv"
REPO = "https://github.com/ShawnQiuu/MCDD"
COMMIT = "609d301eef0eafe877e8714a50695dc5807543dc"


class EvaluationSamples(Dataset):
    def __init__(self, manifest, split):
        self.adapter = build_dataset("mcdd", manifest, split)
        self.split = split

    def __len__(self):
        return len(self.adapter)

    def __getitem__(self, index):
        return self.adapter.evaluation_sample(index)


def collate_evaluation(samples):
    images, records, geometry = zip(*samples)
    return {"image": torch.stack(images), "records": records, "geometry": geometry}


def evaluation_loader(manifest, split, workers):
    return DataLoader(EvaluationSamples(manifest, split), batch_size=1,
                      num_workers=workers, collate_fn=collate_evaluation)


def selected_manifest(config_path, data_root):
    config = load_config(config_path)
    config["data_root"] = str(data_root)
    if config.get("crop_to_roi") or config.get("input_size") != 448:
        raise ValueError("MCDD requires original whole frames and common 448 letterbox")
    manifest = Manifest.read(config)
    with COHORT.open(encoding="utf-8-sig", newline="") as stream:
        selected = list(csv.DictReader(stream))
    if len(manifest.records) != len(selected) or len(selected) != 30000:
        raise ValueError("Expected the selected 30,000-image cohort")
    for record, row in zip(manifest.records, selected):
        if (record.image_id, record.item, record.product_id, record.view, record.split, record.product_label,
            record.image_label, record.image_path) != (
            row["image_id"], row["category"], row["product_id"], row["view"], config["split_values"][row["split"]],
            config["label_values"][row["product_label"]], config["label_values"][row["status"]],
            resolve_data_path(row["source_relative_path"], config),
        ):
            raise ValueError(f"Selected cohort identity, split or labels changed at {record.image_id}")
    train = manifest.select("train", normal_products_only=True)
    if len(train) != 10500 or len({record.item for record in train}) != 10:
        raise ValueError("Expected 10,500 normal product Train images and 10 categories")
    return manifest


def restore_inputs(score_map, record, geometry):
    size = geometry.size
    width = round(geometry.crop_width * geometry.scale_x)
    height = round(geometry.crop_height * geometry.scale_y)
    valid = score_map[geometry.pad_y:geometry.pad_y + height, geometry.pad_x:geometry.pad_x + width]
    image_score = float(valid.max())
    if not np.isfinite(valid).all():
        raise ValueError(f"Nonfinite anomaly map: {record.image_id}")
    split = "validation" if record.split == "val" else record.split
    sample = {
        "image_id": record.image_id, "split": split,
        "image": np.empty((0, size, size)), "original_size": (geometry.original_height, geometry.original_width),
        "crop_xyxy": (0, 0, geometry.original_width, geometry.original_height),
        "metadata": {"padding_lrtb": (geometry.pad_x, size - width - geometry.pad_x,
                                      geometry.pad_y, size - height - geometry.pad_y)},
    }
    if geometry.crop_x or geometry.crop_y or (geometry.crop_width, geometry.crop_height) != (
        geometry.original_width, geometry.original_height
    ):
        raise ValueError("MCDD evaluation requires whole-frame geometry")
    return sample, image_score


def product_arrays(views):
    if any(set(items) != {"C1", "C2", "C3", "C4", "C5"} for items in views.values()):
        raise ValueError("Every evaluated product must contain exactly C1–C5")
    labels, scores = [], []
    for items in views.values():
        (label,) = {label for label, _ in items.values()}
        labels.append(label)
        scores.append(max(score for _, score in items.values()))
    return labels, scores


@torch.inference_mode()
def score_batches(model, loader, device):
    model.eval()
    for batch in loader:
        image = batch["image"].to(device)
        maps = model.score_maps(model(image), image.shape[-2:]).cpu().numpy()
        yield from zip(maps, batch["records"], batch["geometry"])


def evaluate(model, loader, device, path, config, *, frozen=None):
    from mv_analysis.experiments import calibrate_anomaly, evaluate_anomaly
    from mv_analysis.experiments.anomaly import best_f1_threshold, binary_metrics
    from mv_analysis.experiments.bridge import restore_anomaly_prediction
    from mv_analysis.experiments.contracts import ThresholdPolicy, file_sha256
    from mv_analysis.experiments.prediction_store import PredictionStore
    from mv_analysis.experiments.training_storage import require_training_space

    split = "test" if loader.dataset.split == "test" else "validation"
    if (split == "test") != (frozen is not None):
        raise ValueError("Test requires the frozen Validation threshold bundle")
    require_training_space(path, config, split)
    ground_truth, products = [], defaultdict(dict)
    with TemporaryDirectory(prefix="mcdd-evaluation-", dir=path) as work:
        work = Path(work)
        with PredictionStore(work / "predictions.sqlite") as predictions:
            for idx, (score_map, record, geometry) in enumerate(score_batches(model, loader, device)):
                if idx and idx % 100 == 0:
                    require_training_space(path, config, split)
                sample, score = restore_inputs(score_map, record, geometry)
                prediction = restore_anomaly_prediction(sample, score=score, score_map=score_map)
                sidecar = work / f"{idx:05d}.npy"
                np.save(sidecar, prediction.pop("score_map").astype(np.float32, copy=False), allow_pickle=False)
                prediction.pop("observed")
                predictions.append(dict(prediction, _array_root=str(work),
                                        score_map={"array_path": sidecar.name, "sha256": file_sha256(sidecar)}))
                mask = None
                mask_status = "MISSING"
                if record.mask_path is not None:
                    stat = record.mask_path.stat()
                    mask = {"original_mask_path": str(record.mask_path),
                            "source_fingerprint": f"{stat.st_size}:{stat.st_mtime_ns}"}
                    mask_status = "PRESENT_POSITIVE" if record.image_label else "PRESENT_EMPTY"
                product = record.product_key
                ground_truth.append(dict(image_id=record.image_id, product_id="/".join(product), split=split,
                                         category=record.item, view=record.view, original_hw=sample["original_size"],
                                         status="NG" if record.image_label else "OK", mask_status=mask_status, mask=mask))
                if record.view in products[product]:
                    raise ValueError(f"Duplicate product view: {product}, {record.view}")
                products[product][record.view] = (record.product_label, score)
            predictions.flush()
            labels, scores = product_arrays(products)
            if frozen is None:
                policy = calibrate_anomaly(ground_truth, predictions, data_kind="REAL")
                product_threshold = best_f1_threshold(labels, scores)
            else:
                policy = ThresholdPolicy(**frozen["threshold_policy"])
                product_threshold = frozen["product_threshold"]
            # MV uses the NumPy 2 name for the same trapezoidal integration rule.
            compatibility = nullcontext() if hasattr(np, "trapezoid") else patch.object(
                np, "trapezoid", np.trapz, create=True
            )
            with compatibility:
                metrics = evaluate_anomaly(ground_truth, predictions, policy, split=split, data_kind="REAL")
    metrics["product"] = binary_metrics(labels, scores, product_threshold)
    return metrics, {"threshold_policy": policy.to_dict(), "product_threshold": product_threshold}


def train_step(model, batch, optimizer, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = model.training_loss(model(batch["image"].to(device)))
    if not torch.isfinite(losses["loss"]):
        raise RuntimeError("Nonfinite MCDD training loss")
    losses["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
    optimizer.step()
    return {name: value.detach().item() for name, value in losses.items()}


@contextmanager
def recorded_training(recorder):
    from mv_analysis.experiments.training_storage import report_disk_stop, storage_exhausted

    recorder.start()
    try:
        yield
    except BaseException as error:
        disk_stop = storage_exhausted(error)
        status = "INTERRUPTED" if disk_stop or isinstance(error, KeyboardInterrupt) else "FAILED"
        try:
            recorder.finalize(status, evidence=str(error))
        except Exception as record_error:
            if not disk_stop or not storage_exhausted(record_error):
                raise
        if not disk_stop:
            raise
        report_disk_stop(error)


def run(args):
    from mv_analysis.experiments import ExperimentRecorder
    from mv_analysis.experiments import contracts
    from mv_analysis.experiments.bridge import restore_anomaly_prediction
    from mv_analysis.experiments.training_storage import prune_checkpoints, require_training_space, save_training_checkpoint

    path = args.config.resolve()
    config = json.loads(path.read_text())
    if min(config["batch_size"], config["epochs"]) < 1:
        raise ValueError("Epochs and batch size must be positive")
    storage = {"minimum_free_disk_gib": config["minimum_free_disk_gib"]}
    output = args.output.resolve()
    require_training_space(output, storage, "startup")
    weights = args.encoder_weights
    if weights is None and config["encoder_weights"]:
        weights = path.parent / config["encoder_weights"]
    if weights is not None:
        weights = weights.resolve()
    if args.resume is not None and args.action != "train":
        raise ValueError("--resume requires the train action")
    if args.action in ("smoke", "train") and args.resume is None and (weights is None or not weights.is_file()):
        raise ValueError("Provide a local torchvision ResNet-34 ImageNet state dict via --encoder-weights")
    if args.action == "evaluate" and (not args.checkpoint or (args.split == "test" and not args.thresholds)):
        raise ValueError("Evaluation requires --checkpoint, and Test also requires --thresholds")
    data_root = args.data_root or (path.parent / config["data_root"])
    manifest = selected_manifest(path.parent / config["data_config"], data_root.resolve())
    ids = {split: contracts.digest(sorted(record.image_id for record in manifest.select(key)))
           for split, key in (("validation", "val"), ("test", "test"))}
    seed = int(manifest.config.get("seed", 42))
    torch.manual_seed(seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    model_parameters = dict(width=config["width"], sigma=config["noise_sigma"],
                            manifold_weight=config["manifold_weight"])
    model = MCDD(weights if args.action != "evaluate" and args.resume is None else None, **model_parameters).to(device)
    if args.action == "evaluate":
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if state["manifest_sha256"] != manifest.digest or state["model_parameters"] != model_parameters:
            raise ValueError("Checkpoint data or model configuration differs")
        model.load_state_dict(state["model"])
        frozen = None
        if args.split == "test":
            frozen = json.loads(args.thresholds.read_text())
            if frozen["checkpoint_sha256"] != contracts.file_sha256(args.checkpoint):
                raise ValueError("Frozen Validation thresholds belong to a different checkpoint")
            if frozen["threshold_policy"]["validation_ids_sha256"] != ids["validation"]:
                raise ValueError("Frozen thresholds were calibrated on a different Validation cohort")
        output.mkdir(parents=True, exist_ok=True)
        loader = evaluation_loader(manifest, "val" if args.split == "validation" else "test", args.workers)
        with TemporaryDirectory(prefix="mcdd-final-", dir=output) as temp:
            metrics, bundle = evaluate(model, loader, device, temp, storage, frozen=frozen)
        bundle["checkpoint_sha256"] = contracts.file_sha256(args.checkpoint)
        contracts.atomic_json(output / f"{args.split}_metrics.json", metrics, exclusive=True)
        if frozen is None:
            contracts.atomic_json(output / "validation_thresholds.json", bundle, exclusive=True)
        return

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=config["learning_rate"], weight_decay=config["weight_decay"])
    batch_size = 1 if args.action == "smoke" else config["batch_size"]
    train = build_loader("mcdd", manifest, "train", batch_size, args.workers)
    validation = evaluation_loader(manifest, "val", args.workers)
    registry_entry = {"official_repo": REPO, "official_commit": COMMIT, "model_family": "anomaly"}
    initial_checkpoint = args.resume or weights
    train_settings = {key: config[key] for key in ("batch_size", "learning_rate", "weight_decay")}
    train_settings.update(seed=seed, device=str(device))
    metadata = dict(
        experiment_id="mcdd_independent_realiad_448", model_name="MCDD", **registry_entry,
        project_commit=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        manifest_sha256=manifest.digest, annotation_sha256=manifest.digest, data_kind="REAL",
        class_mapping_sha256=contracts.file_sha256(manifest.config["class_map"]),
        evaluation_set_sha256=contracts.digest(ids), evaluation_ids_sha256=ids,
        split_version=COHORT.stem, crop_policy_version="full_original_letterbox_448",
        model_adapter_version=contracts.file_sha256(ROOT / "src/relearn/adapters/mcdd.py"),
        implementation_sha256=contracts.file_sha256(ROOT / "src/relearn/models/mcdd.py"),
        seed=seed, device=str(device), batch_size=batch_size,
        epochs=1 if args.action == "smoke" else config["epochs"], optimizer="AdamW", scheduler=None,
        learning_rate=config["learning_rate"], weight_decay=config["weight_decay"],
        input_resolution=[448, 448], normalization="ImageNet",
        checkpoint_path=str(initial_checkpoint), checkpoint_sha256=contracts.file_sha256(initial_checkpoint),
        comparison_track="COMMON_INPUT", nms_policy=contracts.PROTOCOL["nms_policy"],
        reproduce_command=shlex.join([sys.executable, *sys.argv]),
        model_parameters=model_parameters, provenance="independent_implementation", **storage,
    )
    # MV pins an allowlist. Register MCDD for this create call only.
    with patch.object(contracts, "registry", return_value={**contracts.registry(), "MCDD": registry_entry}):
        recorder = ExperimentRecorder.create(output, metadata)
    print(f"Run directory: {recorder.path}", flush=True)
    with recorded_training(recorder):
        if args.action == "smoke":
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            train_batch = next(iter(train))
            train_path, = train_batch["path"]
            train_record = next(record for record in train.dataset.source.records
                                if str(record.image_path) == train_path)
            if train_record.product_label != 0:
                raise ValueError("MCDD Train smoke must use a normal product")
            loss = train_step(model, train_batch, optimizer, device)
            if not optimizer.state:
                raise RuntimeError("AdamW did not complete an optimizer update")
            require_training_space(recorder.path, storage, "validation smoke")
            samples = validation.dataset
            records = samples.adapter.source.records
            indices = [next(i for i, record in enumerate(records)
                            if record.image_label == label and (not label or record.mask_path))
                       for label in (0, 1)]
            checked = []
            model.eval()
            with torch.inference_mode():
                for index in indices:
                    image, record, geometry = samples[index]
                    image = image.unsqueeze(0).to(device)
                    features, reconstructed, base = model(image)
                    score_map = model.score_maps((features, reconstructed, base), image.shape[-2:])[0].cpu().numpy()
                    sample, score = restore_inputs(score_map, record, geometry)
                    restored = restore_anomaly_prediction(sample, score=score, score_map=score_map)
                    values = restored["score_map"]
                    if values.shape != sample["original_size"] or not np.isfinite(values).all() or not restored["observed"].all():
                        raise ValueError("Invalid restored Validation score map")
                    checked.append(dict(image_id=record.image_id, image_label=record.image_label, score=score,
                                        map_shape=list(score_map.shape), restored_shape=list(values.shape)))
            result = dict(loss, optimizer_updated=True, train_image_id=train_record.image_id,
                          train_images=len(train.dataset), validation_images=len(validation.dataset),
                          validation_samples=checked,
                          feature_shapes=[list(value.shape) for value in features],
                          reconstructed_shapes=[list(value.shape) for value in reconstructed],
                          bottleneck_shape=list(base.shape),
                          hilbert_lengths=[stage.global_branch.order.numel() for stage in model.decoder])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                result.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                              peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
            recorder.artifact("smoke.json", result)
            recorder.finalize("PARTIAL", training_executed=True, evidence="One optimizer step and Validation score map")
            print(json.dumps(result), flush=True)
            return

        best, start = None, 0
        if args.resume:
            state = torch.load(args.resume, map_location="cpu", weights_only=True)
            if (state["manifest_sha256"], state["model_parameters"], state["train_settings"]) != (
                manifest.digest, model_parameters, train_settings
            ):
                raise ValueError("Recovery checkpoint contract differs from this run")
            start = state["epoch"] + 1
            if start >= config["epochs"]:
                raise ValueError("The recovery checkpoint already reached the epoch target")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], device)
            best = state["previous_best"]
            selection = args.resume.parent / f"selection_{start - 1:04d}.json"
            if selection.is_file():
                best = json.loads(selection.read_text())
            else:
                best = validate_checkpoint(model, validation, device, recorder, storage,
                                           start - 1, args.resume.resolve(), metadata["checkpoint_sha256"], best)
            if best and contracts.file_sha256(best["checkpoint"]["path"]) != best["checkpoint"]["sha256"]:
                raise ValueError("Previous best checkpoint fingerprint mismatch")
        for epoch in range(start, config["epochs"]):
            train.generator.manual_seed(seed + epoch)
            totals = defaultdict(float)
            for batch in train:
                for name, value in train_step(model, batch, optimizer, device).items():
                    totals[name] += value
            recorder.log(epoch=epoch, step=len(train), phase="train",
                         metrics={name: value / len(train) for name, value in totals.items()})
            checkpoint = recorder.path / f"epoch_{epoch:04d}.pt"
            save_training_checkpoint(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     epoch=epoch, model_parameters=model_parameters, manifest_sha256=manifest.digest,
                                     train_settings=train_settings, previous_best=best,
                                     cpu_rng=torch.get_rng_state(),
                                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                                     storage)
            latest = recorder.checkpoint(checkpoint, epoch=epoch, role="latest_recovery")
            prune_checkpoints(recorder, checkpoint, best)
            best = validate_checkpoint(model, validation, device, recorder, storage,
                                       epoch, checkpoint, latest["sha256"], best)
            prune_checkpoints(recorder, checkpoint, best)
        recorder.finalize("COMPLETED", training_executed=True, evidence="Full Train and Validation")


def validate_checkpoint(model, validation, device, recorder, storage, epoch, checkpoint, sha256, best):
    metrics, bundle = evaluate(model, validation, device, recorder.path, storage)
    recorder.artifact(f"validation_{epoch:04d}.json", {**metrics, **bundle, "checkpoint_sha256": sha256})
    score = metrics["image"]["auroc"]
    if score is None:
        raise ValueError("Validation image AUROC is undefined")
    recorder.log(epoch=epoch, step=0, phase="validation",
                 metrics={"image_auroc": score, "product_auroc": metrics["product"]["auroc"]})
    if best is None or score > best["score"]:
        best = {"score": score, "checkpoint": recorder.checkpoint(checkpoint, epoch=epoch, role="best_validation")}
    recorder.artifact(f"selection_{epoch:04d}.json", best)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "evaluate"))
    parser.add_argument("--config", type=Path, default=ROOT / "project/configs/mcdd.json")
    parser.add_argument("--output", type=Path, default=ROOT / "workspace/mcdd_runs")
    parser.add_argument("--mv-root", type=Path, default=ROOT.parent / "MV")
    parser.add_argument("--data-root", type=Path,
                        default=os.environ.get("REALIAD_DATA_ROOT"))
    parser.add_argument("--encoder-weights", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=0)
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
