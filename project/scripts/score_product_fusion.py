"""Export complete scalar view scores for frozen Real-IAD checkpoints."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from relearn.adapters.registry import build_dataset
from relearn.data import Manifest

ROOT = Path(__file__).resolve().parents[2]
MODELS = ('rtdetrv2_s', 'dinomaly_small', 'mcdd', 'ecf_yolov7_tiny', 'hvq_trans', 'yolo11s')


def configure(state, name, data_root):
    config = json.loads((ROOT / 'project/configs/data.47.example.json').read_text())
    external = state.get('settings', {})
    digest = external.get('csv_sha256', state.get('manifest_sha256'))
    joined = ROOT / 'workspace/realiad_10items_30000_joined.csv'
    seed = ROOT / 'workspace/realiad_10items_30000_seed42.csv'
    cohort = seed if name in ('dinomaly_small', 'hvq_trans') else joined
    config.update(csv_path=str(cohort), data_root=str(data_root),
                  class_map=str(ROOT / 'project/configs/class_map_47.json'),
                  diagnostic_unverified_detection_targets=True)
    if name == 'hvq_trans':
        config['hvq_item_ids'] = external['labels']
    if name in ('dinomaly_small', 'hvq_trans'):
        config['class_map'] = None
    manifest = Manifest.read(config)
    if digest and manifest.digest != digest:
        raise ValueError('Checkpoint and manifest digests differ')
    if external and external['model'] != name:
        raise ValueError('Checkpoint model variant differs')
    return manifest


def detector_scores(args, manifest, state, device):
    from train_rtdetrv2_s import ValidationSamples, collate_validation, validation_records, UPSTREAM_CONFIG

    name = args.model
    dataset = build_dataset(name, manifest, args.split)
    if args.holdout_manifest:
        # The same full-frame transform can serve scalar inference with no box targets.
        dataset.source.task = 'anomaly'
    if args.limit:
        indices = list(range(args.limit))
    else:
        indices = list(range(len(dataset)))
    if name == 'rtdetrv2_s':
        sys.path.insert(0, str(args.upstream / 'rtdetrv2_pytorch'))
        from src.core import YAMLConfig

        cfg = YAMLConfig(str(args.upstream / UPSTREAM_CONFIG), num_classes=47,
                         remap_mscoco_category=False, eval_spatial_size=[448, 448],
                         PResNet={'pretrained': False})
        model = cfg.model
        model.load_state_dict(state['ema']['module'])
        data = ValidationSamples(dataset, indices)
        loader = DataLoader(data, batch_size=args.batch, collate_fn=collate_validation, num_workers=args.workers)
        records = validation_records(model.to(device).eval(), cfg.postprocessor.to(device).eval(),
                                     loader, device, check_roundtrip=False)
    else:
        from train_ecf_yolov7_tiny import predictions, VARIANT, HYP
        sys.path.insert(0, str(args.upstream))
        from models.yolo import Model
        from utils.general import non_max_suppression

        anchors = yaml.safe_load((args.upstream / HYP).read_text()).get('anchors')
        model = Model(str(args.upstream / VARIANT), ch=3, nc=47, anchors=anchors)
        model.load_state_dict(state['ema'])
        loader = DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=args.batch,
                            collate_fn=dataset.collate, num_workers=args.workers)
        by_path = {str(r.image_path): r for r in dataset.source.records}
        records = predictions(model.to(device), loader, device, by_path, non_max_suppression)
    defects = {i for i, entry in dataset.source.classes.classes.items() if entry['kind'] == 'defect'}
    legacy = None
    if args.legacy_rtdetrv2:
        from mv_analysis.experiments.contracts import digest

        legacy = json.loads(args.legacy_rtdetrv2.read_text())
        if (legacy['checkpoint_sha256'] != args.checkpoint_sha256
                or legacy['validation_ids_sha256'] != digest(sorted(r.image_id for r in manifest.select('val')))):
            raise ValueError('RT-DETRv2 legacy thresholds are for a different checkpoint or Validation split')
        legacy = {int(k): v for k, v in legacy['thresholds'].items()}
    for info, _, _, _, labels, confidence in records:
        defect_predictions = [(int(label), float(s)) for label, s in zip(labels, confidence) if label in defects]
        score = max((s for _, s in defect_predictions), default=0.)
        extra = (int(any(s >= legacy[label] for label, s in defect_predictions)),) if legacy else ()
        yield info['image_id'], score, *extra


class AnomalyInputs(torch.utils.data.Dataset):
    def __init__(self, adapter, model):
        self.adapter = adapter
        self.source = adapter.source
        self.item_ids = getattr(adapter, "item_ids", None)
        self.model = model

    def __len__(self):
        return len(self.adapter)

    def __getitem__(self, index):
        sample = self.adapter.source[index]
        image = self.adapter.image(sample)
        if self.model == 'hvq_trans':
            return {'image': image, 'clslabel': self.adapter.item_id(sample)}
        return (image,)


def other_scores(args, manifest, state, device):
    name = args.model
    if name == 'mcdd':
        from train_mcdd import MCDD, evaluation_loader, restore_inputs, score_batches

        model = MCDD(None, **state['model_parameters']).to(device)
        model.load_state_dict(state['model'])
        loader = evaluation_loader(manifest, args.split, args.workers)
        for score_map, record, geometry in score_batches(model, loader, device):
            yield record.image_id, restore_inputs(score_map, record, geometry)[1]
        return

    import train as training
    from training_report import anomaly_view_maps

    dataset = build_dataset(name, manifest, args.split)
    data = dataset
    collate = dataset.collate
    if args.holdout_manifest:
        if name in ('dinomaly_small', 'hvq_trans'):
            data = AnomalyInputs(dataset, name)
            collate = None
        else:
            dataset.source.task = 'anomaly'
    loader = DataLoader(data, batch_size=args.batch, collate_fn=collate, num_workers=args.workers)
    if name == 'dinomaly_small':
        with patch.object(training, 'upstream_path', return_value=args.upstream):
            sys.path.insert(0, str(args.upstream))
            from models import vit_encoder

            enc = {k.removeprefix('encoder.'): v for k, v in state['model'].items() if k.startswith('encoder.')}
            with patch.object(vit_encoder, 'download_cached_file', return_value=None):
                original = torch.load
                with patch.object(torch, 'load', side_effect=lambda path, *a, **kw: enc if path is None else original(path, *a, **kw)):
                    model, _, labels = training.build_model(name, loader)
    elif name == 'hvq_trans':
        sys.path[:0] = [str(args.upstream / 'tools/distributed'), str(args.upstream)]
        import models.HVQ_TR_switch as hvq
        efficientnet = hvq.efficientnet_b4
        with patch.object(training, 'upstream_path', return_value=args.upstream), patch.object(
            hvq, 'efficientnet_b4', side_effect=lambda **kw: efficientnet(**(kw | {'pretrained': False}))
        ):
            model, _, labels = training.build_model(name, loader)
    else:
        model, _, labels = training.build_model(name, loader)
    observed = state['settings']['labels']
    if labels != observed:
        raise ValueError('Checkpoint labels differ from adapter labels')
    model.load_state_dict(state['model'])
    model.to(device).eval()
    records = iter(loader.dataset.source.records)
    if name == 'yolo11s':
        from ultralytics.utils.ops import non_max_suppression

        defects = {i for i, entry in loader.dataset.source.classes.classes.items() if entry['kind'] == 'defect'}
        for batch in loader:
            out = model(batch['img'].to(device).float().div_(255))
            for detection in non_max_suppression(out, conf_thres=.001, iou_thres=.7, max_det=300, multi_label=True):
                yield next(records).image_id, max((float(box[4]) for box in detection if int(box[5]) in defects), default=0.)
    else:
        for batch in loader:
            maps, _ = anomaly_view_maps(name, model, batch, device)
            pixels = maps.flatten(1)
            for score in pixels.topk(max(1, pixels.shape[1] // 100), dim=1).values.mean(1).cpu().tolist():
                yield next(records).image_id, score


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--upstream', type=Path)
    parser.add_argument('--mv-root', type=Path, default=ROOT.parent / 'MV')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--limit', type=int)
    splits = parser.add_mutually_exclusive_group()
    splits.add_argument('--holdout-manifest', type=Path)
    splits.add_argument('--reviewed-test', action='store_true')
    parser.add_argument('--legacy-rtdetrv2', type=Path)
    args = parser.parse_args()
    if args.legacy_rtdetrv2 and (args.model != 'rtdetrv2_s' or args.holdout_manifest):
        parser.error('Legacy thresholds only apply to RT-DETRv2-S on its original cohort')
    if args.upstream:
        args.upstream = args.upstream.resolve()
    if args.batch < 1 or args.workers < 0 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Batch and thread counts must be positive, workers nonnegative, and any limit positive')
    torch.set_num_threads(args.threads)
    sys.path.append(str(args.mv_root))
    from mv_analysis.experiments.contracts import file_sha256
    from mv_analysis.experiments.training_storage import require_training_space

    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = 'Evaluation inference' if args.holdout_manifest or args.reviewed_test else 'Validation'
    require_training_space(args.output.parent, {}, stage)
    safe = [np.core.multiarray.scalar, np.core.multiarray._reconstruct, np.ndarray, np.dtype,
            *(type(np.dtype(t)) for t in ('float64', 'float32', 'int64', 'uint32'))]
    with torch.serialization.safe_globals(safe):
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    manifest = configure(state, args.model, args.mv_root / 'dataset')
    args.split = 'test' if args.holdout_manifest or args.reviewed_test else 'val'
    split_label = 'reviewed_test_exploratory' if args.reviewed_test else 'validation'
    if args.holdout_manifest:
        split_label = 'canonical_holdout_independence_unverified'
    if args.holdout_manifest:
        evaluation = Manifest.read(manifest.config | {'csv_path': str(args.holdout_manifest.resolve())})
        if {r.product_id for r in manifest.records} & {r.product_id for r in evaluation.records}:
            raise ValueError('Holdout products overlap the checkpoint cohort')
        if not all(r.split == 'test' for r in evaluation.records):
            raise ValueError('Expected a dedicated Test manifest')
        manifest = evaluation
    records = {r.image_id: r for r in manifest.select(args.split)}
    sha = args.checkpoint_sha256 = file_sha256(args.checkpoint)
    device = torch.device(args.device)
    iterator = detector_scores if args.model in ('rtdetrv2_s', 'ecf_yolov7_tiny') else other_scores
    total = args.limit or len(records)
    if not 0 < total <= len(records):
        raise ValueError('Requested view count exceeds the declared split')
    seen = set()
    fields = ('image_id', 'product_id', 'category', 'view', 'label', 'split', 'model',
              'checkpoint', 'checkpoint_sha256', 'score', 'aggregation')
    if args.legacy_rtdetrv2:
        fields += ('legacy_vote',)
    partial = args.output.with_suffix('.partial')
    if args.output.exists():
        raise FileExistsError(args.output)
    stream = partial.open('x', newline='')
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            for image_id, score, *extra in iterator(args, manifest, state, device):
                if image_id in seen or not math.isfinite(score):
                    raise ValueError(f'Duplicate or invalid score for {image_id}')
                row = records[image_id]
                writer.writerow([image_id, row.product_id, row.item, row.view, row.product_label, split_label,
                                 args.model, args.checkpoint.name, sha, score, 'max_C1_C5', *extra])
                seen.add(image_id)
                if len(seen) % 500 == 0:
                    print(f'{args.model}: {len(seen)}/{total}', flush=True)
                if len(seen) == total:
                    break
            if len(seen) != total:
                raise ValueError(f'Expected {total} images, found {len(seen)}')
        args.output.hardlink_to(partial)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
