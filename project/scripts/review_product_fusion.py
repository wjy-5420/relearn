"""Reproduce exploratory majority votes and audit error-to-manifest joins."""

import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS = dict(R='RT-DETRv2-S', Dr='Dinomaly-Small (recall)', M='MCDD', E='ECF-YOLOv7-tiny',
              H='HVQ-Trans (F1)', Y='YOLO11s (F1)', D='Dinomaly-Small (F1)',
              Hr='HVQ-Trans (recall)', Yr='YOLO11s (recall)')
BASE = ('R', 'Dr', 'M')
VIEWS = [f'C{i}' for i in range(1, 6)]


def metrics(y, p):
    y, p = np.asarray(y, dtype=bool), np.asarray(p, dtype=bool)
    tp, fn, fp, tn = [int(a.sum()) for a in (y & p, y & ~p, ~y & p, ~y & ~p)]

    def rate(n, d):
        return n / d if d else None

    return dict(TP=tp, FN=fn, FP=fp, TN=tn, miss_rate=rate(fn, tp + fn),
                false_alarm_rate=rate(fp, fp + tn), precision=rate(tp, tp + fp),
                recall=rate(tp, tp + fn), micro_f1=rate(tp + tn, len(y)),
                defect_f1=rate(2 * tp, 2 * tp + fp + fn))


def stratified(frame, settings):
    for item, group in [('ALL', frame), *frame.groupby('category')]:
        for setting in settings:
            yield dict(setting=setting, category=item, **metrics(group.label, group[setting]))


def read(path):
    return pd.read_csv(path, keep_default_na=False)


def audit_errors(cohort, downloads, destination):
    external = read(downloads / 'all_errors.csv')
    expected = pd.concat([read(p) for p in sorted(downloads.glob('*_errors.csv'))
                          if p.name != 'all_errors.csv'], ignore_index=True)
    cols = external.columns.tolist()
    assert Counter(external.itertuples(index=False, name=None)) == Counter(
        expected[cols].itertuples(index=False, name=None))
    by_product = cohort.set_index(['product_id', 'view'], verify_integrity=True)
    records = []
    for row in external.to_dict('records'):
        entry = row | {'unit': 'product'}
        for view in VIEWS:
            key = (row['product_id'], view)
            matched = key in by_product.index
            canonical = by_product.loc[key] if matched else None
            entry[f'{view}_match'] = bool(matched and Path(row[f'{view}_source']).name
                                         == Path(canonical.source_relative_path).name)
            entry[f'{view}_image_id'] = canonical.image_id if matched else ''
            entry[f'{view}_asset_exists'] = (downloads / row[view]).is_file()
        entry['canonical_match'] = all(entry[f'{view}_match'] for view in VIEWS)
        records.append(entry)
    pd.DataFrame(records).to_csv(destination / 'external_error_links.csv', index=False)
    shared = ROOT / 'workspace/shared_test_errors'
    files = [('RT-DETRv2-S', 'error_list.csv', 'box'), ('ECF-YOLOv7-tiny', 'error_list.csv', 'box'),
             ('MCDD', 'error_list.csv', 'view'), ('MCDD', 'product_errors.csv', 'product')]
    joined = [pd.DataFrame(records).rename(columns={'item': 'category'})]
    for model, name, unit in files:
        source = read(shared / model / name)
        source = source.rename(columns={'error_type': 'error', 'result': 'error'})
        key = 'peak_image_id' if unit == 'product' else 'image_id'
        metadata = cohort[['image_id', 'product_id', 'view', 'category', 'split', 'source_relative_path']]
        data = source.merge(metadata, left_on=key, right_on='image_id', how='left',
                            validate='many_to_one', suffixes=('_reported', ''), indicator=True)
        data['canonical_match'] = data['_merge'].eq('both')
        if 'product_id_reported' in data:
            data['canonical_match'] &= data.product_id_reported.eq(data.product_id)
        data.insert(0, 'model', model)
        data.insert(1, 'unit', unit)
        data['criterion'] = name
        data.to_csv(destination / f'{model}_{unit}_error_links.csv', index=False)
        joined.append(data)
    counts = pd.concat(joined, ignore_index=True)
    counts.groupby(['model', 'criterion', 'unit', 'category', 'error', 'canonical_match'],
                   dropna=False).size().rename('count').reset_index().to_csv(
                       destination / 'error_counts.csv', index=False)


def verify_historical_inputs(frame, destination):
    workspace = ROOT / 'workspace'
    cohort = read(workspace / 'realiad_10items_30000_joined.csv')
    cohort = cohort[cohort.split.eq('test')].set_index('image_id')
    gt = cohort.annotations.map(lambda value: sum(a['class_id'] < 37 for a in json.loads(value)))
    box_root = workspace / 'rtdetrv2_global_f1_70_test_20261201'
    missed = read(box_root / 'false_negatives/boxes.csv').query('class_id < 37').groupby('image_id').size()
    excess = read(box_root / 'false_positives/boxes.csv').query('class_id < 37').groupby('image_id').size()
    detected = gt - missed.reindex(gt.index, fill_value=0) + excess.reindex(gt.index, fill_value=0)
    r = detected.groupby(cohort.product_id).sum().gt(0)
    mcdd = workspace / 'mcdd_recall_test_20261202'
    stored = read(mcdd / 'image_scores.csv')
    expected_ids = set(cohort.index)
    if len(stored) != len(expected_ids) or set(stored.image_id) != expected_ids:
        raise ValueError('MCDD reviewed score coverage differs')
    thresholds = json.loads((mcdd / 'thresholds.json').read_text())['product']
    maxima = stored.groupby(['product_id', 'category']).score.max().reset_index().set_index('product_id')
    m = maxima.score.ge(maxima.category.map(thresholds))
    comparison = frame[['product_id', 'R', 'M']].set_index('product_id').copy()
    comparison['reconstructed_R'] = r.astype(int)
    comparison['reconstructed_M'] = m.astype(int)
    if not (comparison.reconstructed_R.eq(comparison.R).all() and comparison.reconstructed_M.eq(comparison.M).all()):
        raise ValueError('Historical RT-DETRv2-S or MCDD voting rule did not reproduce published decisions')
    comparison.to_csv(destination / 'legacy_vote_verification.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--downloads', required=True, type=Path)
    parser.add_argument('--mv-root', type=Path, default=ROOT.parent / 'MV')
    args = parser.parse_args()
    destination = args.destination
    destination.mkdir(parents=True, exist_ok=True)
    cohort = read(ROOT / 'workspace/realiad_10items_30000_seed42.csv')
    products = cohort.groupby('product_id').agg(category=('category', 'first'), split=('split', 'first'),
                                                 status=('product_label', 'first'), views=('view', 'nunique'))
    assert products.views.eq(5).all()
    frame = read(args.mv_root / 'reports/real_iad_majority_review/product_predictions.csv')
    frame = frame.join(products, on='product_id', validate='one_to_one')
    assert len(frame) == 900 and frame.split.eq('test').all()
    assert frame.label.eq(frame.status.eq('ng')).all()
    settings = list(MODELS)
    model_groups = [('R',), ('Dr', 'D'), ('M',), ('E',), ('H', 'Hr'), ('Y', 'Yr')]
    trios = [BASE]
    for groups in combinations(model_groups, 3):
        trios.extend(variant for variant in product(*groups) if set(variant) != set(BASE))
    for trio in trios:
        key = '+'.join(trio)
        vote = frame[list(trio)].sum(axis=1).ge(2).astype(int)
        if key in frame:
            assert frame[key].eq(vote).all()
        frame[key] = vote
        settings.append(key)
    baseline = frame[list(BASE)].sum(axis=1).ge(2)
    assert baseline.eq(frame['Dr+M+R']).all()
    frame['split'] = 'reviewed_test_exploratory'
    frame['votes_baseline'] = frame[list(BASE)].sum(axis=1)
    fixed_six = ['R', 'Dr', 'M', 'E', 'H', 'Y']
    frame['six_model_pattern'] = frame[fixed_six].astype(str).agg(''.join, axis=1)
    frame['any_disagreement'] = frame[fixed_six].nunique(axis=1).gt(1)
    disagreement = frame[frame.any_disagreement].copy()
    disagreement[['category', 'label', 'product_id', *fixed_six, 'six_model_pattern']].to_csv(
        destination / 'disagreement_products.csv', index=False)
    disagreement.groupby(['category', 'label', 'six_model_pattern']).size().rename(
        'products').to_csv(destination / 'disagreement_counts.csv')
    verify_historical_inputs(frame, destination)
    frame.to_csv(destination / 'exploratory_product_predictions.csv', index=False)
    pd.DataFrame(stratified(frame, settings)).to_csv(destination / 'exploratory_metrics.csv', index=False)

    effects = []
    for trio in trios:
        for model in trio:
            peers = list(set(trio) - {model})
            for category, group in frame.groupby('category'):
                votes = group[peers].sum(axis=1)
                for votes_required in (0, 1):
                    subset = group[votes.eq(votes_required) & group[model].eq(1)]
                    effects.append(dict(trio='+'.join(trio), category=category, model=model,
                                        peer_votes=votes_required, rescued_ng=int(subset.label.sum()),
                                        added_fp=int(subset.label.eq(0).sum()),
                                        ng_ids=';'.join(subset.loc[subset.label.eq(1), 'product_id']),
                                        ok_ids=';'.join(subset.loc[subset.label.eq(0), 'product_id'])))
    pd.DataFrame(effects).to_csv(destination / 'marginal_votes.csv', index=False)
    audit_errors(cohort, args.downloads, destination)


if __name__ == '__main__':
    main()
