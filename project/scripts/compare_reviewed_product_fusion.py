"""Compare frozen item weights against the historical vote on the reviewed Test."""

import argparse
import io
import json
from base64 import b64encode
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from fit_product_fusion import apply_calibration, apply_frozen, load_product_scores
from review_product_fusion import BASE, ROOT, VIEWS, stratified
from training_storage import require_training_space


def select_category(bundle, ranking):
    rows = ranking[ranking.setting.str.contains('/category/', regex=False) & ranking.miss_rate.le(.05)]
    return rows.sort_values(['micro_f1', 'miss_rate', 'setting'], ascending=[False, True, True]).iloc[0].setting


def reuse_mcdd(output, bundle):
    data = pd.read_csv(ROOT / 'workspace/mcdd_recall_test_20261202/image_scores.csv')
    thresholds = json.loads((ROOT / 'workspace/mcdd_recall_test_20261202/thresholds.json').read_text())
    checkpoint = bundle['checkpoint']['mcdd']
    if thresholds['checkpoint_sha256'] != checkpoint['sha256']:
        raise ValueError('Saved MCDD Test scores use another checkpoint')
    data = data.rename(columns={'label': 'view_label', 'product_label': 'label'})
    data = data.assign(split='reviewed_test_exploratory', model='mcdd', checkpoint=checkpoint['checkpoint'],
                       checkpoint_sha256=checkpoint['sha256'], aggregation='max_C1_C5')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        data.to_csv(stream, index=False)


def gallery(destination, transitions, data_root):
    parts = ['<!doctype html><html lang="ko"><meta charset="utf-8"><title>Real-IAD 제품 판정 변화</title>',
             '<style>body{font:16px system-ui;margin:2rem}section{margin:2rem 0}'
             'figure{display:inline-block;margin:.3rem;max-width:18%}img{max-width:100%}</style>',
             '<h1>기존 Test 제품의 판정 변화</h1><p>Validation에서 고정한 설정을 적용한 탐색 비교.</p>']
    for change, block in transitions.groupby('change'):
        # Prefer cases where the weights alone also change the decision at the same threshold.
        weight_effect = (block.fusion_score - block.same_threshold_common_score).abs()
        candidates = block.assign(weight_effect=weight_effect).sort_values(
            ['weight_changes_decision', 'weight_effect', 'distance_to_threshold'],
            ascending=[False, False, True])
        for row in candidates.head(2).itertuples():
            parts.append(f'<section><h2>{escape(change)} · {escape(row.product_id)}</h2>')
            parts.append(f'<p>기존 {row.legacy_majority} → 품목별 {row.category_weighted} · 품목 가중치만 바꾸기 전 '
                         f'{row.same_threshold_common} · 점수 {row.fusion_score:.5f} / 임계값 {row.threshold:.5f}</p>')
            for view in VIEWS:
                path = getattr(row, view)
                with Image.open(data_root / path) as photo:
                    rgb = photo.convert('RGB')
                    rgb.thumbnail((320, 320))
                    buffer = io.BytesIO()
                    rgb.save(buffer, format='JPEG', quality=82)
                encoded = b64encode(buffer.getvalue()).decode()
                parts.append(f'<figure><img alt="{view}" src="data:image/jpeg;base64,{encoded}">'
                             f'<figcaption>{view} · {escape(Path(path).name)}</figcaption></figure>')
            parts.append('</section>')
    destination.write_text('\n'.join(parts) + '</html>\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fitted', type=Path)
    parser.add_argument('scores', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--mv-root', type=Path, default=ROOT.parent / 'MV')
    args = parser.parse_args()
    require_training_space(args.destination, {}, 'Reviewed Test exploratory comparison')
    bundle = json.loads((args.fitted / 'frozen_settings.json').read_text())
    ranking = pd.read_csv(args.fitted / 'validation_rankings.csv')
    setting = select_category(bundle, ranking)
    config = bundle['configurations'][setting]
    names = config['models']
    cohort = pd.read_csv(ROOT / 'workspace/realiad_10items_30000_seed42.csv')
    frame, provenance = load_product_scores(args.scores, cohort, 'test', 'reviewed_test_exploratory', names)
    for name, artifact in provenance.items():
        if artifact != bundle['checkpoint'][name]:
            raise ValueError(f'Checkpoint mismatch for {name}')
    old = pd.read_csv(args.mv_root / 'reports/real_iad_majority_review/product_predictions.csv')
    frame = frame.merge(old[['product_id', 'label', *BASE]], on=['product_id', 'label'], validate='one_to_one')
    if len(frame) != 900:
        raise ValueError('Missing reviewed Test products')
    frame['legacy_majority'] = frame[list(BASE)].sum(axis=1).ge(2).astype(int)
    categories = frame.groupby('category', sort=True).indices
    frame['fusion_score'] = apply_frozen(frame, categories, bundle, config)
    frame['threshold'] = config['threshold']
    frame['category_weighted'] = frame.fusion_score.ge(frame.threshold).astype(int)
    common = config | {'item_weights': {}}
    frame['same_threshold_common_score'] = apply_frozen(frame, categories, bundle, common)
    frame['same_threshold_common'] = frame.same_threshold_common_score.ge(frame.threshold).astype(int)
    frame['weight_changes_decision'] = frame.category_weighted.ne(frame.same_threshold_common)
    frame['distance_to_threshold'] = (frame.fusion_score - frame.threshold).abs()
    scores = apply_calibration(frame, categories, bundle['calibration'], config['prior'], names)
    for i, name in enumerate(names):
        frame[f'{name}_calibrated'] = scores[:, i]
        frame[f'{name}_weight'] = frame.category.map({c: w[i] for c, w in config['item_weights'].items()})
        frame[f'{name}_contribution'] = frame[f'{name}_weight'] * scores[:, i] ** config['exponent']
    transitions = frame[frame.legacy_majority.ne(frame.category_weighted)].copy()
    positive, predicted = transitions.label.eq(1), transitions.category_weighted.eq(1)
    transitions['change'] = np.select([positive & predicted, ~positive & ~predicted, positive & ~predicted],
                                      ['fixed_FN', 'fixed_FP', 'new_FN'], default='new_FP')
    views = cohort.pivot(index='product_id', columns='view', values='source_relative_path')
    transitions = transitions.merge(views, left_on='product_id', right_index=True, validate='one_to_one')
    args.destination.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.destination / 'product_predictions.csv', index=False)
    transitions.to_csv(args.destination / 'changed_products.csv', index=False)
    transitions.groupby(['category', 'change', 'weight_changes_decision']).size().rename(
        'products').to_csv(args.destination / 'changed_product_counts.csv')
    comparison = ['legacy_majority', 'category_weighted', 'same_threshold_common']
    report = pd.DataFrame(stratified(frame, comparison))
    report.to_csv(args.destination / 'metrics.csv', index=False)
    (args.destination / 'setting.json').write_text(json.dumps({'setting': setting, **config}, indent=2) + '\n')
    gallery(args.destination / 'changed_product_gallery.html', transitions, args.mv_root / 'dataset')
    print(report[report.category.eq('ALL')].to_string(index=False))


if __name__ == '__main__':
    main()
