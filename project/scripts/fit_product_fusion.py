"""Fit and freeze Real-IAD product fusion on complete Validation view scores."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from review_product_fusion import metrics, stratified, ROOT, VIEWS
from training_storage import require_training_space

MODELS = ['rtdetrv2_s', 'dinomaly_small', 'mcdd', 'ecf_yolov7_tiny', 'hvq_trans', 'yolo11s']
GRID = .05 + .85 * np.array([(a, b, 10 - a - b) for a in range(11) for b in range(11 - a)]) / 10
EQUAL = np.full(3, 1 / 3)


def load_product_scores(directory, cohort, source_split, score_split, models):
    canonical = cohort[cohort.split.eq(source_split)].set_index('image_id').sort_index()
    if not len(canonical) or not canonical.index.is_unique:
        raise ValueError('Invalid cohort image IDs')
    identity = ['product_id', 'category', 'view', 'label']
    canonical['label'] = canonical.product_label.eq('ng').astype(int)
    products = canonical.reset_index().drop_duplicates('product_id').set_index('product_id').sort_index()
    products = products[['category', 'label', 'split']]
    products['split'] = score_split
    provenance = {}
    for model in models:
        data = pd.read_csv(directory / f'{model}.csv', float_precision='round_trip').set_index('image_id').sort_index()
        if (not data.index.equals(canonical.index) or not data[identity].equals(canonical[identity])
                or not data.split.eq(score_split).all() or not data.model.eq(model).all()
                or not data.aggregation.eq('max_C1_C5').all() or not np.isfinite(data.score).all()):
            raise ValueError(f'Incomplete or inconsistent validation scores for {model}')
        wide = data.pivot(index='product_id', columns='view', values='score').reindex(products.index)
        if wide.columns.tolist() != VIEWS or wide.isna().any().any():
            raise ValueError(f'Missing view for {model}')
        for view in VIEWS:
            products[f'{model}_{view}'] = wide[view]
        products[model] = wide.max(axis=1)
        (checkpoint,) = data.checkpoint.unique()
        (sha,) = data.checkpoint_sha256.unique()
        provenance[model] = dict(checkpoint=checkpoint, sha256=sha, aggregation='max_C1_C5')
    return products.reset_index(), provenance


def calibration(frame, categories):
    y = frame.label.to_numpy()
    parameters = {}
    for name in MODELS:
        scores = frame[name].to_numpy()
        parameters[name] = {}
        for category, ind in [('ALL', np.arange(len(y))), *categories.items()]:
            x = scores[ind]
            center, scale = float(x.mean()), float(x.std()) or 1.0
            reg = LogisticRegression().fit(((x - center) / scale).reshape(-1, 1), y[ind])
            parameters[name][category] = [center, scale, float(reg.coef_[0, 0]), float(reg.intercept_[0]), len(ind)]
    return parameters


def apply_calibration(frame, categories, parameters, prior, models):
    from scipy.special import expit

    score_columns = []
    for name in models:
        scores = frame[name].to_numpy()
        center, scale, coef, intercept, _ = parameters[name]['ALL']
        pooled = expit(coef * (scores - center) / scale + intercept)
        values = pooled.copy()
        for category, ind in categories.items():
            center, scale, coef, intercept, validation_n = parameters[name][category]
            local = expit(coef * (scores[ind] - center) / scale + intercept)
            alpha = validation_n / (validation_n + prior)
            values[ind] = alpha * local + (1 - alpha) * pooled[ind]
        score_columns.append(values)
    return np.column_stack(score_columns)


def choose_threshold(score, y):
    order = np.argsort(-score, kind='stable')
    labels = y[order]
    descending = score[order]
    last = np.flatnonzero(np.r_[descending[1:] != descending[:-1], True])
    tp = np.cumsum(labels)[last]
    fn = y.sum() - tp
    fp = last + 1 - tp
    feasible = np.flatnonzero(fn <= int(y.sum()) // 20)
    index = min(feasible, key=lambda i: (fn[i] + fp[i], fn[i], -descending[last[i]]))
    threshold = float(descending[last[index]])
    return (int(fn[index] + fp[index]), int(fn[index]), -threshold), threshold


def common_weights(x, y):
    candidates = [(choose_threshold((x * w).sum(axis=1), y)[0], i, w) for i, w in enumerate([EQUAL, *GRID])]
    return min(candidates, key=lambda entry: entry[:2])[2]


def category_weights(x, y, categories, common, shrink):
    weights = {category: common.copy() for category in categories}
    score = (x * common).sum(axis=1)
    candidates = (1 - shrink) * common + shrink * np.vstack([common, GRID])
    best, _ = choose_threshold(score, y)
    for _ in range(2):
        for category, ind in categories.items():
            trial = score.copy()
            for w in candidates:
                local = (x[ind] * w).sum(axis=1)
                trial[ind] = local
                rank, _ = choose_threshold(trial, y)
                if rank < best:
                    score[ind] = local
                    weights[category] = w.copy()
                    best = rank
    return weights, score


def legacy_votes(frame, scored, rtdetr, dinomaly_errors):
    raw = pd.read_csv(scored / 'rtdetrv2_s.csv', float_precision='round_trip').set_index('image_id').sort_index()
    replay = pd.read_csv(rtdetr, float_precision='round_trip').set_index('image_id').sort_index()
    if (not raw.index.equals(replay.index) or not raw.checkpoint_sha256.equals(replay.checkpoint_sha256)
            or not np.allclose(raw.score, replay.score, atol=1e-6, rtol=1e-5)
            or not replay.legacy_vote.isin([0, 1]).all()):
        raise ValueError('RT-DETRv2 legacy replay and scalar inference differ')
    r = replay.groupby('product_id').legacy_vote.max().reindex(frame.product_id).to_numpy()
    exported = pd.read_csv(dinomaly_errors, float_precision='round_trip')
    recall = exported[exported.criterion.eq('재현율')].groupby('item').threshold
    if not recall.nunique().eq(1).all() or set(recall.groups) != set(frame.category):
        raise ValueError('Dinomaly historical recall threshold is missing or ambiguous')
    d_threshold = recall.first().to_dict()
    mcdd = ROOT / 'workspace/mcdd_recall_test_20261202/thresholds.json'
    metadata = json.loads(mcdd.read_text())
    (mcdd_sha,) = pd.read_csv(scored / 'mcdd.csv').checkpoint_sha256.unique()
    if mcdd_sha != metadata['checkpoint_sha256']:
        raise ValueError('MCDD recall thresholds belong to another checkpoint')
    m_threshold = metadata['product']
    d = frame.dinomaly_small.ge(frame.category.map(d_threshold)).to_numpy()
    m = frame.mcdd.ge(frame.category.map(m_threshold)).to_numpy()
    return r, d.astype(int), m.astype(int), d_threshold, m_threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--holdout-manifest', type=Path)
    parser.add_argument('--legacy-rtdetr', required=True, type=Path)
    parser.add_argument('--legacy-dinomaly-errors', required=True, type=Path)
    args = parser.parse_args()
    require_training_space(args.destination, {}, 'Validation fusion')
    cohort_path = ROOT / 'workspace/realiad_10items_30000_seed42.csv'
    cohort = pd.read_csv(cohort_path)
    frame, provenance = load_product_scores(args.scores, cohort, 'validation', 'validation', MODELS)
    if len(frame) != 900 or frame.label.sum() != 450:
        raise ValueError('Expected fixed 900-product Validation cohort')
    y = frame.label.to_numpy()
    categories = frame.groupby('category', sort=True).indices
    calibration_params = calibration(frame, categories)
    predictions = {}
    configurations = {}
    ranking = []

    def save(setting, scores, **config):
        if config.get('voting'):
            prediction = scores >= 2
        else:
            _, threshold = choose_threshold(scores, y)
            config['threshold'] = threshold
            prediction = scores >= threshold
        predictions[setting] = prediction.astype(int)
        configurations[setting] = config
        ranking.append(dict(setting=setting, **metrics(y, prediction)))

    r, d, m, d_threshold, m_threshold = legacy_votes(
        frame, args.scores, args.legacy_rtdetr, args.legacy_dinomaly_errors)
    for name, vote in zip(MODELS[:3], (r, d, m), strict=True):
        key = f'legacy/{name}'
        predictions[key] = vote
        ranking.append(dict(setting=key, **metrics(y, vote)))
    save('legacy_majority', r + d + m, models=MODELS[:3], voting=True, threshold=2,
         source='historical operating points', dinomaly_thresholds=d_threshold, mcdd_thresholds=m_threshold)

    trio_list = list(combinations(range(len(MODELS)), 3))
    for name in MODELS:
        score = frame[name].to_numpy()
        save(f'single/{name}', score, models=[name], calibration='none')
    calibrated_by_prior = {
        prior: apply_calibration(frame, categories, calibration_params, prior, MODELS)
        for prior in (90, 0)
    }
    for trio in trio_list:
        names = [MODELS[i] for i in trio]
        prefix = '+'.join(names)
        vote = sum(predictions[f'single/{name}'] for name in names)
        save(f'{prefix}/majority_recalibrated', vote, models=names, voting=True,
             threshold=2, member_settings=[f'single/{name}' for name in names])
        for prior in (90, 0):
            calibrated = calibrated_by_prior[prior][:, trio]
            for exponent in (1, 2):
                x = calibrated ** exponent
                suffix = f'prior{prior}_power{exponent}'
                options = dict(models=names, prior=prior, exponent=exponent, calibration='logistic_mixture')
                save(f'{prefix}/equal/{suffix}', (x * EQUAL).sum(axis=1), **options, common=EQUAL.tolist())
                common = common_weights(x, y)
                save(f'{prefix}/common/{suffix}', (x * common).sum(axis=1), **options, common=common.tolist())
                for shrink in (.25, .5, 1.):
                    weights, score = category_weights(x, y, categories, common, shrink)
                    save(f'{prefix}/category/{suffix}_shrink{shrink:g}', score, **options,
                         common=common.tolist(), shrink=shrink,
                         item_weights={key: w.tolist() for key, w in weights.items()})

    destination = args.destination
    destination.mkdir(parents=True, exist_ok=False)
    board = pd.DataFrame(ranking)
    eligible = board[board.miss_rate.le(.05) & board.setting.str.contains('/(?:equal|common|category)/', regex=True)]
    eligible = eligible.sort_values(['micro_f1', 'miss_rate', 'setting'], ascending=[False, True, True])
    selected = eligible.iloc[0].setting
    board.to_csv(destination / 'validation_rankings.csv', index=False)
    by_trio = eligible.assign(trio=eligible.setting.str.split('/').str[0])
    by_trio.drop_duplicates('trio').to_csv(destination / 'validation_best_by_trio.csv', index=False)
    config = configurations[selected]
    chosen_weights = [dict(category=category, threshold=config['threshold'],
                           **{name: w for name, w in zip(config['models'],
                              config.get('item_weights', {}).get(category, config['common']), strict=True)})
                      for category in sorted(categories)]
    pd.DataFrame(chosen_weights).to_csv(destination / 'selected_weights.csv', index=False)
    frame.to_csv(destination / 'validation_product_scores.csv', index=False)
    decisions = pd.concat([frame[['product_id', 'category', 'split', 'label']], pd.DataFrame(predictions)], axis=1)
    decisions.to_csv(destination / 'validation_product_predictions.csv', index=False)
    pd.DataFrame(stratified(decisions, predictions)).to_csv(destination / 'validation_metrics.csv', index=False)
    from hashlib import sha256

    holdout_hash = sha256(args.holdout_manifest.read_bytes()).hexdigest() if args.holdout_manifest else None
    bundle = dict(holdout_manifest_sha256=holdout_hash, cohort_sha256=sha256(cohort_path.read_bytes()).hexdigest(),
                  selection_split='validation', independent_evaluation='not_run', selected=selected,
                  validation_products=frame.product_id.tolist(), checkpoint=provenance,
                  calibration=calibration_params, configurations=configurations)
    (destination / 'frozen_settings.json').write_text(json.dumps(bundle, indent=2, allow_nan=False))
    print(board.loc[board.setting.eq(selected)].to_string(index=False))
    verify_and_compare(frame, decisions, board, bundle, destination)


def apply_frozen(frame, categories, bundle, config):
    names = config['models']
    probabilities = apply_calibration(frame, categories, bundle['calibration'], config['prior'], names)
    x = probabilities ** config['exponent']
    weights = np.tile(config['common'], (len(frame), 1))
    for category, weight in config.get('item_weights', {}).items():
        if category in categories:
            weights[categories[category]] = weight
    return (weights * x).sum(axis=1)


def verify_and_compare(frame, decisions, board, bundle, destination):
    from sklearn.model_selection import StratifiedKFold

    selected = bundle['selected']
    recommended = '+'.join(MODELS[:3])
    selected_trio = selected.split('/')[0]
    options = {}
    for prefix in dict.fromkeys((recommended, selected_trio)):
        for strategy in ('equal', 'common', 'category'):
            subset = board[board.setting.str.startswith(f'{prefix}/{strategy}/')]
            key = subset.sort_values(['micro_f1', 'miss_rate', 'setting'], ascending=[False, True, True]).iloc[0].setting
            options[key] = bundle['configurations'][key]
    y = frame.label.to_numpy()
    categories = frame.groupby('category', sort=True).indices
    for key, config in options.items():
        actual = apply_frozen(frame, categories, bundle, config)
        predicted = actual >= config['threshold']
        if not np.array_equal(predicted, decisions[key]):
            raise ValueError(f'Frozen settings failed to reproduce decisions: {key}')
    oof = {key: np.zeros(len(frame), dtype=bool) for key in options}
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in splitter.split(frame, frame.category + '/' + frame.label.astype(str)):
        training = frame.iloc[train].reset_index(drop=True)
        scoring = frame.iloc[test].reset_index(drop=True)
        train_categories = training.groupby('category', sort=True).indices
        test_categories = scoring.groupby('category', sort=True).indices
        params = calibration(training, train_categories)
        for key, config in options.items():
            names = config['models']
            prior = config['prior']
            exponent = config['exponent']
            x = apply_calibration(training, train_categories, params, prior, names) ** exponent
            strategy = key.split('/')[1]
            common = EQUAL if strategy == 'equal' else common_weights(x, y[train])
            fold_config = config | {'common': common.tolist()}
            if strategy == 'category':
                weights, _ = category_weights(x, y[train], train_categories, common, config['shrink'])
                fold_config['item_weights'] = {k: w.tolist() for k, w in weights.items()}
            fold_bundle = {'calibration': params}
            calibration_scores = apply_frozen(training, train_categories, fold_bundle, fold_config)
            _, threshold = choose_threshold(calibration_scores, y[train])
            oof[key][test] = apply_frozen(scoring, test_categories, fold_bundle, fold_config) >= threshold
    out = pd.concat([frame[['product_id', 'category', 'label']], pd.DataFrame(oof).astype(int)], axis=1)
    out.to_csv(destination / 'validation_oof_predictions.csv', index=False)
    pd.DataFrame(stratified(out, oof)).to_csv(destination / 'validation_oof_metrics.csv', index=False)

    baseline = 'legacy_majority'
    transitions = []
    view_lookup = pd.read_csv(ROOT / 'workspace/realiad_10items_30000_seed42.csv').pivot(
        index='product_id', columns='view', values='source_relative_path')
    for key in sorted({*options, selected}):
        data = decisions[['product_id', 'category', 'label', baseline, key]].copy()
        data.columns = ['product_id', 'category', 'label', 'baseline', 'prediction']
        data = data[data.baseline.ne(data.prediction)].copy()
        data['setting'] = key
        data['change'] = np.select(
            [data.label.eq(1) & data.prediction.eq(1), data.label.eq(0) & data.prediction.eq(0),
             data.label.eq(1) & data.prediction.eq(0)],
            ['fixed_FN', 'fixed_FP', 'new_FN'], default='new_FP')
        transitions.append(data.merge(view_lookup, left_on='product_id', right_index=True, validate='one_to_one'))
    pd.concat(transitions).to_csv(destination / 'validation_changed_products.csv', index=False)


if __name__ == '__main__':
    main()
