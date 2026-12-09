"""Apply the single frozen fusion to the predeclared canonical holdout candidate."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from fit_product_fusion import apply_frozen, load_product_scores
from review_product_fusion import stratified
from training_storage import require_training_space


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('holdout_manifest', type=Path)
    parser.add_argument('scores', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    require_training_space(args.destination, {}, 'Holdout')
    bundle = json.loads(args.bundle.read_text())
    fingerprint = hashlib.sha256(args.holdout_manifest.read_bytes()).hexdigest()
    if bundle.get('holdout_manifest_sha256') != fingerprint:
        raise ValueError('Holdout manifest differs from the one declared before selection')
    cohort = pd.read_csv(args.holdout_manifest)
    config = bundle['configurations'][bundle['selected']]
    frames, provenance = load_product_scores(args.scores, cohort, 'test',
                                              'canonical_holdout_independence_unverified', config['models'])
    if set(frames.product_id) & set(bundle['validation_products']):
        raise ValueError('Holdout and Validation products overlap')
    for name, artifact in provenance.items():
        if artifact != bundle['checkpoint'][name]:
            raise ValueError(f'Checkpoint or aggregation differs for {name}')
    categories = frames.groupby('category', sort=True).indices
    frames['fusion_score'] = apply_frozen(frames, categories, bundle, config)
    frames['prediction'] = frames.fusion_score.ge(config['threshold']).astype(int)
    stats = pd.DataFrame(stratified(frames, ['prediction']))
    args.destination.mkdir(parents=True, exist_ok=False)
    frames.to_csv(args.destination / 'holdout_product_predictions.csv', index=False)
    stats.to_csv(args.destination / 'holdout_metrics.csv', index=False)
    (args.destination / 'holdout_provenance.json').write_text(json.dumps({
        'setting': bundle['selected'],
        'development_overlap': 'no match in two documented cohort manifests by product, path, or canonical SHA-256',
        'independence': 'unverified beyond the documented cohorts',
        'manifest_sha256': fingerprint,
        'frozen_bundle_sha256': hashlib.sha256(args.bundle.read_bytes()).hexdigest(),
        'checkpoints': provenance,
    }, indent=2))
    print(stats[stats.category.eq('ALL')].to_string(index=False))


if __name__ == '__main__':
    main()
