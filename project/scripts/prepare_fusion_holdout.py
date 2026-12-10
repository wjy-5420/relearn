"""Freeze a canonical Test candidate excluded from the documented checkpoint cohorts."""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from review_product_fusion import ROOT, VIEWS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--mv-root', type=Path, default=ROOT.parent / 'MV')
    args = parser.parse_args()
    release = args.mv_root / 'outputs/gpu_release_v2_verified/manifests'
    columns = ['image_id', 'product_id', 'category', 'view', 'split', 'source_relative_path', 'source_sha256',
               'requires_evaluation_leakage_review', 'status', 'mask_path', 'defect_type',
               'original_width', 'original_height', 'annotation_status']
    original = pd.read_csv(release / 'canonical.csv', usecols=columns, keep_default_na=False)
    eligible = pd.read_csv(release / 'eligibility.csv', usecols=['image_id', 'anomaly_image_eval_eligible'])
    paths = ROOT / 'workspace'
    seed = pd.read_csv(paths / 'realiad_10items_30000_seed42.csv', keep_default_na=False)
    joined = pd.read_csv(paths / 'realiad_10items_30000_joined.csv', keep_default_na=False)
    keys = ['image_id', 'source_relative_path', 'product_id', 'view', 'split', 'status', 'product_label']
    if not seed[keys].equals(joined[keys]):
        raise ValueError('Seed and annotated cohorts differ')
    overlap = original[original.source_relative_path.isin(seed.source_relative_path)]
    if overlap.source_relative_path.nunique() != len(seed) or overlap.source_sha256.eq('').any():
        raise ValueError('Canonical fingerprints unavailable for the documented cohort')
    candidates = original[original.split.eq('test') & original.category.isin(seed.category)].merge(
        eligible, on='image_id', validate='one_to_one')
    rejected = (candidates.product_id.isin(seed.product_id) |
                candidates.source_sha256.isin(overlap.source_sha256) |
                candidates.requires_evaluation_leakage_review |
                ~candidates.anomaly_image_eval_eligible | candidates.source_sha256.eq(''))
    good = candidates.loc[~rejected].copy()
    complete = good.groupby('product_id').view.agg(lambda values: sorted(values.tolist()) == VIEWS)
    good = good[good.product_id.isin(complete[complete].index)].copy()
    good['product_label'] = good.product_id.str.split('/').str[1].str.lower()
    if not good.product_label.isin({'ok', 'ng'}).all():
        raise ValueError('Unknown product label in the canonical Test manifest')
    any_defect = good.status.eq('NG').groupby(good.product_id).any()
    product_labels = good.drop_duplicates('product_id').set_index('product_id').product_label.eq('ng')
    if not any_defect.eq(product_labels).all():
        raise ValueError('Canonical image and product labels disagree')
    data_root = args.mv_root / 'dataset'
    for row in good.itertuples():
        if not (data_root / row.source_relative_path).is_file():
            raise FileNotFoundError(row.source_relative_path)
    good = good.sort_values(['category', 'product_id', 'view'])
    out = args.destination
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as stream:
        good.to_csv(stream, index=False)
    print(f'{good.product_id.nunique()} products, {len(good)} images, sha256={hashlib.sha256(out.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    main()
