"""Offline ARI/NMI evaluation after predictions have been saved."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True, help='CSV with barcode and reference columns')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prediction = pd.read_csv(args.predictions, dtype={'barcode': str})
    truth = pd.read_csv(args.labels, dtype={'barcode': str, 'reference': str}, keep_default_na=False)
    merged = prediction.merge(truth, on='barcode', how='left', validate='one_to_one', indicator=True)
    if not (merged['_merge'] == 'both').all():
        raise ValueError('Each predicted barcode needs a reference row. Use blank reference values for unlabeled spots.')
    valid = ~merged.reference.str.strip().str.lower().isin(['', 'nan', 'na', 'none', 'unknown', 'unassigned'])
    if not valid.any():
        raise ValueError('No valid labels available')
    result = dict(labeled_spots=int(valid.sum()),
                  ARI=adjusted_rand_score(merged.loc[valid, 'reference'], merged.loc[valid, 'pred_Q']),
                  NMI=normalized_mutual_info_score(merged.loc[valid, 'reference'], merged.loc[valid, 'pred_Q']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
