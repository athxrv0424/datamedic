"""Export a reproducible DataMedic JSON report without starting the UI."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine
from engine import prepare, diagnose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, help='Optional local classification dataset')
    parser.add_argument('--demo', choices=['breast-cancer', 'wine'], default='breast-cancer')
    parser.add_argument('--target', default='target')
    parser.add_argument('--model', choices=['logistic', 'forest'], default='logistic')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('outputs/demo-report.json'))
    args = parser.parse_args()
    frame = pd.read_csv(args.csv) if args.csv else (load_wine if args.demo == 'wine' else load_breast_cancer)(as_frame=True).frame
    X, y = prepare(frame, args.target)
    report = diagnose(X, y, args.seed, args.model)
    report['dataset'] = args.csv.name if args.csv else args.demo
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Saved {args.output.resolve()}')
    print(f"Baseline macro F1: {report['baseline_f1']:.4f}")


if __name__ == '__main__':
    main()
