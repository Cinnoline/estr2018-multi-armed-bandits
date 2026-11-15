"""Reproduce the logic preserved in data/scripts.ipynb, with chunked CSV input."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from mab_project.preprocessing import preprocess

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'data/all.csv')
    parser.add_argument('--output', type=Path, default=ROOT/'data/processed')
    parser.add_argument('--selection', type=Path, default=ROOT/'configs/selection.json')
    parser.add_argument('--chunksize', type=int, default=100000)
    args = parser.parse_args()
    preprocess(args.input, args.output, args.selection, args.chunksize)
