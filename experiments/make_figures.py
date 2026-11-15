import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mab_project.plotting import dataset_figures,experiment_figures

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Generate shared experiment and data-diagnostic figures.')
    p.add_argument('--profile',choices=['quick','pilot','full'],default='full')
    args=p.parse_args()
    dataset_figures(ROOT/'data/processed',ROOT/'results/figures/dataset')
    experiment_figures(ROOT,args.profile)
    print('Generated data diagnostics and available executed-experiment figures.')
