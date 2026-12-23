import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mab_project.plotting import dataset_figures, experiment_figures, report_figures

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Generate shared experiment, data-diagnostic, and report figures.')
    p.add_argument('--profile',choices=['quick','pilot','full'],default='full')
    p.add_argument('--skip-report',action='store_true',help='Skip generating compact PDFs in report/figures/')
    args=p.parse_args()
    dataset_figures(ROOT/'data/processed',ROOT/'results/figures/dataset')
    experiment_figures(ROOT,args.profile)
    if args.profile=='full' and not args.skip_report:
        report_figures(ROOT,args.profile)
    print('Generated data diagnostics, executed-experiment figures, and report figures.')
