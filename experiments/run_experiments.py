"""Run E1-E5 (and E1_long); every profile and experiment writes its own labeled artifacts."""
import argparse
import importlib
from pathlib import Path

MODULES = {
    'E1': 'main_comparison',
    'E1_long': 'long_horizon',
    'E2': 'epsilon_sensitivity',
    'E3': 'gap_sensitivity',
    'E4': 'uncertainty_analysis',
    'E5': 'ucb_sensitivity',
}


def run(profile='quick', experiments=None, config_path=None):
    return {key:importlib.import_module(MODULES[key]).run(profile,config_path)
            for key in experiments or MODULES}


def cli(defaults=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['quick','pilot','full'], default='quick')
    parser.add_argument('--experiments', nargs='+', choices=list(MODULES), default=defaults or list(MODULES))
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    run(args.profile,args.experiments,args.config)


if __name__ == '__main__':
    cli()
