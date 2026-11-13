import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mab_project.visualization import make_figures

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["quick", "final"], default="final")
    args = parser.parse_args()
    data = json.loads((ROOT / "results" / args.profile / "experiments.json").read_text())
    make_figures(data, ROOT / "figures" / args.profile)
    print("Figures generated from saved results.")
