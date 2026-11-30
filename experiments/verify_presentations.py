"""Verify the selected six-page presentation without writing verification JSON.

Reads saved results and PDFs only. Does not run numerical bandit experiments.
Requires Poppler pdfinfo/pdftotext and compiled decks. Visual inspection is
separate: a successful check here cannot establish visual readability.
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRES = ROOT / "presentation"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    manifest = json.loads((PRES / "asset_manifest.json").read_text())
    for path, checksum in manifest["sources"].items():
        assert digest(ROOT / path) == checksum, path
    info = subprocess.check_output(["pdfinfo", str(PRES / "main.pdf")], text=True)
    assert int(re.search(r"Pages:\s+(\d+)", info)[1]) == 6
    text = subprocess.check_output(["pdftotext", str(PRES / "main.pdf"), "-"], text=True)
    for value in manifest["main_final"].values():
        assert f"{value['mean']:.1f}" in text
    assert "500 independent runs" in text
    assert "Error bars: 95% confidence intervals for mean regret" in text
    assert all(label in text for label in ["20k", "40k", "60k", "80k", "100k"])
    assert "December 2, 2026" in text
    assert "assessment reports and presentation rehearsal" not in text
    assert "Wilson" in text and "1.0236%" in text
    for arm in [71, 74, 16, 76, 53, 37, 47, 60]:
        assert str(arm) in text
    log = (PRES / "build/main.log").read_text()
    assert not re.search(r"Overfull|Underfull|LaTeX Warning|Missing character", log)
    inputs = (PRES / "build/main.fls").read_text()
    for dependency in ["main_regret.pdf", "epsilon_sensitivity.pdf", "eight_arm_ctr.pdf",
                       "results_table.tex", "experiment_settings.tex"]:
        assert dependency in inputs
    notes = (PRES / "speaker_notes.md").read_text()
    spoken = re.findall(r"<!-- spoken:start -->(.*?)<!-- spoken:end -->", notes, re.S)
    assert len(spoken) == 6
    script = (PRES / "script.md").read_text()
    assert spoken == re.findall(r"<!-- spoken:start -->(.*?)<!-- spoken:end -->", script, re.S)
    assert "Q&A" in notes and "Q&A" in script
    counts = [len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b", part)) for part in spoken]
    seconds = sum(counts) * 60 / 115 + 15
    assert seconds < 270
    print(f"Presentation: 6 pages, no layout warnings, {sum(counts)} spoken words.")
    print(f"Estimated {seconds:.1f}s at 115 words/minute plus 15s of pauses; rehearse aloud.")
    print("Saved source checksums, displayed results, and notes/script consistency verified. No JSON written.")


if __name__ == "__main__":
    run()
