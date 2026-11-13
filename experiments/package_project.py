"""Create a portable project bundle and a SHA-256 manifest of submitted files."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
directories = ['configs', 'src', 'experiments', 'tests', 'notebooks', 'results/final',
               'figures/final', 'report', 'presentation', 'docs']
suffixes = {'.py', '.mjs', '.ipynb', '.md', '.json', '.csv', '.pdf', '.svg', '.png',
            '.tex', '.bib', '.pptx', '.txt'}
paths = []
for folder in directories:
    for p in (ROOT / folder).rglob('*'):
        if p.is_file() and not p.is_symlink() and 'node_modules' not in p.parts and '__pycache__' not in p.parts and p.suffix in suffixes:
            paths.append(p)
for name in ['README.md', 'requirements.txt', 'requirements-tested.txt', 'pyproject.toml',
             '.gitignore', 'proposal.pdf', 'proposal.tex', 'bandit_experiments.ipynb']:
    paths.append(ROOT / name)
paths = sorted(set(paths))
manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
output = ROOT / 'output'
output.mkdir(exist_ok=True)
(output / 'SHA256SUMS.json').write_text(json.dumps(manifest, indent=2) + '\n')
target = output / 'multi-armed-bandits-project.zip'
with ZipFile(target, 'w', ZIP_DEFLATED, compresslevel=6) as z:
    for p in paths:
        z.write(p, 'multi-armed-bandits/' + str(p.relative_to(ROOT)))
    z.write(output / 'SHA256SUMS.json', 'multi-armed-bandits/SHA256SUMS.json')
with ZipFile(target) as z:
    assert z.testzip() is None
print(f'Packaged {len(paths)} files, {target.stat().st_size:,} bytes: {target}')
