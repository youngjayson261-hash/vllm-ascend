#!/usr/bin/env python3
"""Create a fresh v2 case directory (run inside the container).

usage: dv_setup_case_v2.py NAME POLICY TAU DEVICES SELECTION [SOURCE]
POLICY: baseline (TAU must be 0) | tau010/tau015/tau020/tau025 | tau0001 (tau=1e-3, link-overhead probe) | dump (full-tree dump, TAU tiny)
"""
import hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path('/workspace/dv-gear-prose-20261130-a1')
SRC_CASE = ROOT / 'cases/dv-gear-prose-timing2'
MANIFESTS = {'source-dv-a6': 'source-dv-a6-manifest.json', 'source-dv-a7': 'source-dv-a7-manifest.json',
           'source-dv-a8': 'source-dv-a8-manifest.json', 'source-dv-a9': 'source-dv-a9-manifest.json', 'source-dv-a10': 'source-dv-a10-manifest.json',
            'source-dv-a11': 'source-dv-a11-manifest.json',
            'source-dv-a12': 'source-dv-a12-manifest.json',
            'source-dv-a13': 'source-dv-a13-manifest.json',
            'source-dv-a14': 'source-dv-a14-manifest.json',
            'source-dv-a15': 'source-dv-a15-manifest.json'}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

name, policy, tau, devices, selection = sys.argv[1:6]
source = sys.argv[6] if len(sys.argv) > 6 else 'source-dv-a6'
assert policy in ('baseline', 'tau010', 'tau015', 'tau020', 'tau025', 'tau0001', 'dump')
assert devices in ('2,7', '4,5')
assert source in MANIFESTS, source
CASE = ROOT / 'cases' / name
assert not CASE.exists(), CASE
spec = json.loads((SRC_CASE / 'launch.json').read_bytes())
spec['policy'] = policy
spec['devices'] = devices
spec['selection'] = selection
spec['runner'] = 'v2'
spec['source'] = source
spec['source_manifest'] = MANIFESTS[source]
spec['source_manifest_sha256'] = sha(ROOT / spec['source_manifest'])
spec['engine']['additional_config']['tree_spec_config']['tau'] = float(tau)
if name.startswith('prof-'):
    # torch profiler on the warmup request only; the engine must be created with profiler_config
    spec['profile_warmup'] = True
    spec['engine']['profiler_config'] = {'profiler': 'torch', 'torch_profiler_dir': str(CASE / 'torch-profiler')}
files = {k: v for k, v in spec['files'].items() if k not in ('selection.json', 'diagnostics/run_case.py')}
files['diagnostics/run_case_v2.py'] = sha(ROOT / 'diagnostics/run_case_v2.py')
if 'diagnostics/dv_timing.py' in files:
    files['diagnostics/dv_timing.py'] = sha(ROOT / 'diagnostics/dv_timing.py')
files[selection] = sha(ROOT / selection)
spec['files'] = dict(sorted(files.items()))
CASE.mkdir()
(CASE / 'launch.json').write_text(json.dumps(spec, indent=2) + '\n')
shutil.copy2(ROOT / 'diagnostics/run_case_v2.py', CASE / 'run_case.py')
for extra in ('run_case_compat.py', 'RUN_ONCE'):
    shutil.copy2(SRC_CASE / extra, CASE / extra)
(CASE / 'preclaim-readiness.json').write_text(json.dumps(dict(
    status='preclaim_ready', case=name, policy=policy, tau=float(tau), devices=devices, selection=selection,
    note='dynamic-verification v2 runner; source ' + source), indent=2) + '\n')
print('case ready', CASE.name, policy, tau, devices, selection, source, 'files', len(spec['files']))
