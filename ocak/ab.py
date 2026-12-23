#!/usr/bin/env python3
"""Compare a product on two engines by numbers, never by eye.

  python3 ocak/ab.py PRODUCT_DIR --a stock --b REV [--runs 2] [--env K=V ...] [--require-view NAME.png ...] [-- ARGS]

PRODUCT_DIR is a Cargo binary crate that obeys the bench contract in README.md.
An engine is `stock` (the product's own Cargo.toml) or an Ocak commit.
Runs interleave A B B A so drift cancels. Prints one JSON object.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = 'https://github.com/Appgea/ocak'
if sys.platform == 'win32':
    cache_root = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local'))
elif sys.platform == 'darwin':
    cache_root = Path.home() / 'Library/Caches'
else:
    cache_root = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
CACHE = Path(os.environ.get('OCAK_AB_CACHE', cache_root / 'ocak-ab')).resolve()
SAME_RMSE = 0.02
SAME_AE = 0.005
BLANK_SD = 0.01


def on_ocak(src: Path, dst: Path, rev: str) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for name in ('src', 'Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'build.rs'):
        p = src / name
        if p.is_dir():
            shutil.copytree(p, dst / name)
        elif p.exists():
            shutil.copy2(p, dst / name)
    cargo = (dst / 'Cargo.toml').read_text(encoding='utf-8')
    line = re.search(r'^(bevy|ocak) = \{[^\n]*\}$', cargo, re.M)
    if not line:
        sys.exit('no single-line bevy or ocak dependency in Cargo.toml')
    feats = re.search(r'features = \[([^\]]*)\]', line.group(0))
    extra = [f for f in re.findall(r'"([^"]+)"', feats.group(1) if feats else '') if f != 'ocak']
    listed = ', '.join(f'"{f}"' for f in ['ocak', *extra])
    dep = f'{line.group(1)} = {{ package = "bevy", git = "{REPO}", rev = "{rev}", default-features = false, features = [{listed}] }}'
    (dst / 'Cargo.toml').write_text(cargo.replace(line.group(0), dep), encoding='utf-8')


def build(crate: Path, target: Path) -> dict:
    t = time.perf_counter()
    r = subprocess.run([shutil.which('cargo') or 'cargo', 'build', '--release', '--bins', '--message-format', 'json-render-diagnostics'], cwd=crate,
                       env={**os.environ, 'CARGO_TARGET_DIR': str(target)}, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode:
        sys.exit(f'build failed in {crate}:\n' + '\n'.join(r.stderr.splitlines()[-30:]))
    bins = [Path(msg['executable']) for line in r.stdout.splitlines() if line.startswith('{')
            if (msg := json.loads(line)).get('reason') == 'compiler-artifact'
            and msg.get('executable') and 'bin' in msg['target']['kind']]
    if len(bins) != 1:
        sys.exit(f'expected one product binary in {crate}, got {bins}')
    exe = bins[0]
    return {'exe': str(exe), 'build_s': round(time.perf_counter() - t, 1), 'bytes': exe.stat().st_size}


def pixels(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), dtype=np.float32) / 255


def run(exe: str, cwd: Path, shots: Path, env: dict, args: list) -> dict:
    if shots.exists():
        shutil.rmtree(shots)
    r = subprocess.run([exe, '--bench', '--shoot', str(shots), *args], cwd=cwd, env={**os.environ, **env},
                       capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=900)
    if r.returncode:
        sys.exit(f'{exe} exited {r.returncode}:\n' + r.stderr[-3000:])
    m = re.search(r'frame time average: ([\d.]+) ms', r.stdout)
    if not m:
        sys.exit(f'{exe} printed no frame time average (exit {r.returncode}):\n' + r.stderr[-2000:])
    pngs = sorted(shots.glob('*.png'))
    if not pngs:
        sys.exit(f'{exe} wrote no shots')
    for p in pngs:
        sd = pixels(p).std(axis=(0, 1), dtype='float64').mean()
        if sd < BLANK_SD:
            sys.exit(f'{exe} drew a blank {p.name}, so its frame time is void:\n' + r.stderr[-3000:])
    gm = re.search(r'gpu frame: ([\d.]+) ms', r.stdout)
    passes = {k: float(v) for k, v in re.findall(r'^gpu pass ([^:\n]+): ([\d.]+) ms$', r.stdout, re.M) if k != 'total'}
    adapter = re.search(r'^gpu adapter: (.+)$', r.stdout, re.M)
    return {'adapter': adapter.group(1) if adapter else None, 'frame_ms': float(m.group(1)), 'gpu_ms': float(gm.group(1)) if gm else None, 'passes': passes}


def diff(a: Path, b: Path) -> dict:
    views = {p.name for p in a.glob('*.png')}
    other = {p.name for p in b.glob('*.png')}
    if views != other:
        sys.exit(f'view names differ: {sorted(views ^ other)}')
    out = {}
    for name in sorted(views):
        left, right = pixels(a / name), pixels(b / name)
        if left.shape != right.shape:
            sys.exit(f'{name} dimensions differ: {left.shape} vs {right.shape}')
        squared = np.square(left - right).mean(axis=2)
        rmse = float(np.sqrt(squared.mean(dtype=np.float64)))
        changed = int(np.count_nonzero(squared > 0.06 ** 2))
        ae = changed / squared.size
        out[name] = {'rmse': round(rmse, 5), 'changed_px': round(ae, 6),
                     'changed_pixels': changed, 'pixels': squared.size,
                     'same': rmse < SAME_RMSE and ae < SAME_AE}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('product', type=Path)
    ap.add_argument('--a', default='stock')
    ap.add_argument('--b', required=True)
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--require-view', action='append', default=[], metavar='NAME.png',
                    help='require this shot in every run of both engines (repeatable)')
    argv = sys.argv[1:]
    cut = argv.index('--') if '--' in argv else len(argv)
    o = ap.parse_args(argv[:cut])
    rest = argv[cut + 1:]
    product = o.product.resolve()
    if any('=' not in pair or not pair.split('=', 1)[0] for pair in o.env):
        ap.error('--env needs KEY=VALUE')
    env = dict(kv.split('=', 1) for kv in o.env)
    if o.runs < 1:
        ap.error('--runs must be positive')
    if any(Path(name).name != name or Path(name).suffix != '.png' for name in o.require_view):
        ap.error('--require-view needs a PNG filename such as blocks.png')
    cache = CACHE / (product.name + '-' + hashlib.sha256(os.fsencode(product)).hexdigest()[:10])
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        compare(product, cache, Path(tmp), o, env, rest)


def compare(product, cache, work, o, env, rest):
    sides = {}
    for side, engine in (('A', o.a), ('B', o.b)):
        if engine == 'stock':
            crate = product
        else:
            crate = work / f'src-{side}'
            on_ocak(product, crate, engine)
        target = cache / ('target-' + hashlib.sha256(engine.encode()).hexdigest()[:12])
        sides[side] = {'engine': engine, **build(crate, target)}
    order = ['A', 'B', 'B', 'A'] * (o.runs // 2) + ['A', 'B'] * (o.runs % 2)
    samples = {'A': [], 'B': []}
    for side in order:
        shots = work / f'shots-{side}-{len(samples[side])}'
        samples[side].append(run(sides[side]['exe'], product, shots, env, rest))
        missing = sorted(name for name in set(o.require_view) if not (shots / name).is_file())
        if missing:
            sys.exit(f'{side} run {len(samples[side])} missing required views: {missing}')
    for side in sides:
        adapters = {s['adapter'] for s in samples[side]}
        if len(adapters) > 1:
            sys.exit(f'GPU adapter changed during {side}')
        sides[side]['adapter'] = adapters.pop()
        ms = [s['frame_ms'] for s in samples[side]]
        sides[side]['frame_ms'] = ms
        sides[side]['frame_ms_median'] = round(statistics.median(ms), 2)
        gms = [s['gpu_ms'] for s in samples[side] if s['gpu_ms'] is not None]
        if gms and len(gms) != len(ms):
            sys.exit(f'incomplete GPU samples on {side}')
        if gms:
            sides[side]['gpu_ms'] = gms
            sides[side]['gpu_ms_median'] = round(statistics.median(gms), 5)
        pkeys = sorted({k for s in samples[side] for k in s['passes']})
        if pkeys:
            gaps = {k: [i for i, s in enumerate(samples[side], 1) if k not in s['passes']] for k in pkeys}
            sides[side]['gpu_passes_median'] = {
                k: round(statistics.median(s['passes'][k] for s in samples[side]), 5)
                for k in pkeys if not gaps[k]
            }
            if any(gaps.values()):
                sides[side]['gpu_passes_missing'] = {k: runs for k, runs in gaps.items() if runs}
    a, b = sides['A']['frame_ms_median'], sides['B']['frame_ms_median']
    if sides['A']['adapter'] != sides['B']['adapter'] and all(s['adapter'] for s in sides.values()):
        sys.exit('A and B used different GPU adapters or backends')
    pairs = [diff(work / f'shots-A-{i}', work / f'shots-B-{i}') for i in range(o.runs)]
    if any(pair.keys() != pairs[0].keys() for pair in pairs):
        sys.exit('view names changed between runs')
    changed = {}
    for i, pair in enumerate(pairs, 1):
        for view, metrics in pair.items():
            if not metrics['same']:
                changed.setdefault(view, []).append(i)
    out = {'product': str(product), 'order': order, 'A': sides['A'], 'B': sides['B'],
           'frame_change': round((b - a) / a, 4), 'images': pairs[-1], 'image_pairs': pairs,
           'changed_views': changed}
    if 'gpu_ms_median' in sides['A'] and 'gpu_ms_median' in sides['B']:
        ga, gb = sides['A']['gpu_ms_median'], sides['B']['gpu_ms_median']
        out['gpu_change'] = round((gb - ga) / ga, 4)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
