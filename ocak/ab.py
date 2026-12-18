#!/usr/bin/env python3
"""Compare a product on two engines by numbers, never by eye.

  python3 ocak/ab.py PRODUCT_DIR --a stock --b REV [--runs 2] [--env K=V ...] [-- ARGS]

PRODUCT_DIR is a Cargo binary crate that obeys the bench contract in README.md.
An engine is `stock` (the product's own Cargo.toml) or an Ocak commit.
Runs interleave A B B A so drift cancels. Prints one JSON object.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = 'https://github.com/Appgea/ocak'
CACHE = Path.home() / 'Library/Caches/ocak-ab'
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
    cargo = (dst / 'Cargo.toml').read_text()
    line = re.search(r'^(bevy|ocak) = \{[^\n]*\}$', cargo, re.M)
    if not line:
        sys.exit('no single-line bevy or ocak dependency in Cargo.toml')
    feats = re.search(r'features = \[([^\]]*)\]', line.group(0))
    extra = [f for f in re.findall(r'"([^"]+)"', feats.group(1) if feats else '') if f != 'ocak']
    listed = ', '.join(f'"{f}"' for f in ['ocak', *extra])
    dep = f'ocak = {{ package = "bevy", git = "{REPO}", rev = "{rev}", default-features = false, features = [{listed}] }}'
    (dst / 'Cargo.toml').write_text(cargo.replace(line.group(0), dep))
    for f in (dst / 'src').rglob('*.rs'):
        f.write_text(re.sub(r'\bbevy::', 'ocak::', f.read_text()))


def build(crate: Path, target: Path) -> dict:
    t = time.time()
    r = subprocess.run(['cargo', 'build', '--release', '--message-format', 'short'], cwd=crate,
                       env={**os.environ, 'CARGO_TARGET_DIR': str(target)}, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f'build failed in {crate}:\n' + '\n'.join(r.stderr.splitlines()[-30:]))
    bins = [p for p in (target / 'release').iterdir() if p.is_file() and os.access(p, os.X_OK) and not p.suffix]
    exe = max(bins, key=lambda p: p.stat().st_mtime)
    return {'exe': str(exe), 'build_s': round(time.time() - t, 1), 'bytes': exe.stat().st_size}


def run(exe: str, cwd: Path, shots: Path, env: dict, args: list) -> dict:
    if shots.exists():
        shutil.rmtree(shots)
    r = subprocess.run([exe, '--bench', '--shoot', str(shots), *args], cwd=cwd, env={**os.environ, **env},
                       capture_output=True, text=True, timeout=900)
    m = re.search(r'frame time average: ([\d.]+) ms', r.stdout)
    if not m:
        sys.exit(f'{exe} printed no frame time average (exit {r.returncode}):\n' + r.stderr[-2000:])
    pngs = sorted(shots.glob('*.png'))
    if not pngs:
        sys.exit(f'{exe} wrote no shots')
    for p in pngs:
        sd = float(subprocess.run(['magick', str(p), '-format', '%[fx:standard_deviation]', 'info:'],
                                  capture_output=True, text=True).stdout or 0)
        if sd < BLANK_SD:
            sys.exit(f'{exe} drew a blank {p.name}, so its frame time is void:\n' + r.stderr[-3000:])
    gm = re.search(r'gpu frame: ([\d.]+) ms', r.stdout)
    passes = {k: float(v) for k, v in re.findall(r'^gpu pass ([^:]+): ([\d.]+) ms$', r.stdout, re.M) if k != 'total'}
    return {'frame_ms': float(m.group(1)), 'gpu_ms': float(gm.group(1)) if gm else None, 'passes': passes}


def diff(a: Path, b: Path) -> dict:
    out = {}
    for pa in sorted(a.glob('*.png')):
        pb = b / pa.name
        if not pb.exists():
            out[pa.name] = 'missing in B'
            continue
        metric = lambda *m: subprocess.run(['magick', 'compare', *m, str(pa), str(pb), 'null:'],
                                           capture_output=True, text=True).stderr
        rmse = float(re.search(r'\(([\d.e-]+)\)', metric('-metric', 'RMSE')).group(1))
        ae = float(re.search(r'\(([\d.e-]+)\)', metric('-metric', 'AE', '-fuzz', '6%')).group(1))
        out[pa.name] = {'rmse': round(rmse, 4), 'changed_px': round(ae, 5), 'same': rmse < SAME_RMSE and ae < SAME_AE}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('product', type=Path)
    ap.add_argument('--a', default='stock')
    ap.add_argument('--b', required=True)
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--env', action='append', default=[])
    argv = sys.argv[1:]
    cut = argv.index('--') if '--' in argv else len(argv)
    o = ap.parse_args(argv[:cut])
    rest = argv[cut + 1:]
    product = o.product.resolve()
    env = dict(kv.split('=', 1) for kv in o.env)
    work = CACHE / product.name
    sides = {}
    for side, engine in (('A', o.a), ('B', o.b)):
        if engine == 'stock':
            crate = product
        else:
            crate = work / f'src-{engine[:12]}'
            on_ocak(product, crate, engine)
        sides[side] = {'engine': engine, **build(crate, work / f'target-{engine[:12]}')}
    order = ['A', 'B', 'B', 'A'] * ((o.runs + 1) // 2)
    samples = {'A': [], 'B': []}
    for side in order:
        samples[side].append(run(sides[side]['exe'], product, work / f'shots-{side}', env, rest))
    for side in sides:
        ms = [s['frame_ms'] for s in samples[side]]
        sides[side]['frame_ms'] = ms
        sides[side]['frame_ms_median'] = round(statistics.median(ms), 2)
        gms = [s['gpu_ms'] for s in samples[side] if s['gpu_ms'] is not None]
        if gms:
            sides[side]['gpu_ms'] = gms
            sides[side]['gpu_ms_median'] = round(statistics.median(gms), 2)
        pkeys = sorted({k for s in samples[side] for k in s['passes']})
        if pkeys:
            sides[side]['gpu_passes_median'] = {
                k: round(statistics.median(s['passes'][k] for s in samples[side] if k in s['passes']), 2)
                for k in pkeys
            }
    a, b = sides['A']['frame_ms_median'], sides['B']['frame_ms_median']
    out = {'product': str(product), 'A': sides['A'], 'B': sides['B'],
           'frame_change': round((b - a) / a, 4), 'images': diff(work / 'shots-A', work / 'shots-B')}
    if 'gpu_ms_median' in sides['A'] and 'gpu_ms_median' in sides['B']:
        ga, gb = sides['A']['gpu_ms_median'], sides['B']['gpu_ms_median']
        out['gpu_change'] = round((gb - ga) / ga, 4)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
