#!/usr/bin/env python3
from pathlib import Path
from datetime import datetime
import sys, json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

# This function returns a simple status symbol for DONE, failed, or pending values.
def sym(v):
    if v == 'DONE': return '✓'
    if isinstance(v, str) and 'FAIL' in v: return '✗'
    return ' '

# This function prints a readable status summary for the whole pipeline.
def main():
    s = utils.load_json(config.STATUS_FILE, {})
    print('='*90)
    print(f'  BRUISE PIPELINE FC STATUS [{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}]')
    print('='*90)
    print('\n[SETUP]')
    for k in ['00_build_universal_dataset','01_split']:
        print(f'  [{sym(s.get(k))}] {k:<30} {s.get(k,"")}')
    print(f"  intersection_size: {s.get('intersection_size','?')}")
    print('\n[GPU A — TASK A WHITE LIGHT INTERSECTION]')
    for model in config.ALL_MODELS:
        done = 0
        for l in config.LABELERS:
            if s.get(config.experiment_key('taskA','N',l,model,False)) == 'DONE': done += 1
        print(f'  {model:<12} {done}/{len(config.LABELERS)} done')
    print('\n[BEST LABELER]')
    if config.BEST_LABELER_FILE.exists(): print(' ', config.BEST_LABELER_FILE.read_text().strip())
    else: print('  not yet determined')
    print('\n[GPU A — TASK B PER WAVELENGTH]')
    for wl in config.TASK_B_WAVELENGTHS:
        total = len(config.LABELERS)*len(config.ALL_MODELS)
        done = sum(1 for l in config.LABELERS for m in config.ALL_MODELS if s.get(config.experiment_key('taskB',wl,l,m,False))=='DONE')
        print(f'  {wl:<5} {done}/{total} trained')
    print('\n[GPU A — TASK C MERGED]')
    total = len(config.LABELERS)*len(config.ALL_MODELS)
    done = sum(1 for l in config.LABELERS for m in config.ALL_MODELS if s.get(config.experiment_key('taskC','all',l,m,False))=='DONE')
    print(f'  merged {done}/{total} trained')
    print('\n[GPU B — FULL DATASET]')
    if not config.BEST_LABELER_FILE.exists():
        print('  waiting for best_labeler.txt')
    else:
        bl = config.BEST_LABELER_FILE.read_text().strip()
        print('  best labeler:', bl)
        for model in config.ALL_MODELS:
            print(f"  {model:<12} {s.get(config.experiment_key('taskA','N',bl,model,True),'')}")
        if config.BEST_MODEL_FILE.exists(): print('  best model:', config.BEST_MODEL_FILE.read_text().strip())
    print('\nRecent health log:')
    if config.HEALTH_LOG.exists():
        lines = config.HEALTH_LOG.read_text(errors='ignore').splitlines()[-10:]
        for line in lines: print(' ', line)
    print('='*90)

if __name__ == '__main__': main()
