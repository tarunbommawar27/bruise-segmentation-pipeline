#!/usr/bin/env python3
import argparse, sys, logging, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

config.make_dirs()
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    handlers=[logging.FileHandler(config.HEALTH_LOG), logging.StreamHandler(sys.stdout)])
log = logging.getLogger('pick_best')


# This function chooses the best labeler and model using Task A white-light Dice results.
def pick_taskA():
    csv = config.RESULTS_DIR/'dice_scores_taskA_WL.csv'
    if not csv.exists():
        log.error('Missing %s', csv); return False
    df = pd.read_csv(csv)
    if df.empty:
        log.error('Empty Task A csv'); return False
    labeler_dice = df.groupby('labeler')['mean_dice'].mean().sort_values(ascending=False)
    model_dice = df.groupby('model')['mean_dice'].mean().sort_values(ascending=False)
    best_labeler = labeler_dice.index[0]
    best_model = model_dice.index[0]
    config.BEST_LABELER_FILE.write_text(best_labeler)
    summary = {'best_labeler': best_labeler, 'best_labeler_dice': float(labeler_dice.iloc[0]),
               'best_model_on_intersection': best_model, 'labeler_mean_dice': labeler_dice.to_dict(),
               'model_mean_dice': model_dice.to_dict()}
    utils.save_json(config.RESULTS_DIR/'taskA_WL_summary.json', summary)
    utils.update_status('best_labeler', best_labeler)
    utils.update_status('07_pick_taskA', 'DONE')
    log.info('Best labeler: %s', best_labeler)
    return True


# This function chooses the best labeler separately for each Task B wavelength.
def pick_taskB():
    out = {}
    for wl in config.TASK_B_WAVELENGTHS:
        csv = config.RESULTS_DIR/f'dice_scores_taskB_{wl}.csv'
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        if df.empty: continue
        s = df.groupby('labeler')['mean_dice'].mean().sort_values(ascending=False)
        out[wl] = {'best_labeler': s.index[0], 'best_dice': float(s.iloc[0]), 'all': s.to_dict()}
    utils.save_json(config.BEST_PER_WL_FILE, out)
    utils.update_status('07_pick_taskB', 'DONE')
    return True


# This function chooses the best model after training on the full dataset.
def pick_full_best_model():
    csv = config.RESULTS_DIR/'dice_scores_taskA_full_WL.csv'
    if not csv.exists():
        return False
    df = pd.read_csv(csv)
    if df.empty: return False
    s = df.groupby('model')['mean_dice'].mean().sort_values(ascending=False)
    best = s.index[0]
    config.BEST_MODEL_FILE.write_text(best)
    utils.save_json(config.RESULTS_DIR/'full_WL_best_model_summary.json', {'best_model': best, 'all': s.to_dict()})
    utils.update_status('best_model', best)
    return True

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['taskA','taskB','full'])
    args = ap.parse_args()
    if args.mode == 'taskA': ok = pick_taskA()
    elif args.mode == 'taskB': ok = pick_taskB()
    else: ok = pick_full_best_model()
    sys.exit(0 if ok else 1)
