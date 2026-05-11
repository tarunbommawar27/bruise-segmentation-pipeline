#!/usr/bin/env python3
import argparse, sys, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

config.make_dirs()
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    handlers=[logging.FileHandler(config.HEALTH_LOG), logging.StreamHandler(sys.stdout)])
log = logging.getLogger('train_yolo')


# This function loads the train, validation, and test split for the requested task and wavelength.
def get_split(task, wavelength, labeler, full):
    split_dir = (config.U_SPLITS_FULL/labeler) if full else config.U_SPLITS_INTERSECTION
    split = {k: utils.read_split(split_dir/f'{k}.txt') for k in ['train','val','test']}
    if wavelength != 'all':
        split = {k: utils.filter_stems_by_wavelength(v, wavelength) for k,v in split.items()}
    return split


# This function trains one YOLO segmentation model for a specific task, wavelength, and labeler.
def train(task, wavelength, labeler, model_name, full=False):
    from ultralytics import YOLO
    utils.set_seed(config.SEED)
    key = config.experiment_key(task, wavelength, labeler, model_name, full)
    status = utils.load_json(config.STATUS_FILE, {})
    if status.get(key) == 'DONE':
        log.info('Already done: %s', key); return True
    weights = config.YOLO_WEIGHTS[model_name]
    if not weights.exists():
        log.error('Missing weights: %s', weights); utils.update_status(key, 'FAILED_MISSING_WEIGHTS'); return False
    split = get_split(task, wavelength, labeler, full)
    if not split['train'] or not split['val']:
        log.error('No train/val data for %s train=%d val=%d', key, len(split['train']), len(split['val']))
        utils.update_status(key, 'FAILED_NO_DATA'); return False
    dataset_dir, yaml_path = utils.prepare_yolo_dataset(key, split, labeler)
    out_dir = config.trained_model_dir(task, wavelength, labeler, model_name, full)
    out_dir.mkdir(parents=True, exist_ok=True)
    lr = config.get_yolo_lr(labeler, model_name)
    log.info('Training %s train=%d val=%d test=%d lr=%s', key, len(split['train']), len(split['val']), len(split['test']), lr)
    model = YOLO(str(weights))
    try:
        model.train(data=str(yaml_path), imgsz=config.YOLO_IMGSZ, epochs=config.YOLO_EPOCHS,
                    patience=config.YOLO_PATIENCE, batch=config.YOLO_BATCH, lr0=lr,
                    seed=config.SEED, project=str(out_dir.parent), name=out_dir.name,
                    exist_ok=True, verbose=True)
    except Exception as e:
        log.exception('Training failed: %s', e)
        utils.update_status(key, 'FAILED_TRAIN')
        return False
    best = out_dir/'weights'/'best.pt'
    results = out_dir/'results.csv'
    if not best.exists():
        log.error('Health fail, no best.pt: %s', best); utils.update_status(key, 'FAILED_NO_BEST'); return False
    if not results.exists():
        log.warning('results.csv missing but best.pt exists: %s', key)
    utils.update_status(key, 'DONE')
    utils.update_status(f'{key}_model_path', str(best))
    return True

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True)
    ap.add_argument('--wavelength', required=True)
    ap.add_argument('--labeler', required=True, choices=config.LABELERS)
    ap.add_argument('--model', required=True, choices=config.YOLO_MODELS)
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()
    ok = train(args.task, args.wavelength, args.labeler, args.model, args.full)
    sys.exit(0 if ok else 1)
