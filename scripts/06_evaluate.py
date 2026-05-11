#!/usr/bin/env python3
import argparse, sys, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

config.make_dirs()
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    handlers=[logging.FileHandler(config.HEALTH_LOG), logging.StreamHandler(sys.stdout)])
log = logging.getLogger('evaluate')


# This function loads test filenames and filters them by wavelength when needed.
def get_test_stems(wavelength, labeler, full):
    split_dir = (config.U_SPLITS_FULL/labeler) if full else config.U_SPLITS_INTERSECTION
    stems = utils.read_split(split_dir/'test.txt')
    return utils.filter_stems_by_wavelength(stems, wavelength) if wavelength != 'all' else stems

# This function finds a file by checking each allowed extension in a folder.
def find_file(root, stem, exts):
    for e in exts:
        p = Path(root)/f'{stem}{e}'
        if p.exists(): return p
    return None


# This function adds or updates one evaluation result row in a CSV file.
def append_csv(row, csv_path):
    import pandas as pd
    csv_path = Path(csv_path); csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        old = old[old['task_key'] != row['task_key']] if 'task_key' in old else old
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(csv_path, index=False)


# This function evaluates a trained model on the test split and saves Dice results.
def run(task, wavelength, labeler, model_name, output_csv, full=False):
    import cv2, numpy as np, torch
    from tqdm import tqdm
    from torch.utils.data import DataLoader
    import torch.nn.functional as F
    status = utils.load_json(config.STATUS_FILE, {})
    key = config.experiment_key(task, wavelength, labeler, model_name, full)
    if status.get(key) != 'DONE':
        log.error('Training not DONE for %s. Skipping eval.', key); return {}
    model_path = status.get(f'{key}_model_path')
    stems = get_test_stems(wavelength, labeler, full)
    if not stems:
        log.error('No test stems for %s', key); return {}
    thresholds = utils.load_json(config.RESULTS_DIR/'thresholds.json', {})
    temps = utils.load_json(config.RESULTS_DIR/'temperatures.json', {})
    th = float(thresholds.get(key, 0.5)); T = float(temps.get(key, 1.0))
    dice_scores, per_image = [], []
    log.info('Evaluating %s n=%d th=%.2f T=%.3f', key, len(stems), th, T)
    try:
        if model_name.startswith('yolo'):
            from ultralytics import YOLO
            model = YOLO(model_path)
            for stem in tqdm(stems, desc=f'Eval {key}'):
                img_p = find_file(config.U_IMAGES_ALL, stem, config.IMAGE_EXTS); mask_p = find_file(config.U_MASKS[labeler], stem, config.MASK_EXTS)
                if img_p is None or mask_p is None: continue
                gt = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                if gt is None: continue
                res = model.predict(str(img_p), device=0, verbose=False)[0]
                pred = np.zeros(gt.shape, dtype=np.float32)
                if res.masks is not None:
                    for m in res.masks.data:
                        mr = cv2.resize(m.cpu().numpy(), (gt.shape[1], gt.shape[0]))
                        pred = np.maximum(pred, mr)
                pred = utils.apply_temperature_probs(pred, T)
                d = utils.compute_dice_per_image(pred, gt, th)
                dice_scores.append(d); per_image.append({'filename': stem, 'dice': d, 'wavelength': config.parse_wavelength(stem)})
        else:
            from transformers import SegformerForSemanticSegmentation
            ds = utils.BruiseDataset(stems, config.U_IMAGES_ALL, config.U_MASKS[labeler], utils.get_val_transforms())
            loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=2)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = SegformerForSemanticSegmentation.from_pretrained(model_path, local_files_only=True).to(device)
            model.eval()
            with torch.no_grad():
                for imgs, masks, batch_stems in tqdm(loader, desc=f'Eval {key}'):
                    logits = model(pixel_values=imgs.to(device)).logits
                    logits = F.interpolate(logits, size=masks.shape[-2:], mode='bilinear', align_corners=False)
                    probs = torch.sigmoid(logits[:,1] / max(T,1e-6)).cpu().numpy()
                    for p,g,stem in zip(probs, masks.numpy(), batch_stems):
                        gt = (g>0).astype(np.uint8)*255
                        d = utils.compute_dice_per_image(p, gt, th)
                        dice_scores.append(d); per_image.append({'filename': stem, 'dice': d, 'wavelength': config.parse_wavelength(stem)})
    except Exception as e:
        log.exception('Evaluation failed for %s: %s', key, e)
        return {}
    mean_dice = utils.compute_average_dice(dice_scores)
    row = {'task_key': key, 'task': task, 'wavelength': wavelength, 'labeler': labeler,
           'model': model_name, 'full': full, 'n_test': len(dice_scores), 'threshold': th,
           'temperature': T, 'mean_dice': mean_dice}
    append_csv(row, output_csv)
    import pandas as pd
    per_dir = config.RESULTS_DIR/'per_image'
    per_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_image).to_csv(per_dir/f'{key}.csv', index=False)
    log.info('Mean Dice %s = %.4f', key, mean_dice)
    return row

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--wavelength', required=True)
    ap.add_argument('--labeler', required=True, choices=config.LABELERS)
    ap.add_argument('--model', required=True, choices=config.ALL_MODELS)
    ap.add_argument('--output_csv', required=True)
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()
    run(args.task, args.wavelength, args.labeler, args.model, args.output_csv, args.full)
