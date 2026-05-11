#!/usr/bin/env python3
import argparse, sys, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

config.make_dirs()
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    handlers=[logging.FileHandler(config.HEALTH_LOG), logging.StreamHandler(sys.stdout)])
log = logging.getLogger('threshold')


# This function loads validation filenames and filters them by wavelength when needed.
def split_stems(wavelength, labeler, full):
    split_dir = (config.U_SPLITS_FULL/labeler) if full else config.U_SPLITS_INTERSECTION
    stems = utils.read_split(split_dir/'val.txt')
    return utils.filter_stems_by_wavelength(stems, wavelength) if wavelength != 'all' else stems

# This function finds a file by checking each allowed extension in a folder.
def find_file(root, stem, exts):
    for e in exts:
        p = Path(root)/f'{stem}{e}'
        if p.exists(): return p
    return None


# This function searches validation predictions to choose the best Dice threshold.
def run(task, wavelength, labeler, model_name, full=False):
    import cv2, numpy as np, torch
    from tqdm import tqdm
    from torch.utils.data import DataLoader
    import torch.nn.functional as F
    status = utils.load_json(config.STATUS_FILE, {})
    key = config.experiment_key(task, wavelength, labeler, model_name, full)
    thresholds_path = config.RESULTS_DIR/'thresholds.json'
    thresholds = utils.load_json(thresholds_path, {})
    if key in thresholds:
        log.info('Threshold exists for %s: %.2f', key, thresholds[key]); return True
    if status.get(key) != 'DONE':
        thresholds[key] = 0.5; utils.save_json(thresholds_path, thresholds); return True
    model_path = status.get(f'{key}_model_path')
    stems = split_stems(wavelength, labeler, full)
    temps = utils.load_json(config.RESULTS_DIR/'temperatures.json', {})
    T = float(temps.get(key, 1.0))
    preds, gts = [], []
    log.info('Threshold search %s n=%d T=%.3f', key, len(stems), T)
    try:
        if model_name.startswith('yolo'):
            from ultralytics import YOLO
            model = YOLO(model_path)
            for stem in tqdm(stems, desc=f'Thresh {key}'):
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
                preds.append(utils.apply_temperature_probs(pred, T)); gts.append(gt)
        else:
            from transformers import SegformerForSemanticSegmentation
            ds = utils.BruiseDataset(stems, config.U_IMAGES_ALL, config.U_MASKS[labeler], utils.get_val_transforms())
            loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=2)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = SegformerForSemanticSegmentation.from_pretrained(model_path, local_files_only=True).to(device)
            model.eval()
            with torch.no_grad():
                for imgs, masks, _ in tqdm(loader, desc=f'Thresh {key}'):
                    logits = model(pixel_values=imgs.to(device)).logits
                    logits = F.interpolate(logits, size=masks.shape[-2:], mode='bilinear', align_corners=False)
                    probs = torch.sigmoid(logits[:,1] / max(T, 1e-6)).cpu().numpy()
                    for p,g in zip(probs, masks.numpy()):
                        preds.append(p); gts.append((g>0).astype(np.uint8)*255)
        best_t, best_d = 0.5, -1
        for t in config.THRESHOLDS:
            d = utils.compute_average_dice([utils.compute_dice_per_image(p,g,t) for p,g in zip(preds,gts)])
            if d > best_d:
                best_t, best_d = t, d
        thresholds[key] = float(best_t)
        utils.save_json(thresholds_path, thresholds)
        log.info('Best threshold %s = %.2f val_dice=%.4f', key, best_t, best_d)
    except Exception as e:
        log.exception('Threshold failed: %s', e)
        thresholds[key] = 0.5; utils.save_json(thresholds_path, thresholds)
    return True

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--wavelength', required=True)
    ap.add_argument('--labeler', required=True, choices=config.LABELERS)
    ap.add_argument('--model', required=True, choices=config.ALL_MODELS)
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()
    run(args.task, args.wavelength, args.labeler, args.model, args.full)
