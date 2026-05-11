#!/usr/bin/env python3
import argparse, sys, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

config.make_dirs()
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    handlers=[logging.FileHandler(config.HEALTH_LOG), logging.StreamHandler(sys.stdout)])
log = logging.getLogger('temperature')


# This function loads validation filenames for the selected labeler and wavelength.
def get_val_stems(wavelength, labeler, full):
    split_dir = (config.U_SPLITS_FULL/labeler) if full else config.U_SPLITS_INTERSECTION
    stems = utils.read_split(split_dir/'val.txt')
    return utils.filter_stems_by_wavelength(stems, wavelength) if wavelength != 'all' else stems


# This function finds the image file for a filename stem across allowed image extensions.
def find_image(stem):
    for e in config.IMAGE_EXTS:
        p = config.U_IMAGES_ALL / f'{stem}{e}'
        if p.exists(): return p
    return None


# This function finds the mask file for a labeler and filename stem.
def find_mask(labeler, stem):
    for e in config.MASK_EXTS:
        p = config.U_MASKS[labeler] / f'{stem}{e}'
        if p.exists(): return p
    return None


# This function learns one temperature value to calibrate model confidence scores.
def fit_temperature_from_logits(logits, labels):
    import torch
    import torch.nn as nn
    logits = torch.tensor(logits, dtype=torch.float32).view(-1)
    labels = torch.tensor(labels, dtype=torch.float32).view(-1)
    T = torch.nn.Parameter(torch.ones(1) * 1.5)
    opt = torch.optim.LBFGS([T], lr=0.01, max_iter=50)
    criterion = nn.BCEWithLogitsLoss()
    # This method calculates calibration loss during LBFGS optimization.
    # This helper calculates the calibration loss during temperature fitting.
    def closure():
        opt.zero_grad()
        loss = criterion(logits / torch.clamp(T, 0.1, 10.0), labels)
        loss.backward()
        return loss
    try:
        opt.step(closure)
        val = float(torch.clamp(T, 0.1, 10.0).item())
    except Exception:
        val = 1.0
    return val


# This function fits or records the temperature value for one trained model.
def run(task, wavelength, labeler, model_name, full=False):
    import cv2, numpy as np, torch
    from tqdm import tqdm
    status = utils.load_json(config.STATUS_FILE, {})
    key = config.experiment_key(task, wavelength, labeler, model_name, full)
    train_status = status.get(key)
    temps_path = config.RESULTS_DIR/'temperatures.json'
    temps = utils.load_json(temps_path, {})
    if key in temps:
        log.info('Temperature exists for %s: %s', key, temps[key]); return True
    if train_status != 'DONE':
        log.warning('Training not done for %s. Using T=1.0', key)
        temps[key] = 1.0; utils.save_json(temps_path, temps); return True
    model_path = status.get(f'{key}_model_path')
    stems = get_val_stems(wavelength, labeler, full)
    if not stems or not model_path:
        temps[key] = 1.0; utils.save_json(temps_path, temps); return True
    log.info('Fitting temperature for %s on %d val images', key, len(stems))
    logits_list, labels_list = [], []
    try:
        if model_name.startswith('yolo'):
            from ultralytics import YOLO
            model = YOLO(model_path)
            for stem in tqdm(stems[:200], desc=f'Temp {key}'):
                img_p = find_image(stem); mask_p = find_mask(labeler, stem)
                if img_p is None or mask_p is None: continue
                gt = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                if gt is None: continue
                res = model.predict(str(img_p), device=0, verbose=False)[0]
                pred = np.zeros(gt.shape, dtype=np.float32)
                if res.masks is not None:
                    for m in res.masks.data:
                        mr = cv2.resize(m.cpu().numpy(), (gt.shape[1], gt.shape[0]))
                        pred = np.maximum(pred, mr)

                idx = np.random.default_rng(config.SEED).choice(pred.size, size=min(20000, pred.size), replace=False)
                p = np.clip(pred.reshape(-1)[idx], 1e-6, 1-1e-6)
                logits_list.append(np.log(p/(1-p)))
                labels_list.append((gt.reshape(-1)[idx] > 127).astype(np.float32))
        else:
            import torch.nn.functional as F
            from torch.utils.data import DataLoader
            from transformers import SegformerForSemanticSegmentation
            ds = utils.BruiseDataset(stems[:300], config.U_IMAGES_ALL, config.U_MASKS[labeler], utils.get_val_transforms())
            loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=2)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = SegformerForSemanticSegmentation.from_pretrained(model_path, local_files_only=True).to(device)
            model.eval()
            with torch.no_grad():
                for imgs, masks, _ in tqdm(loader, desc=f'Temp {key}'):
                    logits = model(pixel_values=imgs.to(device)).logits
                    logits = F.interpolate(logits, size=masks.shape[-2:], mode='bilinear', align_corners=False)
                    logit = logits[:,1].cpu().numpy()
                    lab = masks.numpy().astype(np.float32)
                    logits_list.append(logit.reshape(-1))
                    labels_list.append(lab.reshape(-1))
        if logits_list:
            logits = np.concatenate(logits_list)
            labels = np.concatenate(labels_list)

            if logits.size > 1000000:
                idx = np.random.default_rng(config.SEED).choice(logits.size, size=1000000, replace=False)
                logits, labels = logits[idx], labels[idx]
            T = fit_temperature_from_logits(logits, labels)
        else:
            T = 1.0
    except Exception as e:
        log.exception('Temperature fit failed for %s: %s', key, e)
        T = 1.0
    temps[key] = float(T)
    utils.save_json(temps_path, temps)
    log.info('Temperature %s = %.4f', key, T)
    return True

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--wavelength', required=True)
    ap.add_argument('--labeler', required=True, choices=config.LABELERS)
    ap.add_argument('--model', required=True, choices=config.ALL_MODELS)
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()
    run(args.task, args.wavelength, args.labeler, args.model, args.full)
