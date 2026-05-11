#!/usr/bin/env python3
import argparse, sys, logging, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

config.make_dirs()
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    handlers=[logging.FileHandler(config.HEALTH_LOG), logging.StreamHandler(sys.stdout)])
log = logging.getLogger('train_segformer')


# This function loads the train, validation, and test split for SegFormer training.
def get_split(wavelength, labeler, full):
    split_dir = (config.U_SPLITS_FULL/labeler) if full else config.U_SPLITS_INTERSECTION
    split = {k: utils.read_split(split_dir/f'{k}.txt') for k in ['train','val','test']}
    if wavelength != 'all':
        split = {k: utils.filter_stems_by_wavelength(v, wavelength) for k,v in split.items()}
    return split


# This function trains one SegFormer segmentation model and saves the best checkpoint.
def train(task, wavelength, labeler, full=False):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import SegformerForSemanticSegmentation
    import pandas as pd
    utils.set_seed(config.SEED)
    model_name = 'segformer'
    key = config.experiment_key(task, wavelength, labeler, model_name, full)
    status = utils.load_json(config.STATUS_FILE, {})
    if status.get(key) == 'DONE':
        log.info('Already done: %s', key); return True
    if not config.SEGFORMER_DIR.exists():
        log.error('Missing SegFormer dir: %s', config.SEGFORMER_DIR); utils.update_status(key, 'FAILED_MISSING_WEIGHTS'); return False
    split = get_split(wavelength, labeler, full)
    if not split['train'] or not split['val']:
        log.error('No train/val data for %s', key); utils.update_status(key, 'FAILED_NO_DATA'); return False
    out_dir = config.trained_model_dir(task, wavelength, labeler, model_name, full)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ds = utils.BruiseDataset(split['train'], config.U_IMAGES_ALL, config.U_MASKS[labeler], utils.get_train_transforms())
    val_ds = utils.BruiseDataset(split['val'], config.U_IMAGES_ALL, config.U_MASKS[labeler], utils.get_val_transforms())
    train_loader = DataLoader(train_ds, batch_size=config.SEGFORMER_BATCH, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config.SEGFORMER_BATCH, shuffle=False, num_workers=2, pin_memory=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SegformerForSemanticSegmentation.from_pretrained(str(config.SEGFORMER_DIR), num_labels=2,
                                                             ignore_mismatched_sizes=True,
                                                             local_files_only=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.SEGFORMER_LR, weight_decay=1e-4)
    criterion = utils.FocalTverskyLoss()
    best_dice, bad_epochs = -1, 0
    rows = []
    for epoch in range(1, config.SEGFORMER_EPOCHS+1):
        model.train(); losses=[]
        for imgs, masks, _ in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            opt.zero_grad()
            logits = model(pixel_values=imgs).logits
            logits = F.interpolate(logits, size=masks.shape[-2:], mode='bilinear', align_corners=False)
            loss = criterion(logits, masks)
            loss.backward(); opt.step()
            losses.append(float(loss.item()))
        model.eval(); dice_scores=[]
        with torch.no_grad():
            for imgs, masks, _ in val_loader:
                imgs = imgs.to(device)
                logits = model(pixel_values=imgs).logits
                logits = F.interpolate(logits, size=masks.shape[-2:], mode='bilinear', align_corners=False)
                probs = torch.sigmoid(logits[:,1]).cpu().numpy()
                gts = masks.numpy()
                for p,g in zip(probs,gts):
                    dice_scores.append(utils.compute_dice_per_image(p,g,0.5))
        val_dice = utils.compute_average_dice(dice_scores)
        train_loss = sum(losses)/max(1,len(losses))
        log.info('%s epoch=%d loss=%.4f val_dice=%.4f', key, epoch, train_loss, val_dice)
        rows.append({'epoch': epoch, 'train_loss': train_loss, 'val_dice': val_dice})
        pd.DataFrame(rows).to_csv(out_dir/'training_log.csv', index=False)
        if val_dice > best_dice:
            best_dice = val_dice; bad_epochs = 0
            model.save_pretrained(out_dir/'best_model')
        else:
            bad_epochs += 1
            if bad_epochs >= config.SEGFORMER_PATIENCE:
                log.info('Early stopping at epoch %d', epoch)
                break
    best_path = out_dir/'best_model'
    if not best_path.exists():
        utils.update_status(key, 'FAILED_NO_BEST'); return False
    utils.update_status(key, 'DONE')
    utils.update_status(f'{key}_model_path', str(best_path))
    return True

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True)
    ap.add_argument('--wavelength', required=True)
    ap.add_argument('--labeler', required=True, choices=config.LABELERS)
    ap.add_argument('--full', action='store_true')
    args = ap.parse_args()
    ok = train(args.task, args.wavelength, args.labeler, args.full)
    sys.exit(0 if ok else 1)
