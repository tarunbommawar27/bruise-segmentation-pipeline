from pathlib import Path
import os, json, random, shutil
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


# This function sets random seeds so training and splitting are more reproducible.
def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# This function loads a JSON file or returns a default value if it does not exist.
def load_json(path, default=None):
    path = Path(path)
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {} if default is None else default


# This function saves a Python object as a formatted JSON file.
def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


# This function updates one key in the pipeline status JSON file.
def update_status(key, value):
    s = load_json(config.STATUS_FILE, {})
    s[key] = value
    save_json(config.STATUS_FILE, s)


# This function reads a split text file and returns the saved filename stems.
def read_split(path):
    path = Path(path)
    if not path.exists():
        return []
    return [x.strip() for x in path.read_text().splitlines() if x.strip()]


# This function writes filename stems into a split text file.
def write_split(path, stems):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(sorted(stems)))


# This function finds files under a folder that match the allowed extensions.
def collect_files(root, exts):
    root = Path(root)
    if not root.exists():
        return []
    return [p for p in root.rglob('*') if p.is_file() and not p.name.startswith('.') and p.suffix.lower() in exts]


# This function builds a dictionary from filename stem to file path.
def stem_map(root, exts):
    out = {}
    for p in collect_files(root, exts):
        out[p.stem] = p
    return out


# This function creates a symlink when possible, otherwise copies the file.
def safe_link_or_copy(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.symlink(src, dst)
    except Exception:
        shutil.copy2(src, dst)


# This function converts a binary mask image into YOLO segmentation label format.
def mask_to_yolo_txt(mask_path, txt_path, class_id=0, min_area=10):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    txt_path = Path(txt_path)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    if mask is None:
        txt_path.write_text('')
        return False
    h, w = mask.shape[:2]
    binary = (mask > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        eps = max(1.0, 0.002 * cv2.arcLength(c, True))
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        coords = []
        for x, y in approx:
            coords.append(f"{max(0,min(1,x/w)):.6f}")
            coords.append(f"{max(0,min(1,y/h)):.6f}")
        lines.append(str(class_id) + ' ' + ' '.join(coords))
    txt_path.write_text('\n'.join(lines))
    return True


# This function calculates Dice score for one predicted mask and ground-truth mask.
def compute_dice_per_image(pred, gt, threshold=0.5):
    pred_b = (pred >= threshold).astype(np.uint8)
    gt_b = (gt > 127).astype(np.uint8)
    inter = np.logical_and(pred_b, gt_b).sum()
    denom = pred_b.sum() + gt_b.sum()
    return 1.0 if denom == 0 else float(2 * inter / denom)


# This function calculates the average Dice score across multiple images.
def compute_average_dice(scores):
    return float(np.mean(scores)) if scores else 0.0


# This function applies temperature scaling to probability values.
def apply_temperature_probs(p, T):
    p = np.clip(p.astype(np.float32), 1e-6, 1 - 1e-6)
    logits = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-(logits / max(float(T), 1e-6))))


# This function returns image and mask augmentations used during training.
def get_train_transforms(imgsz=config.SEGFORMER_IMGSZ):
    return A.Compose([
        A.Resize(imgsz, imgsz),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=45,
                           border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])


# This function returns image and mask preprocessing used during validation and testing.
def get_val_transforms(imgsz=config.SEGFORMER_IMGSZ):
    return A.Compose([
        A.Resize(imgsz, imgsz),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])


# This class defines the Focal Tversky loss used for segmentation training.
class FocalTverskyLoss(nn.Module):
    # This method stores the loss settings used by the Focal Tversky calculation.
    def __init__(self, alpha=config.FOCAL_TVERSKY_ALPHA, beta=config.FOCAL_TVERSKY_BETA,
                 gamma=config.FOCAL_TVERSKY_GAMMA, smooth=1e-6):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth
    # This method computes Focal Tversky loss from model logits and target masks.
    def forward(self, logits, targets):
        if logits.ndim == 4 and logits.shape[1] == 2:
            logits = logits[:, 1]
        preds = torch.sigmoid(logits).reshape(-1)
        targets = targets.reshape(-1).float()
        tp = (preds * targets).sum()
        fp = ((1 - targets) * preds).sum()
        fn = (targets * (1 - preds)).sum()
        ti = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return (1 - ti) ** self.gamma


# This class loads bruise images and masks for PyTorch training or evaluation.
class BruiseDataset(Dataset):
    # This method stores dataset file stems, folders, and optional transforms.
    def __init__(self, stems, image_dir, mask_dir, transform=None):
        self.stems = list(stems)
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform
    # This method returns how many samples are in the dataset.
    def __len__(self):
        return len(self.stems)
    # This method finds an image or mask file for a filename stem.
    def _find(self, root, stem, exts):
        for e in exts:
            p = Path(root) / f"{stem}{e}"
            if p.exists(): return p
        return None
    # This method loads one image-mask pair and returns tensors with its filename stem.
    def __getitem__(self, idx):
        stem = self.stems[idx]
        img_path = self._find(self.image_dir, stem, config.IMAGE_EXTS)
        mask_path = self._find(self.mask_dir, stem, config.MASK_EXTS)
        if img_path is None:
            raise ValueError(f'Missing image for {stem} in {self.image_dir}')
        if mask_path is None:
            raise ValueError(f'Missing mask for {stem} in {self.mask_dir}')
        img = cv2.imread(str(img_path))
        if img is None: raise ValueError(f'Cannot read image: {img_path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None: raise ValueError(f'Cannot read mask: {mask_path}')
        mask = (mask > 127).astype(np.uint8)
        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug['image'], aug['mask']
        return img, mask.long(), stem


# This function keeps only filenames that match the requested wavelength.
def filter_stems_by_wavelength(stems, wavelength):
    if wavelength == 'all':
        return list(stems)
    return [s for s in stems if config.parse_wavelength(s) == wavelength]


# This function creates the runtime YOLO dataset folders and dataset.yaml file.
def prepare_yolo_dataset(exp_name, stems, labeler):
    root = config.YOLO_RUNTIME / exp_name
    yaml_path = root / 'dataset.yaml'
    if yaml_path.exists():
        return root, yaml_path
    split_map = stems
    for split, split_stems in split_map.items():
        for stem in split_stems:

            img_src = None
            for e in config.IMAGE_EXTS:
                p = config.U_IMAGES_ALL / f'{stem}{e}'
                if p.exists(): img_src = p; break
            if img_src is None:
                continue
            safe_link_or_copy(img_src, root / 'images' / split / img_src.name)

            label_src = config.U_LABELS[labeler] / f'{stem}.txt'
            if not label_src.exists():

                mask_src = None
                for e in config.MASK_EXTS:
                    mp = config.U_MASKS[labeler] / f'{stem}{e}'
                    if mp.exists(): mask_src = mp; break
                if mask_src is not None:
                    mask_to_yolo_txt(mask_src, label_src)
            dst_label = root / 'labels' / split / f'{stem}.txt'
            if label_src.exists():
                safe_link_or_copy(label_src, dst_label)
            else:
                dst_label.parent.mkdir(parents=True, exist_ok=True)
                dst_label.write_text('')
    yaml_path.write_text(f"""path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: bruise\n""")
    return root, yaml_path
