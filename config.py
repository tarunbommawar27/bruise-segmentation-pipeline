from pathlib import Path
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass



# This helper reads a path from an environment variable or falls back to a default path.
def _path_from_env(name: str, default: Path | str) -> Path:
    value = os.getenv(name)
    return Path(value).expanduser() if value else Path(default).expanduser()


REPO_ROOT = Path(__file__).resolve().parent

PIPELINE_ROOT = _path_from_env('PIPELINE_ROOT', REPO_ROOT)
UNIVERSAL_ROOT = _path_from_env('UNIVERSAL_ROOT', PIPELINE_ROOT / 'data' / 'bruise_universal_dataset')

SOURCE_IMAGE_DIR = _path_from_env('SOURCE_IMAGE_DIR', PIPELINE_ROOT / 'data' / 'source' / 'images')
SOURCE_MASK_ROOT = _path_from_env('SOURCE_MASK_ROOT', PIPELINE_ROOT / 'data' / 'source' / 'masks')
SOURCE_MASK_DIRS = {
    'paul': SOURCE_MASK_ROOT / 'paul',
    'sarah': SOURCE_MASK_ROOT / 'sarah',
    'gbarimah': SOURCE_MASK_ROOT / 'gbarimah',
}

EXISTING_YOLO_ROOT = _path_from_env('EXISTING_YOLO_ROOT', PIPELINE_ROOT / 'data' / 'source' / 'yolo_datasets')
EXISTING_YOLO = {
    'paul': EXISTING_YOLO_ROOT / 'paul',
    'sarah': EXISTING_YOLO_ROOT / 'sarah',
    'gbarimah': EXISTING_YOLO_ROOT / 'gbarimah',
    'majority': EXISTING_YOLO_ROOT / 'majority',
}

U_IMAGES_ALL = UNIVERSAL_ROOT / 'images' / 'all_images'
U_MASKS = {
    'paul': UNIVERSAL_ROOT / 'masks' / 'paul',
    'sarah': UNIVERSAL_ROOT / 'masks' / 'sarah',
    'gbarimah': UNIVERSAL_ROOT / 'masks' / 'gbarimah',
    'majority': UNIVERSAL_ROOT / 'masks' / 'majority',
}
U_LABELS = {
    'paul': UNIVERSAL_ROOT / 'yolo_labels' / 'paul',
    'sarah': UNIVERSAL_ROOT / 'yolo_labels' / 'sarah',
    'gbarimah': UNIVERSAL_ROOT / 'yolo_labels' / 'gbarimah',
    'majority': UNIVERSAL_ROOT / 'yolo_labels' / 'majority',
}
U_INTERSECTION = UNIVERSAL_ROOT / 'three_way_intersection'
U_INTERSECTION_IMAGES = U_INTERSECTION / 'images'
U_INTERSECTION_MASKS = {
    'paul': U_INTERSECTION / 'masks_paul',
    'sarah': U_INTERSECTION / 'masks_sarah',
    'gbarimah': U_INTERSECTION / 'masks_gbarimah',
    'majority': U_INTERSECTION / 'masks_majority',
}
U_INTERSECTION_LABELS = {
    'paul': U_INTERSECTION / 'labels_paul',
    'sarah': U_INTERSECTION / 'labels_sarah',
    'gbarimah': U_INTERSECTION / 'labels_gbarimah',
    'majority': U_INTERSECTION / 'labels_majority',
}
U_SPLITS = UNIVERSAL_ROOT / 'splits'
U_SPLITS_INTERSECTION = U_SPLITS / 'intersection'
U_SPLITS_FULL = U_SPLITS / 'full'
U_METADATA = UNIVERSAL_ROOT / 'metadata'

PRETRAINED_DIR = _path_from_env('PRETRAINED_DIR', PIPELINE_ROOT / 'pretrained_weights')
YOLO_WEIGHTS = {
    'yolo26n': _path_from_env('YOLO26N_WEIGHTS', PRETRAINED_DIR / 'yolo26n-seg.pt'),
    'yolo26s': _path_from_env('YOLO26S_WEIGHTS', PRETRAINED_DIR / 'yolo26s-seg.pt'),
    'yolo26l': _path_from_env('YOLO26L_WEIGHTS', PRETRAINED_DIR / 'yolo26l-seg.pt'),
}
SEGFORMER_DIR = _path_from_env('SEGFORMER_DIR', PRETRAINED_DIR / 'segformer_mit_b2')

DATA_RUNTIME = PIPELINE_ROOT / 'data_runtime'
YOLO_RUNTIME = DATA_RUNTIME / 'yolo_datasets'
LOGS_DIR = PIPELINE_ROOT / 'logs'
RESULTS_DIR = LOGS_DIR / 'results'
TRAINED_DIR = PIPELINE_ROOT / 'trained_weights'
HEALTH_LOG = LOGS_DIR / 'health_checks.log'
STATUS_FILE = RESULTS_DIR / 'status.json'
BEST_LABELER_FILE = RESULTS_DIR / 'best_labeler.txt'
BEST_MODEL_FILE = RESULTS_DIR / 'best_model.txt'
BEST_PER_WL_FILE = RESULTS_DIR / 'best_labeler_per_wavelength.json'

LABELERS = ['paul', 'sarah', 'gbarimah', 'majority']
INDIVIDUAL_LABELERS = ['paul', 'sarah', 'gbarimah']
YOLO_MODELS = ['yolo26n', 'yolo26s', 'yolo26l']
ALL_MODELS = ['yolo26n', 'yolo26s', 'yolo26l', 'segformer']

VALID_WAVELENGTHS = ['N', 'UV', '415', '450', '475', '495', '515', '535']
TASK_B_WAVELENGTHS = ['UV', '415', '450', '475', '495', '515', '535']
WHITELIGHT = 'N'

SEED = int(os.getenv('SEED', '42'))
TRAIN_RATIO = float(os.getenv('TRAIN_RATIO', '0.70'))
VAL_RATIO = float(os.getenv('VAL_RATIO', '0.20'))
TEST_RATIO = float(os.getenv('TEST_RATIO', '0.10'))
SPLIT_MODE = 'patient_stratified'

YOLO_IMGSZ = int(os.getenv('YOLO_IMGSZ', '640'))
YOLO_EPOCHS = int(os.getenv('YOLO_EPOCHS', '100'))
YOLO_PATIENCE = int(os.getenv('YOLO_PATIENCE', '20'))
YOLO_BATCH = int(os.getenv('YOLO_BATCH', '8'))
YOLO_LR_DEFAULT = float(os.getenv('YOLO_LR_DEFAULT', '0.01'))
YOLO_LR_SPECIAL = float(os.getenv('YOLO_LR_SPECIAL', '0.005'))

SEGFORMER_IMGSZ = int(os.getenv('SEGFORMER_IMGSZ', '512'))
SEGFORMER_EPOCHS = int(os.getenv('SEGFORMER_EPOCHS', '100'))
SEGFORMER_PATIENCE = int(os.getenv('SEGFORMER_PATIENCE', '15'))
SEGFORMER_BATCH = int(os.getenv('SEGFORMER_BATCH', '4'))
SEGFORMER_LR = float(os.getenv('SEGFORMER_LR', '6e-5'))

FOCAL_TVERSKY_ALPHA = float(os.getenv('FOCAL_TVERSKY_ALPHA', '0.3'))
FOCAL_TVERSKY_BETA = float(os.getenv('FOCAL_TVERSKY_BETA', '0.7'))
FOCAL_TVERSKY_GAMMA = float(os.getenv('FOCAL_TVERSKY_GAMMA', '1.33'))

THRESHOLDS = [round(x, 2) for x in [0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90]]
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
MASK_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


# This function creates all main folders needed by the dataset, logs, runtime files, and trained models.
def make_dirs():
    for p in [UNIVERSAL_ROOT, U_IMAGES_ALL, U_INTERSECTION, U_SPLITS_INTERSECTION,
              U_SPLITS_FULL, U_METADATA, DATA_RUNTIME, YOLO_RUNTIME, LOGS_DIR,
              RESULTS_DIR, TRAINED_DIR, PRETRAINED_DIR]:
        p.mkdir(parents=True, exist_ok=True)
    for d in list(U_MASKS.values()) + list(U_LABELS.values()) + list(U_INTERSECTION_MASKS.values()) + list(U_INTERSECTION_LABELS.values()):
        d.mkdir(parents=True, exist_ok=True)


# This function reads the filename and returns the wavelength code used for that image.
def parse_wavelength(filename: str) -> str:
    stem = Path(filename).stem.upper().strip()
    parts = stem.split('_')
    valid = set(VALID_WAVELENGTHS)
    aliases = {'4I5': '415', '414': '415'}
    for part in parts:
        token = part.strip().replace('.', '')
        token = aliases.get(token, token)
        if token in valid:
            return token
        if '-' in token:
            head = token.split('-')[0]
            head = aliases.get(head, head)
            if head in valid:
                return head
    return 'UNKNOWN'


# This function gets the subject or patient ID from the first part of the filename.
def parse_subject_id(filename: str) -> str:
    return Path(filename).stem.split('_')[0]


# This function returns the learning rate to use for a YOLO model and labeler combination.
def get_yolo_lr(labeler: str, model: str) -> float:
    if model == 'yolo26l' and labeler in {'majority', 'gbarimah'}:
        return YOLO_LR_SPECIAL
    return YOLO_LR_DEFAULT


# This function builds a unique name for one training or evaluation experiment.
def experiment_key(task: str, wavelength: str, labeler: str, model: str, full: bool=False) -> str:
    return f"{model}_{task}_{wavelength}_{labeler}{'_full' if full else ''}"


# This function returns the folder path where the trained model for an experiment is stored.
def trained_model_dir(task: str, wavelength: str, labeler: str, model: str, full: bool=False) -> Path:
    return TRAINED_DIR / experiment_key(task, wavelength, labeler, model, full)
