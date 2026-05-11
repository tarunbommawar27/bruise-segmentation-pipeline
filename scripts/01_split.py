#!/usr/bin/env python3
from pathlib import Path
from collections import defaultdict, Counter
import random, sys, logging
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

config.make_dirs()
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    handlers=[logging.FileHandler(config.HEALTH_LOG), logging.StreamHandler(sys.stdout)])
log = logging.getLogger('split')


# This function splits files into train, validation, and test groups by subject ID.
def split_groups(stems):
    groups = defaultdict(list)
    for s in stems:
        groups[config.parse_subject_id(s)].append(s)
    ids = list(groups.keys())
    random.Random(config.SEED).shuffle(ids)
    n = len(ids)
    n_test = max(1, int(n * config.TEST_RATIO)) if n >= 3 else 1
    n_val = max(1, int(n * config.VAL_RATIO)) if n >= 3 else 1
    test_ids = set(ids[:n_test])
    val_ids = set(ids[n_test:n_test+n_val])
    train_ids = set(ids[n_test+n_val:])
    out = {
        'train': [s for gid in train_ids for s in groups[gid]],
        'val': [s for gid in val_ids for s in groups[gid]],
        'test': [s for gid in test_ids for s in groups[gid]],
    }
    for k in out:
        random.Random(config.SEED).shuffle(out[k])
    return out


# This function writes split files once and reuses them later so the split stays fixed.
def write_locked_split(split_dir, stems, name):
    split_dir = Path(split_dir)
    files = [split_dir/'train.txt', split_dir/'val.txt', split_dir/'test.txt']
    if all(p.exists() for p in files):
        log.info('%s splits already exist and are locked: %s', name, split_dir)
        return {k: utils.read_split(split_dir/f'{k}.txt') for k in ['train','val','test']}
    split = split_groups(stems)
    for k, vals in split.items():
        utils.write_split(split_dir / f'{k}.txt', vals)
    meta = {k: {'n': len(v), 'wavelengths': dict(Counter(config.parse_wavelength(s) for s in v))} for k,v in split.items()}
    utils.save_json(split_dir/'split_summary.json', meta)
    log.info('%s splits written: %s', name, meta)
    return split


# This function creates locked splits for the intersection dataset and each full labeler dataset.
def main():
    log.info('='*80)
    log.info('01_split.py')
    log.info('='*80)
    inter = utils.load_json(config.U_METADATA/'intersection_files.json', [])
    if not inter:
        raise SystemExit('Run 00_build_universal_dataset.py first; intersection_files.json missing')
    write_locked_split(config.U_SPLITS_INTERSECTION, inter, 'intersection')
    for labeler in config.LABELERS:
        stems = [p.stem for p in config.U_MASKS[labeler].iterdir() if p.is_file()]
        if stems:
            write_locked_split(config.U_SPLITS_FULL/labeler, stems, f'full_{labeler}')
    utils.update_status('01_split', 'DONE')

if __name__ == '__main__':
    main()
