#!/usr/bin/env python3
from pathlib import Path
from collections import Counter, defaultdict
import sys, os, json, shutil, logging
import cv2
import numpy as np
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

config.make_dirs()
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    handlers=[logging.FileHandler(config.HEALTH_LOG), logging.StreamHandler(sys.stdout)])
log = logging.getLogger('build_universal')


# This function collects all source images and maps each filename stem to its image path.
def find_image_map():
    return utils.stem_map(config.SOURCE_IMAGE_DIR, config.IMAGE_EXTS)


# This function collects masks for each labeler and maps filename stems to mask paths.
def find_mask_maps():
    return {l: utils.stem_map(p, config.MASK_EXTS) for l, p in config.SOURCE_MASK_DIRS.items()}


# This function finds already-created YOLO label files for one labeler.
def existing_label_map(labeler):
    out = {}
    root = config.EXISTING_YOLO.get(labeler)
    if not root or not root.exists():
        return out
    for split in ['train','val','test']:
        lbl_dir = root / 'labels' / split
        if lbl_dir.exists():
            for p in lbl_dir.glob('*.txt'):
                out[p.stem] = p
    return out


# This function links or copies all images into the universal image folder.
def link_images(image_map):
    log.info('Linking all images into universal image bank...')
    for stem, src in tqdm(image_map.items(), desc='Images'):
        utils.safe_link_or_copy(src, config.U_IMAGES_ALL / src.name)


# This function links or copies each labeler's masks into the universal mask folders.
def link_masks(mask_maps):
    log.info('Linking labeler masks into universal mask banks...')
    for labeler, smap in mask_maps.items():
        for stem, src in tqdm(smap.items(), desc=f'Masks {labeler}'):
            utils.safe_link_or_copy(src, config.U_MASKS[labeler] / src.name)


# This function creates majority-vote masks using the three individual labeler masks.
def create_majority_masks(intersection, mask_maps):
    log.info('Creating majority masks for 3-way intersection...')
    made = skipped = errors = empty = 0
    for stem in tqdm(sorted(intersection), desc='Majority'):
        out = config.U_MASKS['majority'] / f'{stem}.png'
        if out.exists():
            skipped += 1
            continue
        masks = []
        shape = None
        ok = True
        for l in config.INDIVIDUAL_LABELERS:
            p = mask_maps[l][stem]
            m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if m is None:
                ok = False; break
            if shape is None:
                shape = m.shape
            elif m.shape != shape:
                m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            masks.append((m > 127).astype(np.uint8))
        if not ok or len(masks) != 3:
            errors += 1
            continue
        mv = ((masks[0] + masks[1] + masks[2]) >= 2).astype(np.uint8) * 255
        if mv.sum() == 0:
            empty += 1
        cv2.imwrite(str(out), mv)
        made += 1
    log.info(f'Majority made={made} skipped={skipped} errors={errors} empty={empty}')
    return {'made': made, 'skipped': skipped, 'errors': errors, 'empty': empty}


# This function creates YOLO label text files by reusing existing labels or generating them from masks.
def build_labels(mask_maps, intersection):
    log.info('Preparing YOLO labels. Existing labels are linked first; missing labels are generated from masks.')
    summaries = {}
    for labeler in config.LABELERS:
        existing = existing_label_map(labeler)
        stems = set(mask_maps[labeler].keys()) if labeler != 'majority' else set(intersection)
        linked = generated = empty = 0
        for stem in tqdm(sorted(stems), desc=f'Labels {labeler}'):
            out = config.U_LABELS[labeler] / f'{stem}.txt'
            if out.exists():
                continue
            if stem in existing and existing[stem].exists():
                utils.safe_link_or_copy(existing[stem], out)
                linked += 1
                continue

            mask_path = None
            if labeler == 'majority':
                mp = config.U_MASKS['majority'] / f'{stem}.png'
                if mp.exists(): mask_path = mp
            else:
                mask_path = mask_maps[labeler].get(stem)
            if mask_path is None:
                out.write_text('')
                empty += 1
            else:
                utils.mask_to_yolo_txt(mask_path, out)
                generated += 1
        summaries[labeler] = {'linked_existing': linked, 'generated': generated, 'target_stems': len(stems)}
    return summaries


# This function links images, masks, and labels for files shared by all three labelers.
def link_intersection(intersection, image_map, mask_maps):
    log.info('Linking 3-way intersection folders...')
    for stem in tqdm(sorted(intersection), desc='Intersection'):
        img = image_map[stem]
        utils.safe_link_or_copy(img, config.U_INTERSECTION_IMAGES / img.name)
        for labeler in config.LABELERS:
            if labeler == 'majority':
                mp = config.U_MASKS['majority'] / f'{stem}.png'
            else:
                mp = mask_maps[labeler][stem]
            if mp.exists():
                utils.safe_link_or_copy(mp, config.U_INTERSECTION_MASKS[labeler] / mp.name)
            lp = config.U_LABELS[labeler] / f'{stem}.txt'
            if lp.exists():
                utils.safe_link_or_copy(lp, config.U_INTERSECTION_LABELS[labeler] / f'{stem}.txt')


# This function creates metadata summaries about image counts, mask counts, and wavelength counts.
def health_report(image_map, mask_maps, intersection):
    wl_counts_all = Counter(config.parse_wavelength(s) for s in image_map)
    wl_counts_inter = Counter(config.parse_wavelength(s) for s in intersection)
    report = {
        'source_image_count': len(image_map),
        'mask_counts': {l: len(m) for l, m in mask_maps.items()},
        'intersection_count': len(intersection),
        'wavelength_counts_all_images': dict(sorted(wl_counts_all.items())),
        'wavelength_counts_intersection': dict(sorted(wl_counts_inter.items())),
        'valid_wavelengths': config.VALID_WAVELENGTHS,
        'unknown_images': [s for s in image_map if config.parse_wavelength(s) == 'UNKNOWN'][:200],
    }
    utils.save_json(config.U_METADATA / 'health_report.json', report)
    utils.save_json(config.U_METADATA / 'intersection_files.json', sorted(intersection))
    utils.save_json(config.U_METADATA / 'wavelength_counts.json', {
        'all': report['wavelength_counts_all_images'],
        'intersection': report['wavelength_counts_intersection'],
    })
    return report


# This function runs the full universal dataset build process from images and masks to metadata.
def main():
    log.info('='*80)
    log.info('00_build_universal_dataset.py')
    log.info('='*80)
    image_map = find_image_map()
    mask_maps = find_mask_maps()
    intersection = set(image_map) & set(mask_maps['paul']) & set(mask_maps['sarah']) & set(mask_maps['gbarimah'])
    log.info(f'Images: {len(image_map)}')
    for l in config.INDIVIDUAL_LABELERS:
        log.info(f'{l} masks: {len(mask_maps[l])}')
    log.info(f'3-way intersection: {len(intersection)}')
    if not image_map or not intersection:
        raise SystemExit('FATAL: images or 3-way intersection missing')
    link_images(image_map)
    link_masks(mask_maps)
    mv_summary = create_majority_masks(intersection, mask_maps)
    mask_maps['majority'] = {p.stem: p for p in config.U_MASKS['majority'].glob('*.png')}
    label_summary = build_labels(mask_maps, intersection)
    link_intersection(intersection, image_map, mask_maps)
    report = health_report(image_map, mask_maps, intersection)
    report['majority_summary'] = mv_summary
    report['label_summary'] = label_summary
    utils.save_json(config.U_METADATA / 'dataset_summary.json', report)
    utils.update_status('00_build_universal_dataset', 'DONE')
    utils.update_status('intersection_size', len(intersection))
    log.info('Universal dataset ready: %s', config.UNIVERSAL_ROOT)

if __name__ == '__main__':
    main()
