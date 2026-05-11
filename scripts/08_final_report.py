#!/usr/bin/env python3
from pathlib import Path
import sys, json
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from scripts import utils

config.make_dirs()

# This function combines result CSV files and writes the final report JSON.
def main():
    rows = []
    for csv in config.RESULTS_DIR.glob('dice_scores_*.csv'):
        try:
            df = pd.read_csv(csv)
            df['source_csv'] = csv.name
            rows.append(df)
        except Exception:
            pass
    if rows:
        all_df = pd.concat(rows, ignore_index=True)
        all_df.to_csv(config.RESULTS_DIR/'final_summary.csv', index=False)
    report = {
        'best_labeler': config.BEST_LABELER_FILE.read_text().strip() if config.BEST_LABELER_FILE.exists() else None,
        'best_model': config.BEST_MODEL_FILE.read_text().strip() if config.BEST_MODEL_FILE.exists() else None,
        'status': utils.load_json(config.STATUS_FILE, {}),
    }
    utils.save_json(config.RESULTS_DIR/'final_report.json', report)
    print('Final report written:', config.RESULTS_DIR/'final_report.json')

if __name__ == '__main__':
    main()
