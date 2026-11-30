"""Export 018a/b validation histories and current pairwise differences."""
import csv
import json
from pathlib import Path

from monitor_gamma import latest_metrics

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS = {
    '018a': REPO_ROOT / 'research/018_photometric_pt/run_018a_control/console.log',
    '018b': REPO_ROOT / 'research/018_photometric_pt/run_018b_gamma/console.log',
}
OUTPUT_CSV = REPO_ROOT / 'research/018_photometric_pt/validation_history.csv'
OUTPUT_JSON = REPO_ROOT / 'research/018_photometric_pt/validation_latest.json'


def main():
    histories = {name: latest_metrics(path) for name, path in RUNS.items()}
    iterations = sorted(set().union(*(set(history) for history in histories.values())))
    fields = ['iteration', 'dense_psnr', 'dense_ssim', 'mist_psnr', 'mist_ssim',
              'moderate_psnr', 'moderate_ssim', 'real_fade', 'real_niqe', 'real_brisque']
    with OUTPUT_CSV.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['model', *fields], lineterminator='\n')
        writer.writeheader()
        for model, history in histories.items():
            for iteration in iterations:
                record = history.get(iteration, {})
                if not record:
                    continue
                writer.writerow({'model': model, 'iteration': iteration,
                                 **{key: record.get(key, '') for key in fields[1:]}})
    common = sorted(
        iteration for iteration in set(histories['018a']) & set(histories['018b'])
        if 'real_fade' in histories['018a'][iteration] and 'real_fade' in histories['018b'][iteration]
        and 'dense_psnr' in histories['018a'][iteration] and 'dense_psnr' in histories['018b'][iteration])
    latest = {}
    if common:
        iteration = common[-1]
        a, b = histories['018a'][iteration], histories['018b'][iteration]
        latest = {
            'iteration': iteration,
            'gamma_minus_control': {key: b[key] - a[key] for key in fields[1:] if key in a and key in b},
            'gamma_fade_ratio_vs_control': b['real_fade'] / a['real_fade'] if 'real_fade' in a and 'real_fade' in b else None,
        }
    OUTPUT_JSON.write_text(json.dumps(latest, indent=2) + '\n')
    print(f'Wrote {OUTPUT_CSV} and {OUTPUT_JSON}')


if __name__ == '__main__':
    main()
