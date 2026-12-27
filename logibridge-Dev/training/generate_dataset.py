import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PIPELINE = ROOT / 'data_pipeline'
SIMULATOR = DATA_PIPELINE / 'simulator.py'
PREPROCESSOR = DATA_PIPELINE / 'preprocessing.py'
DEFAULT_STATS = DATA_PIPELINE / 'training_stats.npy'

CLASS_CONFIG = [
    (0, 'Normal', 'none', 20),
    (1, 'Warning', 'temp_drift', 15),
    (2, 'Critical', 'combined', 15),
]


def load_export_csv(path):
    rows = []
    with open(path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description='Generate labeled dataset for LogiEdge')
    parser.add_argument('--truck-id', default='truck_01')
    parser.add_argument('--broker-host', default='localhost')
    parser.add_argument('--broker-port', type=int, default=1883)
    parser.add_argument('--stats-file', default=str(DEFAULT_STATS))
    parser.add_argument('--output-csv', default='training/logibridge_dataset.csv')
    parser.add_argument('--temp-dir', default='training/tmp_exports')
    parser.add_argument('--skip-run', action='store_true')
    args = parser.parse_args()

    output_csv = ROOT / args.output_csv
    temp_dir = ROOT / args.temp_dir
    temp_dir.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if not args.skip_run:
        for class_id, class_name, mode, runtime_min in CLASS_CONFIG:
            print(f'===========================================================================================================')
            print(f'Generating data for class_id={class_id}, class_name={class_name}, mode={mode}, runtime_min={runtime_min}')
            export_file = temp_dir / f'{mode}_{runtime_min}min.csv'
            env = os.environ.copy()
            env['LOGIBRIDGE_EXPORT_FILE'] = str(export_file)

            sim_cmd = [
                sys.executable, str(SIMULATOR),
                '--anomaly', mode,
                '--runtime', str(runtime_min),
                '--truck-id', args.truck_id,
                '--broker-host', args.broker_host,
                '--broker-port', str(args.broker_port)
            ]

            pre_cmd = [
                sys.executable, str(PREPROCESSOR),
                '--truck-id', args.truck_id,
                '--broker-host', args.broker_host,
                '--broker-port', str(args.broker_port),
                '--stats-file', args.stats_file,
                '--mode', 'export_dataset',
                '--output-label', class_name,
                '--output-runtime-min', str(runtime_min)
            ]

            sim_proc = subprocess.Popen(sim_cmd)
            time.sleep(2)
            pre_proc = subprocess.Popen(pre_cmd, env=env)

            sim_proc.wait()
            pre_proc.wait(timeout=max(runtime_min * 90, 300))

            if sim_proc.returncode != 0 or pre_proc.returncode != 0:
                raise RuntimeError(f'Failed for mode={mode}')
            
            print(f'Completed data generation for class_id={class_id}, class_name={class_name}, mode={mode}, runtime_min={runtime_min}')
            print(f'===========================================================================================================')

    print(f'Merging exported CSV files into {output_csv}')
    merged_rows = []
    for class_id, class_name, mode, runtime_min in CLASS_CONFIG:
        export_file = temp_dir / f'{mode}_{runtime_min}min.csv'
        if not export_file.exists():
            raise FileNotFoundError(f'Missing export file: {export_file}')
        rows = load_export_csv(export_file)
        for row in rows:
            row['label_id'] = class_id
            row['label_name'] = class_name
            merged_rows.append(row)

    fieldnames = [
        'timestamp', 'temp_mean', 'temp_std', 'temp_roc_per_min',
        'vib_rms', 'vib_peak', 'vib_kurtosis', 'label_id', 'label_name'
    ]
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in merged_rows:
            writer.writerow({k: row.get(k, '') for k in fieldnames})

    print(f'Saved dataset to {output_csv}')
    print(f'Total windows: {len(merged_rows)}')


if __name__ == '__main__':
    main()