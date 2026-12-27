import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]


def representative_dataset_gen(X, num_samples=200):
    sample_count = min(num_samples, len(X))
    for i in range(sample_count):
        yield [X[i:i+1].astype(np.float32)]


def main():
    parser = argparse.ArgumentParser(description='Convert FP32 SavedModel to full INT8 TFLite')
    parser.add_argument('--saved-model', default='training/models/fp32_saved_model')
    parser.add_argument('--dataset', default='training/logibridge_dataset.csv')
    parser.add_argument('--stats-file', default='data_pipeline/training_stats.npy')
    parser.add_argument('--output', default='training/models/model_int8.tflite')
    args = parser.parse_args()

    saved_model = ROOT / args.saved_model
    dataset_path = ROOT / args.dataset
    stats_path = ROOT / args.stats_file
    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    feature_cols = ['temp_mean', 'temp_std', 'temp_roc_per_min', 'vib_rms', 'vib_peak', 'vib_kurtosis']
    X = df[feature_cols].astype('float32').values
    stats = np.load(stats_path)
    mean, std = stats[0], stats[1]
    X = (X - mean) / std

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: representative_dataset_gen(X, num_samples=200)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    output_path.write_bytes(tflite_model)
    print(f'Saved INT8 model to {output_path} ({output_path.stat().st_size / 1024:.2f} KB)')


if __name__ == '__main__':
    main()