import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def build_model(input_dim, num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax'),
    ])
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def main():
    parser = argparse.ArgumentParser(description='Train LogiEdge MLP classifier')
    parser.add_argument('--dataset', default='training/logibridge_dataset.csv')
    parser.add_argument('--stats-file', default='data_pipeline/training_stats.npy')
    parser.add_argument('--model-dir', default='training/models/fp32_saved_model')
    parser.add_argument('--keras-path', default='training/models/fp32_model.keras')
    parser.add_argument('--metrics-json', default='training/models/train_metrics.json')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()

    dataset_path = ROOT / args.dataset
    stats_path = ROOT / args.stats_file
    model_dir = ROOT / args.model_dir
    keras_path = ROOT / args.keras_path
    metrics_json = ROOT / args.metrics_json

    df = pd.read_csv(dataset_path)
    feature_cols = ['temp_mean', 'temp_std', 'temp_roc_per_min', 'vib_rms', 'vib_peak', 'vib_kurtosis']
    X = df[feature_cols].astype('float32').values
    y = df['label_id'].astype('int32').values

    stats = np.load(stats_path)
    mean, std = stats[0], stats[1]
    X = (X - mean) / std

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(X.shape[1], len(np.unique(y)))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True)
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1,
        callbacks=callbacks,
    )

    y_prob = model.predict(X_val, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    acc = float(accuracy_score(y_val, y_pred))

    model.export(str(model_dir))
    model.save(str(keras_path))

    metrics = {
        'validation_accuracy': acc,
        'classification_report': classification_report(y_val, y_pred, output_dict=True),
        'confusion_matrix': confusion_matrix(y_val, y_pred).tolist(),
        'epochs_ran': len(history.history['loss'])
    }
    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_json, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps({'validation_accuracy': acc, 'model_dir': str(model_dir)}, indent=2))
    if acc < 0.88:
        raise SystemExit('Validation accuracy below required 88% threshold.')


if __name__ == '__main__':
    main()