import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import psutil
import tensorflow as tf
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split

try:
    import tensorflow_model_optimization as tfmot
except Exception:
    tfmot = None


SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

FEATURE_COLS = [
    'temp_mean',
    'temp_std',
    'temp_roc_per_min',
    'vib_rms',
    'vib_peak',
    'vib_kurtosis'
]


@dataclass
class BenchmarkResult:
    variant: str
    model_path: str
    mean_latency_ms: float
    p95_latency_ms: float
    model_size_kb: float
    accuracy_pct: float
    class2_accuracy_pct: float
    energy_per_inference_mj: float


def load_dataset(csv_path, stats_file=None):
    df = pd.read_csv(csv_path)
    required = set(FEATURE_COLS + ['label_id'])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    X = df[FEATURE_COLS].astype(np.float32).values
    if stats_file:
        stats = np.load(stats_file)
        if stats.shape[0] < 2:
            raise ValueError('Stats file must contain mean and std arrays in first two rows')
        mean, std = stats[0], stats[1]
        std = np.where(std == 0, 1.0, std)
        X = (X - mean) / std

    y = df['label_id'].astype(int).values
    return X, y, df


def split_dataset(X, y):
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_fp32_model(fp32_model_path):
    if not os.path.exists(fp32_model_path):
        raise FileNotFoundError(f'FP32 model not found: {fp32_model_path}')
    try:
        return tf.keras.models.load_model(fp32_model_path)
    except Exception as tf_error:
        try:
            import keras
            return keras.models.load_model(fp32_model_path)
        except Exception as keras_error:
            raise RuntimeError(
                f'Failed to load FP32 model from {fp32_model_path}. '
                f'tf.keras error: {tf_error}; keras error: {keras_error}'
            ) from keras_error


def to_tfmot_compatible_model(model):
    if isinstance(model, tf.keras.Model):
        return model

    if not hasattr(model, 'layers'):
        raise TypeError('Loaded model is not a Keras-like model with layers')

    dense_layers = [layer for layer in model.layers if hasattr(layer, 'units') and hasattr(layer, 'activation')]
    if not dense_layers:
        raise ValueError('Could not infer Dense layer stack for pruning compatibility conversion')

    input_dim = int(model.input_shape[-1])
    converted = tf.keras.Sequential()
    converted.add(tf.keras.layers.Input(shape=(input_dim,)))
    for layer in dense_layers:
        activation_name = layer.activation.__name__ if hasattr(layer.activation, '__name__') else layer.activation
        converted.add(tf.keras.layers.Dense(int(layer.units), activation=activation_name))

    # Build layers and then copy trained weights from the source model.
    _ = converted(np.zeros((1, input_dim), dtype=np.float32), training=False)
    converted.set_weights([w.copy() for w in model.get_weights()])
    return converted


def representative_dataset_gen(X_train, y_train, class2_min_samples=60):
    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int32)
    n_total = min(200, len(X_train))
    if n_total <= 0:
        raise ValueError('Empty training set for representative dataset')

    class2_indices = np.where(y_train == 2)[0]
    class2_take = min(len(class2_indices), max(0, min(class2_min_samples, n_total)))
    idx_parts = []
    if class2_take > 0:
        idx_parts.append(np.random.choice(class2_indices, size=class2_take, replace=False))

    remaining = n_total - class2_take
    if remaining > 0:
        other_indices = np.setdiff1d(np.arange(len(X_train)), idx_parts[0] if idx_parts else np.array([], dtype=np.int64))
        if len(other_indices) < remaining:
            remaining = len(other_indices)
        if remaining > 0:
            idx_parts.append(np.random.choice(other_indices, size=remaining, replace=False))

    idx = np.concatenate(idx_parts) if idx_parts else np.arange(n_total)
    np.random.shuffle(idx)

    def gen():
        for i in idx:
            yield [X_train[i:i + 1]]
    return gen


def convert_ptq_int8(model, X_train, y_train, out_path, class2_calib_min=60):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen(X_train, y_train, class2_min_samples=class2_calib_min)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    with open(out_path, 'wb') as f:
        f.write(tflite_model)
    return out_path


def prune_and_quantize(base_model, X_train, y_train, X_val, y_val, out_dir, class2_calib_min=60):
    if tfmot is None:
        raise ImportError('tensorflow_model_optimization is required for M3')

    os.makedirs(out_dir, exist_ok=True)
    prune_low_magnitude = tfmot.sparsity.keras.prune_low_magnitude
    PolynomialDecay = tfmot.sparsity.keras.PolynomialDecay

    base_model = to_tfmot_compatible_model(base_model)

    # Clone baseline so pruning starts from the trained FP32 checkpoint.
    src_weights = [w.copy() for w in base_model.get_weights()]
    base_model = tf.keras.models.clone_model(base_model)
    base_model.set_weights(src_weights)

    steps_per_epoch = int(np.ceil(len(X_train) / 32.0))
    end_step = steps_per_epoch * 20

    pruning_params = {
        'pruning_schedule': PolynomialDecay(
            initial_sparsity=0.0,
            final_sparsity=0.35,
            begin_step=0,
            end_step=end_step,
        ),
        'block_size': (1, 1),
        'block_pooling_type': 'AVG',
    }
    pruned_model = prune_low_magnitude(base_model, **pruning_params)
    pruned_model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        tfmot.sparsity.keras.UpdatePruningStep(),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=10, restore_best_weights=True
        )
    ]

    pruned_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        verbose=0,
        callbacks=callbacks,
    )

    stripped_model = tfmot.sparsity.keras.strip_pruning(pruned_model)
    pruned_keras_path = os.path.join(out_dir, 'm3_pruned_fp32.keras')
    stripped_model.save(pruned_keras_path)

    m3_tflite_path = os.path.join(out_dir, 'm3_pruned_int8.tflite')
    convert_ptq_int8(stripped_model, X_train, y_train, m3_tflite_path, class2_calib_min=class2_calib_min)

    return stripped_model, pruned_keras_path, m3_tflite_path


def load_tflite_interpreter(tflite_path):
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details


def quantize_input(x, input_details):
    dtype = input_details[0]['dtype']
    if dtype == np.int8:
        scale, zero = input_details[0]['quantization']
        return (x / scale + zero).astype(np.int8)
    return x.astype(dtype)


def dequantize_output(y, output_details):
    dtype = output_details[0]['dtype']
    if dtype == np.int8:
        scale, zero = output_details[0]['quantization']
        return (y.astype(np.float32) - zero) * scale
    return y.astype(np.float32)


def predict_tflite(interpreter, input_details, output_details, X):
    preds = []
    for row in X:
        x = row.astype(np.float32)[None, :]
        x_in = quantize_input(x, input_details)
        interpreter.set_tensor(input_details[0]['index'], x_in)
        interpreter.invoke()
        y = interpreter.get_tensor(output_details[0]['index'])
        y = dequantize_output(y, output_details)
        preds.append(int(np.argmax(y)))
    return np.array(preds)


def predict_tflite_probs(interpreter, input_details, output_details, X):
    probs = []
    for row in X:
        x = row.astype(np.float32)[None, :]
        x_in = quantize_input(x, input_details)
        interpreter.set_tensor(input_details[0]['index'], x_in)
        interpreter.invoke()
        y = interpreter.get_tensor(output_details[0]['index'])
        y = dequantize_output(y, output_details)
        probs.append(y[0])
    return np.asarray(probs, dtype=np.float32)


def predict_keras(model, X):
    y = model(X, training=False).numpy()
    return np.argmax(y, axis=1)


def apply_class2_threshold(probabilities, class2_threshold=0.0):
    preds = np.argmax(probabilities, axis=1).astype(np.int32)
    if class2_threshold is not None and class2_threshold > 0.0:
        preds = np.where(probabilities[:, 2] >= class2_threshold, 2, preds)
    return preds


def build_eval_slices(X, y, eval_folds=1, eval_seed=SEED):
    if eval_folds <= 1:
        return [(X, y)]

    slices = []
    skf = StratifiedKFold(n_splits=eval_folds, shuffle=True, random_state=eval_seed)
    for _, eval_idx in skf.split(X, y):
        slices.append((X[eval_idx], y[eval_idx]))
    return slices


def class_accuracy_pct(y_true, y_pred, class_id):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true == class_id
    total = int(np.sum(mask))
    if total == 0:
        return 0.0
    correct = int(np.sum(y_pred[mask] == class_id))
    return float((correct / total) * 100.0)


def benchmark_latency(loop_fn, n_warmup=10, n_runs=200):
    # Prime psutil counters and model runtime caches before measurements.
    _ = psutil.cpu_percent(interval=None)
    for _ in range(n_warmup):
        loop_fn()

    latencies = []
    cpu_samples = []
    for _ in range(n_runs):
        start = time.perf_counter()
        loop_fn()
        end = time.perf_counter()
        latencies.append((end - start) * 1000.0)
        cpu_samples.append(psutil.cpu_percent(interval=None))

    return np.array(latencies, dtype=np.float64), np.array(cpu_samples, dtype=np.float64)


def benchmark_tflite(tflite_path, eval_slices, variant_name, tdp_w, class2_threshold=0.0):
    interpreter, input_details, output_details = load_tflite_interpreter(tflite_path)

    X_eval, y_eval = eval_slices[0]

    sample_count = min(200, len(X_eval))
    if sample_count == 0:
        raise ValueError('Evaluation set is empty')
    run_indices = np.arange(200) % sample_count
    run_samples = X_eval[run_indices]

    def one_inference(i):
        x = run_samples[i][None, :]
        x_in = quantize_input(x, input_details)
        interpreter.set_tensor(input_details[0]['index'], x_in)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_details[0]['index'])

    idx = {'i': 0}

    def run_loop():
        one_inference(idx['i'])
        idx['i'] = (idx['i'] + 1) % len(run_samples)

    latencies, cpu_samples = benchmark_latency(run_loop, n_warmup=10, n_runs=200)

    fold_acc = []
    fold_class2_acc = []
    for X_fold, y_fold in eval_slices:
        probs = predict_tflite_probs(interpreter, input_details, output_details, X_fold)
        y_pred = apply_class2_threshold(probs, class2_threshold=class2_threshold)
        fold_acc.append(accuracy_score(y_fold, y_pred) * 100.0)
        fold_class2_acc.append(class_accuracy_pct(y_fold, y_pred, class_id=2))

    acc = float(np.mean(fold_acc))
    class2_acc = float(np.mean(fold_class2_acc))

    mean_latency = float(np.mean(latencies))
    p95_latency = float(np.percentile(latencies, 95))
    size_kb = os.path.getsize(tflite_path) / 1024.0

    avg_cpu = float(np.mean(cpu_samples)) if cpu_samples.size else 0.0
    assumed_power_w = tdp_w * max(avg_cpu, 0.0) / 100.0
    energy_mj = assumed_power_w * (mean_latency / 1000.0) * 1000.0

    return BenchmarkResult(
        variant=variant_name,
        model_path=tflite_path,
        mean_latency_ms=mean_latency,
        p95_latency_ms=p95_latency,
        model_size_kb=size_kb,
        accuracy_pct=acc,
        class2_accuracy_pct=class2_acc,
        energy_per_inference_mj=energy_mj,
    )


def benchmark_fp32_keras(model, model_path, eval_slices, variant_name, tdp_w, class2_threshold=0.0):
    X_eval, y_eval = eval_slices[0]
    sample_count = min(200, len(X_eval))
    if sample_count == 0:
        raise ValueError('Evaluation set is empty')
    run_indices = np.arange(200) % sample_count
    run_samples = X_eval[run_indices]

    idx = {'i': 0}

    def run_loop():
        _ = model(run_samples[idx['i']][None, :], training=False)
        idx['i'] = (idx['i'] + 1) % len(run_samples)

    latencies, cpu_samples = benchmark_latency(run_loop, n_warmup=10, n_runs=200)
    fold_acc = []
    fold_class2_acc = []
    for X_fold, y_fold in eval_slices:
        probs = model(X_fold, training=False).numpy()
        y_pred = apply_class2_threshold(probs, class2_threshold=class2_threshold)
        fold_acc.append(accuracy_score(y_fold, y_pred) * 100.0)
        fold_class2_acc.append(class_accuracy_pct(y_fold, y_pred, class_id=2))

    acc = float(np.mean(fold_acc))
    class2_acc = float(np.mean(fold_class2_acc))

    mean_latency = float(np.mean(latencies))
    p95_latency = float(np.percentile(latencies, 95))
    size_kb = os.path.getsize(model_path) / 1024.0

    avg_cpu = float(np.mean(cpu_samples)) if cpu_samples.size else 0.0
    assumed_power_w = tdp_w * max(avg_cpu, 0.0) / 100.0
    energy_mj = assumed_power_w * (mean_latency / 1000.0) * 1000.0

    return BenchmarkResult(
        variant=variant_name,
        model_path=model_path,
        mean_latency_ms=mean_latency,
        p95_latency_ms=p95_latency,
        model_size_kb=size_kb,
        accuracy_pct=acc,
        class2_accuracy_pct=class2_acc,
        energy_per_inference_mj=energy_mj,
    )


def save_outputs(results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in results])
    df.to_csv(os.path.join(out_dir, 'benchmark_results.csv'), index=False)
    with open(os.path.join(out_dir, 'benchmark_results.json'), 'w', encoding='utf-8') as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    return df


def recommend_variant(results_df, latency_budget_ms):
    eligible = results_df[results_df['mean_latency_ms'] <= latency_budget_ms].copy()

    if eligible.empty:
        eligible = results_df.copy()

    eligible = eligible.sort_values(
        by=['accuracy_pct', 'class2_accuracy_pct', 'mean_latency_ms', 'model_size_kb'],
        ascending=[False, False, True, True]
    )
    return eligible.iloc[0]


def main():
    parser = argparse.ArgumentParser(description='Component F model optimisation and benchmarking')
    parser.add_argument('--data', required=True, help='CSV dataset with feature columns and label_id')
    parser.add_argument('--fp32-model', default='training/models/fp32_model.keras')
    parser.add_argument('--stats-file', default='data_pipeline/training_stats.npy')
    parser.add_argument('--outdir', default='optimisation/results')
    parser.add_argument('--latency-budget-ms', type=float, default=90.0 / 3.0)
    parser.add_argument('--tdp-w', type=float, default=45.0, help='Laptop CPU package TDP in watts')
    parser.add_argument('--class2-threshold', type=float, default=0.0, help='Override to class 2 when P(class2) >= threshold')
    parser.add_argument('--eval-folds', type=int, default=1, help='Number of stratified folds for evaluation metrics')
    parser.add_argument('--eval-seed', type=int, default=SEED)
    parser.add_argument('--class2-calib-min', type=int, default=60, help='Minimum class 2 samples in PTQ representative data')
    args = parser.parse_args()

    X, y, _ = load_dataset(args.data, stats_file=args.stats_file)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    X_eval_pool = np.concatenate([X_val, X_test], axis=0)
    y_eval_pool = np.concatenate([y_val, y_test], axis=0)
    eval_slices = build_eval_slices(X_eval_pool, y_eval_pool, eval_folds=args.eval_folds, eval_seed=args.eval_seed)

    os.makedirs(args.outdir, exist_ok=True)

    fp32_model = load_fp32_model(args.fp32_model)

    m2_tflite_path = os.path.join(args.outdir, 'm2_ptq_int8.tflite')
    convert_ptq_int8(
        fp32_model,
        X_train,
        y_train,
        m2_tflite_path,
        class2_calib_min=args.class2_calib_min,
    )

    _, _, m3_tflite_path = prune_and_quantize(
        fp32_model,
        X_train,
        y_train,
        X_val,
        y_val,
        args.outdir,
        class2_calib_min=args.class2_calib_min,
    )

    results = []

    m1_result = benchmark_fp32_keras(
        fp32_model,
        args.fp32_model,
        eval_slices,
        'M1_FP32_BASELINE',
        tdp_w=args.tdp_w,
        class2_threshold=args.class2_threshold,
    )
    results.append(m1_result)

    m2_result = benchmark_tflite(
        m2_tflite_path,
        eval_slices,
        'M2_PTQ_INT8',
        tdp_w=args.tdp_w,
        class2_threshold=args.class2_threshold,
    )
    results.append(m2_result)

    m3_result = benchmark_tflite(
        m3_tflite_path,
        eval_slices,
        'M3_STRUCTURED_PRUNE_PTQ_INT8',
        tdp_w=args.tdp_w,
        class2_threshold=args.class2_threshold,
    )
    results.append(m3_result)

    results_df = save_outputs(results, args.outdir)
    print(results_df.to_string(index=False))

    recommendation = recommend_variant(results_df, args.latency_budget_ms)
    rec_dict = recommendation.to_dict()
    rec_dict['latency_budget_ms'] = args.latency_budget_ms
    rec_dict['class2_threshold'] = args.class2_threshold
    rec_dict['eval_folds'] = args.eval_folds
    with open(os.path.join(args.outdir, 'recommendation.json'), 'w', encoding='utf-8') as f:
        json.dump(rec_dict, f, indent=2)

    print('\nRecommended deployment variant:')
    print(recommendation.to_string())


if __name__ == '__main__':
    main()