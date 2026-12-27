import argparse
import csv
import json
import os
import signal
import time
from collections import deque
from datetime import datetime

import numpy as np
import paho.mqtt.client as mqtt

running = True

temp_raw = deque(maxlen=3600)
vib_raw = deque(maxlen=3600)
temp_filt_hist = deque(maxlen=5)
vib_filt_hist = deque(maxlen=5)


def parse_ts(ts):
    return datetime.fromisoformat(ts.replace('Z', '+00:00')).timestamp()


def moving_average(history, x):
    history.append(x)
    return float(np.mean(history))


def kurtosis_np(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 4:
        return 0.0
    mu = np.mean(x)
    sigma = np.std(x)
    if sigma < 1e-9:
        return 0.0
    return float(np.mean(((x - mu) / sigma) ** 4))


def get_window_samples(buffer, start_ts, end_ts):
    return [x for x in buffer if start_ts <= x[0] <= end_ts]


def extract_temperature_features(temp_win):
    temp_vals = np.array([x[2] for x in temp_win], dtype=float)
    duration_sec = max(temp_win[-1][0] - temp_win[0][0], 1e-6)
    temp_roc_per_min = ((temp_vals[-1] - temp_vals[0]) / duration_sec) * 60.0
    return np.array([np.mean(temp_vals), np.std(temp_vals), temp_roc_per_min], dtype=np.float32)


def extract_vibration_features(vib_win):
    vib_vals = np.array([x[2] for x in vib_win], dtype=float)
    return np.array([
        np.sqrt(np.mean(np.square(vib_vals))),
        np.max(vib_vals),
        kurtosis_np(vib_vals)
    ], dtype=np.float32)


def compute_feature_vector(end_ts, window_sec=30):
    start_ts = end_ts - window_sec
    temp_win = get_window_samples(temp_raw, start_ts, end_ts)
    vib_win = get_window_samples(vib_raw, start_ts, end_ts)
    if len(temp_win) < 10 or len(vib_win) < 5:
        return None
    return np.concatenate([
        extract_temperature_features(temp_win),
        extract_vibration_features(vib_win)
    ]).astype(np.float32)


def handle_signal(sig, frame):
    global running
    running = False


def load_model(model_path):
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    return interpreter, input_details, output_details


def run_tflite(interpreter, input_details, output_details, x):
    if input_details['dtype'] == np.int8:
        in_scale, in_zero = input_details['quantization']
        x_q = np.round(x / in_scale + in_zero).astype(np.int8)
        interpreter.set_tensor(input_details['index'], x_q)
    else:
        interpreter.set_tensor(input_details['index'], x.astype(np.float32))

    interpreter.invoke()
    out = interpreter.get_tensor(output_details['index'])

    if output_details['dtype'] == np.int8:
        out_scale, out_zero = output_details['quantization']
        out = (out.astype(np.float32) - out_zero) * out_scale

    return out[0]


def evaluate_csv(dataset_csv, model_path, stats_path, shift_stats=False, output_csv=None):
    stats = np.load(stats_path)
    mean, std = stats[0], stats[1]
    if shift_stats:
        mean = mean + 3 * std

    interpreter, input_details, output_details = load_model(model_path)

    rows = []
    with open(dataset_csv, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fv = np.array([
                float(row['temp_mean']),
                float(row['temp_std']),
                float(row['temp_roc_per_min']),
                float(row['vib_rms']),
                float(row['vib_peak']),
                float(row['vib_kurtosis']),
            ], dtype=np.float32)

            y_true = int(row['label_id']) if 'label_id' in row and row['label_id'] != '' else None
            x = ((fv - mean) / std).reshape(1, -1).astype(np.float32)
            probs = run_tflite(interpreter, input_details, output_details, x)
            y_pred = int(np.argmax(probs))
            conf = float(np.max(probs))

            rows.append({
                'timestamp': row.get('timestamp', ''),
                'y_true': y_true,
                'y_pred': y_pred,
                'confidence': conf,
                'shifted_stats': int(shift_stats),
                'prob_0': float(probs[0]),
                'prob_1': float(probs[1]),
                'prob_2': float(probs[2]),
            })

    valid = [r for r in rows if r['y_true'] is not None]
    accuracy = None
    if valid:
        accuracy = sum(int(r['y_true'] == r['y_pred']) for r in valid) / len(valid)

    if output_csv:
        fieldnames = ['timestamp', 'y_true', 'y_pred', 'confidence', 'shifted_stats', 'prob_0', 'prob_1', 'prob_2']
        with open(output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    return accuracy, rows


def serve_realtime(model_path, stats_path, broker_host, broker_port, truck_id, step_sec=10, window_sec=30, shift_stats=False):
    global running

    stats = np.load(stats_path)
    mean, std = stats[0], stats[1]
    if shift_stats:
        mean = mean + 3 * std

    interpreter, input_details, output_details = load_model(model_path)

    temp_topic = f'logibridge/trucks/{truck_id}/sensors/temperature'
    vib_topic = f'logibridge/trucks/{truck_id}/sensors/vibration_rms'
    door_topic = f'logibridge/trucks/{truck_id}/sensors/door_event'
    out_topic = f'logibridge/trucks/{truck_id}/inference'

    def on_connect(client, userdata, flags, rc):
        client.subscribe(temp_topic, qos=1)
        client.subscribe(vib_topic, qos=1)
        client.subscribe(door_topic, qos=1)

    def on_message(client, userdata, msg):
        payload = json.loads(msg.payload.decode('utf-8'))
        ts = parse_ts(payload['timestamp'])
        if msg.topic == temp_topic:
            val = float(payload['value'])
            filt = moving_average(temp_filt_hist, val)
            temp_raw.append((ts, val, filt))
        elif msg.topic == vib_topic:
            val = float(payload['value'])
            filt = moving_average(vib_filt_hist, val)
            vib_raw.append((ts, val, filt))

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    client = mqtt.Client(client_id=f'{truck_id}_inference_service')
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(broker_host, broker_port, keepalive=60)
    client.loop_start()

    last_step = 0.0
    while running:
        now = time.time()
        if now - last_step >= step_sec:
            last_step = now
            fv = compute_feature_vector(now, window_sec=window_sec)
            if fv is None:
                time.sleep(0.1)
                continue

            x = ((fv - mean) / std).reshape(1, -1).astype(np.float32)
            probs = run_tflite(interpreter, input_details, output_details, x)
            pred = int(np.argmax(probs))

            msg = {
                'truck_id': truck_id,
                'timestamp': datetime.utcnow().isoformat() + 'Z',
                'prediction': pred,
                'probabilities': [float(p) for p in probs],
                'features': fv.round(4).tolist(),
                'shifted_stats': shift_stats,
            }
            client.publish(out_topic, json.dumps(msg), qos=1)
            print(json.dumps(msg))

        time.sleep(0.1)

    client.loop_stop()
    client.disconnect()


def main():
    parser = argparse.ArgumentParser(description='LogiEdge inference service and stats-shift evaluator')
    parser.add_argument('--mode', choices=['realtime', 'evaluate'], default='realtime')
    parser.add_argument('--model-path', default=os.getenv('MODEL_PATH', '/app/model.tflite'))
    parser.add_argument('--stats-path', default=os.getenv('STATS_PATH', '/app/training_stats.npy'))
    parser.add_argument('--broker-host', default=os.getenv('BROKER_HOST', 'localhost'))
    parser.add_argument('--broker-port', type=int, default=int(os.getenv('BROKER_PORT', '1883')))
    parser.add_argument('--truck-id', default=os.getenv('TRUCK_ID', 'truck_01'))
    parser.add_argument('--step-sec', type=int, default=10)
    parser.add_argument('--window-sec', type=int, default=30)
    parser.add_argument('--shift-stats', action='store_true')
    parser.add_argument('--dataset-csv', default='training/logibridge_dataset.csv')
    parser.add_argument('--correct-out', default='inference/eval_correct_stats.csv')
    parser.add_argument('--shifted-out', default='inference/eval_shifted_stats.csv')
    args = parser.parse_args()

    if args.mode == 'evaluate':
        acc_correct, _ = evaluate_csv(
            args.dataset_csv, args.model_path, args.stats_path,
            shift_stats=False, output_csv=args.correct_out
        )
        acc_shifted, _ = evaluate_csv(
            args.dataset_csv, args.model_path, args.stats_path,
            shift_stats=True, output_csv=args.shifted_out
        )

        delta = None
        if acc_correct is not None and acc_shifted is not None:
            delta = acc_shifted - acc_correct

        result = {
            'accuracy_correct_stats': acc_correct,
            'accuracy_shifted_stats': acc_shifted,
            'accuracy_delta': delta,
            'correct_out': args.correct_out,
            'shifted_out': args.shifted_out,
        }
        print(json.dumps(result, indent=2))
        return

    serve_realtime(
        model_path=args.model_path,
        stats_path=args.stats_path,
        broker_host=args.broker_host,
        broker_port=args.broker_port,
        truck_id=args.truck_id,
        step_sec=args.step_sec,
        window_sec=args.window_sec,
        shift_stats=args.shift_stats,
    )


if __name__ == '__main__':
    main()