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

BROKER_HOST = "localhost"
BROKER_PORT = 1883
DEFAULT_TRUCK_ID = "truck_01"
STATS_FILE = "training_stats.npy"

running = True

temp_raw = deque(maxlen=3600)
vib_raw = deque(maxlen=3600)
door_events = deque(maxlen=500)

temp_filt_hist = deque(maxlen=5)
vib_filt_hist = deque(maxlen=5)


def handle_signal(sig, frame):
    global running
    running = False
    print("\n[PRE] Shutdown requested...")


def parse_ts(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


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
    return np.array([
        np.mean(temp_vals),
        np.std(temp_vals),
        temp_roc_per_min,
    ], dtype=np.float32)


def extract_vibration_features(vib_win):
    vib_vals = np.array([x[2] for x in vib_win], dtype=float)
    return np.array([
        np.sqrt(np.mean(np.square(vib_vals))),
        np.max(vib_vals),
        kurtosis_np(vib_vals),
    ], dtype=np.float32)


def fuse_features(temp_features, vib_features):
    return np.concatenate([temp_features, vib_features]).astype(np.float32)


def compute_feature_vector(end_ts):
    start_ts = end_ts - 30.0
    temp_win = get_window_samples(temp_raw, start_ts, end_ts)
    vib_win = get_window_samples(vib_raw, start_ts, end_ts)

    if len(temp_win) < 10 or len(vib_win) < 5:
        return None

    temp_features = extract_temperature_features(temp_win)
    vib_features = extract_vibration_features(vib_win)
    return fuse_features(temp_features, vib_features)


def save_training_stats(feature_matrix, out_path):
    mean = np.mean(feature_matrix, axis=0)
    std = np.std(feature_matrix, axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    stats = np.vstack([mean, std]).astype(np.float32)
    np.save(out_path, stats)
    print(f"[PRE] Saved stats to {out_path}")
    print(f"[PRE] Mean: {mean}")
    print(f"[PRE] Std : {std}")


def load_training_stats(path):
    stats = np.load(path)
    return stats[0], stats[1]


def normalize(features, mean, std):
    return (features - mean) / std


def collect_stats_if_needed(stats_file, stats_duration_sec):
    if os.path.exists(stats_file):
        print(f"[PRE] Found existing stats file: {stats_file}")
        return load_training_stats(stats_file)

    print(f"[PRE] Stats file not found: {stats_file}")
    print("[PRE] Auto-creating training_stats.npy from incoming clean Normal data...")
    print(f"[PRE] Collecting for {stats_duration_sec} seconds...")

    collected = []
    start_time = time.time()
    last_feature_time = 0.0

    while running and (time.time() - start_time) < stats_duration_sec:
        now = time.time()
        if now - last_feature_time >= 10.0:
            last_feature_time = now
            fv = compute_feature_vector(now)
            if fv is not None:
                collected.append(fv)
                print(f"[PRE][STATS] fused={np.round(fv, 4)}")
        time.sleep(0.2)

    if not collected:
        raise RuntimeError(
            "Could not collect any feature windows for stats creation. "
            "Start simulator.py with --anomaly none and retry."
        )

    feature_matrix = np.vstack(collected)
    save_training_stats(feature_matrix, stats_file)
    return load_training_stats(stats_file)


def export_feature_rows(rows, export_file):
    fieldnames = [
        "timestamp",
        "temp_mean",
        "temp_std",
        "temp_roc_per_min",
        "vib_rms",
        "vib_peak",
        "vib_kurtosis",
        "label_name",
    ]
    export_dir = os.path.dirname(export_file)
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)

    with open(export_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[PRE] Exported {len(rows)} rows to {export_file}")


def main():
    parser = argparse.ArgumentParser(description="Cold-chain preprocessing pipeline")
    parser.add_argument("--truck-id", default=DEFAULT_TRUCK_ID)
    parser.add_argument("--broker-host", default=BROKER_HOST)
    parser.add_argument("--broker-port", type=int, default=BROKER_PORT)
    parser.add_argument("--stats-file", default=STATS_FILE)
    parser.add_argument(
        "--mode",
        choices=["collect_stats", "runtime", "shifted_stats_test", "export_dataset"],
        default="runtime"
    )
    parser.add_argument(
        "--stats-duration-sec",
        type=int,
        default=600,
        help="10 minutes = 600 sec for clean normal data stats collection"
    )
    parser.add_argument("--output-label", default="Unknown")
    parser.add_argument("--output-runtime-min", type=int, default=15)
    args = parser.parse_args()

    truck_id = args.truck_id
    temp_topic = f"logibridge/trucks/{truck_id}/sensors/temperature"
    vib_topic = f"logibridge/trucks/{truck_id}/sensors/vibration_rms"
    door_topic = f"logibridge/trucks/{truck_id}/sensors/door_event"

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    def on_connect(client, userdata, flags, rc):
        print(f"[MQTT] Connected with rc={rc}")
        client.subscribe(temp_topic, qos=1)
        client.subscribe(vib_topic, qos=1)
        client.subscribe(door_topic, qos=1)

    def on_message(client, userdata, msg):
        payload = json.loads(msg.payload.decode("utf-8"))
        ts = parse_ts(payload["timestamp"])

        if msg.topic == temp_topic:
            val = float(payload["value"])
            filt = moving_average(temp_filt_hist, val)
            temp_raw.append((ts, val, filt))

        elif msg.topic == vib_topic:
            val = float(payload["value"])
            filt = moving_average(vib_filt_hist, val)
            vib_raw.append((ts, val, filt))

        elif msg.topic == door_topic:
            door_events.append({
                "timestamp": ts,
                "event": payload.get("event", "UNKNOWN")
            })

    client = mqtt.Client(client_id=f"{truck_id}_preprocessor")
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.broker_host, args.broker_port, keepalive=60)
    client.loop_start()

    print(f"[PRE] Started for {truck_id} in mode={args.mode}")

    mean = std = None

    if args.mode == "collect_stats":
        collect_stats_if_needed(args.stats_file, args.stats_duration_sec)
        print("[PRE] Stats collection completed.")
        client.loop_stop()
        client.disconnect()
        return

    if args.mode in ["runtime", "shifted_stats_test", "export_dataset"]:
        mean, std = collect_stats_if_needed(args.stats_file, args.stats_duration_sec)
        if args.mode == "shifted_stats_test":
            mean = mean + 3 * std
            print("[PRE] Using intentionally shifted stats: mean + 3σ")

    last_feature_time = 0.0
    start_time = time.time()
    export_rows = []
    export_file = os.getenv("LOGIBRIDGE_EXPORT_FILE")

    while running:
        now = time.time()

        if now - last_feature_time >= 10.0:
            last_feature_time = now
            fv = compute_feature_vector(now)

            if fv is not None:
                norm_fv = normalize(fv, mean, std)
                print(f"[FV] fused_raw={np.round(fv, 4)}")
                print(f"[FV] fused_norm={np.round(norm_fv, 4)}")

                if args.mode == "export_dataset":
                    export_rows.append({
                        "timestamp": datetime.utcnow().isoformat() + "Z",
                        "temp_mean": float(fv[0]),
                        "temp_std": float(fv[1]),
                        "temp_roc_per_min": float(fv[2]),
                        "vib_rms": float(fv[3]),
                        "vib_peak": float(fv[4]),
                        "vib_kurtosis": float(fv[5]),
                        "label_name": args.output_label,
                    })

        if args.mode == "export_dataset" and (time.time() - start_time) >= (args.output_runtime_min * 60):
            if not export_file:
                raise RuntimeError(
                    "LOGIBRIDGE_EXPORT_FILE environment variable not set for export_dataset mode."
                )
            export_feature_rows(export_rows, export_file)
            break

        time.sleep(0.2)

    client.loop_stop()
    client.disconnect()
    print("[PRE] Stopped cleanly.")


if __name__ == "__main__":
    main()