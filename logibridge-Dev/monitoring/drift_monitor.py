import argparse
import json
import os
import time
from collections import deque
from datetime import datetime

import numpy as np
import paho.mqtt.client as mqtt


def parse_confidence(payload):
    if 'confidence' in payload:
        return float(payload['confidence'])
    if 'probabilities' in payload:
        probs = np.array(payload['probabilities'], dtype=float)
        return float(np.max(probs))
    raise ValueError('Inference message must contain confidence or probabilities')


def bin_counts(values, bins):
    values = np.asarray(values, dtype=float)
    counts, _ = np.histogram(values, bins=bins)
    return counts.astype(float)


def proportions_from_counts(counts, eps=1e-6):
    props = counts / max(np.sum(counts), 1.0)
    props = np.clip(props, eps, None)
    props = props / np.sum(props)
    return props


def compute_psi(expected_props, actual_props, eps=1e-6):
    e = np.clip(np.asarray(expected_props, dtype=float), eps, None)
    a = np.clip(np.asarray(actual_props, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference_if_missing(reference_path, broker_host, broker_port, truck_id, samples=300):
    if os.path.exists(reference_path):
        print(f'[PSI] Reference file found: {reference_path}')
        with open(reference_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    print(f'[PSI] Reference file not found. Building new reference from {samples} clean Normal-class windows...')

    topic = f'logibridge/trucks/{truck_id}/inference'
    bins = [0.0, 0.25, 0.50, 0.75, 1.0 + 1e-9]
    confidences = []
    done = {'flag': False}

    def on_connect(client, userdata, flags, rc):
        print(f'[PSI-REF] Connected rc={rc}, subscribing to {topic}')
        client.subscribe(topic, qos=1)

    def on_message(client, userdata, msg):
        payload = json.loads(msg.payload.decode('utf-8'))
        conf = parse_confidence(payload)
        confidences.append(conf)
        print(f'[PSI-REF] {len(confidences)}/{samples} confidence={conf:.4f}')
        if len(confidences) >= samples:
            done['flag'] = True

    client = mqtt.Client(client_id=f'{truck_id}_psi_reference_builder')
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(broker_host, broker_port, keepalive=60)
    client.loop_start()

    try:
        while not done['flag']:
            time.sleep(0.1)
    except KeyboardInterrupt:
        print('\n[PSI-REF] Interrupted during reference creation')
        raise
    finally:
        client.loop_stop()
        client.disconnect()

    if len(confidences) == 0:
        raise RuntimeError('No inference messages received while building reference distribution.')

    counts = bin_counts(confidences, bins)
    proportions = proportions_from_counts(counts)

    result = {
        'created_at': datetime.utcnow().isoformat() + 'Z',
        'truck_id': truck_id,
        'topic': topic,
        'num_samples': len(confidences),
        'source_class': 'Normal',
        'bins': [0.0, 0.25, 0.50, 0.75, 1.0],
        'counts': counts.astype(int).tolist(),
        'proportions': [round(float(x), 6) for x in proportions.tolist()]
    }

    os.makedirs(os.path.dirname(reference_path), exist_ok=True)
    with open(reference_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f'[PSI] Saved new reference distribution to {reference_path}')
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description='PSI drift monitor for LogiEdge confidence scores')
    parser.add_argument('--broker-host', default='localhost')
    parser.add_argument('--broker-port', type=int, default=1883)
    parser.add_argument('--truck-id', default='truck_01')
    parser.add_argument('--reference', default='monitoring/reference_dist.json')
    parser.add_argument('--reference-samples', type=int, default=300)
    parser.add_argument('--window-size', type=int, default=100)
    parser.add_argument('--interval-sec', type=int, default=60)
    parser.add_argument('--alert-threshold', type=float, default=0.25)
    parser.add_argument('--recovery-threshold', type=float, default=0.10)
    args = parser.parse_args()

    ref = build_reference_if_missing(
        reference_path=args.reference,
        broker_host=args.broker_host,
        broker_port=args.broker_port,
        truck_id=args.truck_id,
        samples=args.reference_samples
    )

    bins = ref['bins']
    bins_hist = bins[:-1] + [bins[-1] + 1e-9]
    expected_props = np.array(ref['proportions'], dtype=float)

    topic = f'logibridge/trucks/{args.truck_id}/inference'
    recent = deque(maxlen=args.window_size)
    last_report = 0.0

    def on_connect(client, userdata, flags, rc):
        print(f'[PSI] Connected rc={rc}, subscribing to {topic}')
        client.subscribe(topic, qos=1)

    def on_message(client, userdata, msg):
        payload = json.loads(msg.payload.decode('utf-8'))
        conf = parse_confidence(payload)
        recent.append(conf)
        print(f'[PSI] received confidence={conf:.4f} buffer={len(recent)}/{args.window_size}')

    client = mqtt.Client(client_id=f'{args.truck_id}_psi_monitor')
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.broker_host, args.broker_port, keepalive=60)
    client.loop_start()

    try:
        while True:
            now = time.time()
            if now - last_report >= args.interval_sec:
                last_report = now

                if len(recent) < args.window_size:
                    print(f'[PSI] Waiting for full rolling window: {len(recent)}/{args.window_size}')
                    continue

                counts = bin_counts(list(recent), bins_hist)
                actual_props = proportions_from_counts(counts)
                psi = compute_psi(expected_props, actual_props)

                print(json.dumps({
                    'timestamp': datetime.utcnow().isoformat() + 'Z',
                    'psi': round(psi, 6),
                    'counts': counts.astype(int).tolist(),
                    'actual_props': [round(float(x), 6) for x in actual_props.tolist()]
                }))

                if psi > args.alert_threshold:
                    print(f'[LOGIBRIDGE DRIFT ALERT] PSI={psi:.3f}')
                elif psi < args.recovery_threshold:
                    print(f'[LOGIBRIDGE RECOVERY] PSI={psi:.3f}')

            time.sleep(0.5)

    except KeyboardInterrupt:
        print('\n[PSI] Stopped by user')
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == '__main__':
    main()