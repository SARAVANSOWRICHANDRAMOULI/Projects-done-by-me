import argparse
import json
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
    return counts.astype(int)


def proportions_from_counts(counts, eps=1e-6):
    counts = np.asarray(counts, dtype=float)
    props = counts / max(np.sum(counts), 1.0)
    props = np.clip(props, eps, None)
    props = props / np.sum(props)
    return props


def main():
    parser = argparse.ArgumentParser(description='Build reference confidence distribution for PSI monitoring')
    parser.add_argument('--broker-host', default='localhost')
    parser.add_argument('--broker-port', type=int, default=1883)
    parser.add_argument('--truck-id', default='truck_01')
    parser.add_argument('--samples', type=int, default=300)
    parser.add_argument('--out', default='monitoring/reference_dist.json')
    args = parser.parse_args()

    topic = f'logibridge/trucks/{args.truck_id}/inference'
    bins = [0.0, 0.25, 0.50, 0.75, 1.0 + 1e-9]
    confidences = []
    done = {'flag': False}

    def on_connect(client, userdata, flags, rc):
        print(f'[REF] Connected rc={rc}, subscribing to {topic}')
        client.subscribe(topic, qos=1)

    def on_message(client, userdata, msg):
        payload = json.loads(msg.payload.decode('utf-8'))
        conf = parse_confidence(payload)
        confidences.append(conf)
        print(f'[REF] {len(confidences)}/{args.samples} confidence={conf:.4f}')
        if len(confidences) >= args.samples:
            done['flag'] = True

    client = mqtt.Client(client_id=f'{args.truck_id}_reference_builder')
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.broker_host, args.broker_port, keepalive=60)
    client.loop_start()

    try:
        while not done['flag']:
            pass
    except KeyboardInterrupt:
        print('\n[REF] Interrupted')
    finally:
        client.loop_stop()
        client.disconnect()

    if len(confidences) == 0:
        raise RuntimeError('No inference messages received.')

    counts = bin_counts(confidences, bins)
    proportions = proportions_from_counts(counts)

    result = {
        'created_at': datetime.utcnow().isoformat() + 'Z',
        'truck_id': args.truck_id,
        'topic': topic,
        'num_samples': len(confidences),
        'source_class': 'Normal',
        'bins': [0.0, 0.25, 0.50, 0.75, 1.0],
        'counts': counts.tolist(),
        'proportions': [round(float(x), 6) for x in proportions.tolist()]
    }

    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)

    print(f'[REF] Saved reference distribution to {args.out}')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()