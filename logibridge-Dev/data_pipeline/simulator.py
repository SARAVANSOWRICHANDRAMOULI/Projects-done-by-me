import argparse
import json
import random
import signal
import time
from datetime import datetime, timezone

import numpy as np
import paho.mqtt.client as mqtt


BROKER_HOST = "localhost"
BROKER_PORT = 1883
DEFAULT_TRUCK_ID = "truck_01"

running = True


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def build_payload(truck_id, sensor_type, value=None, unit=None, extra=None):
    payload = {
        "truck_id": truck_id,
        "sensor_type": sensor_type,
        "timestamp": utc_now(),
    }
    if value is not None:
        payload["value"] = round(float(value), 4)
    if unit is not None:
        payload["unit"] = unit
    if extra:
        payload.update(extra)
    return json.dumps(payload)


def on_connect(client, userdata, flags, rc):
    print(f"[MQTT] Connected with rc={rc}")


def handle_signal(sig, frame):
    global running
    running = False
    print("\n[SIM] Shutdown requested...")


def main():
    parser = argparse.ArgumentParser(description="Cold-chain truck sensor simulator")
    parser.add_argument(
        "--anomaly",
        choices=["none", "temp_drift", "vibration", "combined"],
        default="none",
        help="Anomaly mode"
    )
    parser.add_argument("--truck-id", default=DEFAULT_TRUCK_ID, help="Truck identifier")
    parser.add_argument("--broker-host", default=BROKER_HOST, help="MQTT broker host")
    parser.add_argument("--broker-port", type=int, default=BROKER_PORT, help="MQTT broker port")
    parser.add_argument(
        "--runtime",
        type=int,
        required=True,
        help="Runtime in minutes"
    )
    args = parser.parse_args()

    if args.runtime <= 0:
        raise ValueError("Runtime must be a positive integer representing minutes.")

    truck_id = args.truck_id
    temp_topic = f"logibridge/trucks/{truck_id}/sensors/temperature"
    vib_topic = f"logibridge/trucks/{truck_id}/sensors/vibration_rms"
    door_topic = f"logibridge/trucks/{truck_id}/sensors/door_event"
    heartbeat_topic = f"logibridge/trucks/{truck_id}/system/heartbeat"

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    client = mqtt.Client(client_id=f"{truck_id}_simulator")
    client.on_connect = on_connect
    client.connect(args.broker_host, args.broker_port, keepalive=60)
    client.loop_start()

    temp_base = 4.0
    temp_drift_increment = 0.08
    cumulative_temp_drift = 0.0

    start_time = time.time()
    end_time = start_time + (args.runtime * 60)

    next_temp_time = time.time()
    next_vib_time = time.time()
    next_heartbeat_time = time.time()
    next_door_time = time.time() + random.randint(20, 60)

    door_state = "CLOSE"

    print(
        f"[SIM] Starting simulator for {truck_id} with anomaly={args.anomaly} "
        f"for {args.runtime} minute(s)"
    )

    while running and time.time() < end_time:
        now = time.time()

        if now >= next_temp_time:
            if args.anomaly in ["temp_drift", "combined"]:
                cumulative_temp_drift += temp_drift_increment
            temp_value = np.random.normal(temp_base + cumulative_temp_drift, 0.3)
            client.publish(
                temp_topic,
                build_payload(truck_id, "temperature", temp_value, "C"),
                qos=1
            )
            print(f"[TEMP] {temp_value:.3f} C")
            next_temp_time += 1.0

        if now >= next_vib_time:
            if args.anomaly in ["vibration", "combined"]:
                vib_value = np.random.normal(1.2, 0.15)
            else:
                vib_value = np.random.normal(0.45, 0.05)
            vib_value = max(0.0, vib_value)
            client.publish(
                vib_topic,
                build_payload(truck_id, "vibration_rms", vib_value, "g"),
                qos=1
            )
            print(f"[VIB]  {vib_value:.3f} g")
            next_vib_time += 2.0

        if now >= next_door_time:
            door_state = "OPEN" if door_state == "CLOSE" else "CLOSE"
            payload = build_payload(truck_id, "door_event", extra={"event": door_state})
            client.publish(door_topic, payload, qos=1)
            print(f"[DOOR] {door_state}")
            next_door_time += random.randint(20, 60)

        if now >= next_heartbeat_time:
            hb = {
                "truck_id": truck_id,
                "timestamp": utc_now(),
                "status": "alive",
                "anomaly_mode": args.anomaly
            }
            client.publish(heartbeat_topic, json.dumps(hb), qos=0)
            next_heartbeat_time += 10.0

        time.sleep(0.05)

    print(f"[SIM] Completed {args.runtime} minute(s) of execution.")
    client.loop_stop()
    client.disconnect()
    print("[SIM] Stopped cleanly.")


if __name__ == "__main__":
    main()