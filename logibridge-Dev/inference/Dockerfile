FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir numpy paho-mqtt tensorflow-cpu==2.16.1

COPY inference/inference_service.py /app/inference_service.py
COPY data_pipeline/training_stats.npy /app/training_stats.npy
COPY training/logibridge_dataset.csv /app/logibridge_dataset.csv
COPY training/models/model_int8.tflite /app/model.tflite

ENV MODEL_PATH=/app/model.tflite \
    STATS_PATH=/app/training_stats.npy \
    DATASET_CSV=/app/logibridge_dataset.csv \
    BROKER_HOST=host.docker.internal \
    BROKER_PORT=1883 \
    TRUCK_ID=truck_01 \
    INFERENCE_MODE=realtime

CMD ["sh", "-c", "python inference_service.py --mode ${INFERENCE_MODE} --model-path ${MODEL_PATH} --stats-path ${STATS_PATH} --dataset-csv ${DATASET_CSV} --broker-host ${BROKER_HOST} --broker-port ${BROKER_PORT} --truck-id ${TRUCK_ID} ${SHIFT_STATS:+--shift-stats}"]