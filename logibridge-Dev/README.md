# logibridge
logibridge repo created for ML On Edge Assignment

## Mosquitto Test

Subscribe topic:
Terminal 1: 
cd "C:\Program Files\mosquitto"
mosquitto_sub -h localhost -p 1883 -t test/topic

Publish Topic
Terminal 2:
cd "C:\Program Files\mosquitto"
mosquitto_pub -h localhost -p 1883 -t test/topic -m "Hello MQTT"

## Execution Steps
Note: All the execution steps need to run on logibridge directory

### Data Generation

python training/generate_dataset.py

### Train Model

python training/train_model.py

### Convert Model

python training/convert_ptq.py

### Docker Build

docker build -f inference/Dockerfile -t logibridge-infer .

### Docker Run

 for Running Realtime inferencing

 docker run --rm -e INFERENCE_MODE=realtime -e MODEL_PATH=/app/model.tflite logibridge-infer

 for Running Realtime inferencing with shifting stats

 docker run --rm -e INFERENCE_MODE=realtime -e SHIFT_STATS=1 -e MODEL_PATH=/app/model.tflite logibridge-infer

 in another terminal run teh belwo command to see the inference result

 cd "C:\Program Files\mosquitto"
 mosquitto_sub.exe -h localhost -t logibridge/trucks/truck_01/inference 

### running inferencing with shifting stats of the training data

 python inference/inference_service.py --mode evaluate --model-path training/models/model_int8.tflite --stats-path data_pipeline/training_stats.npy --dataset-csv training/logibridge_dataset.csv

### PSI Monitoring

 During the monitoring time the Docker container should be running realtime inference mode
   
 In terminal 1 run:
 python data_pipeline/simulator.py --anomaly none --runtime 55
 
 In terminal 2 run Reference Builder:
 
 python monitoring/reference_builder.py --broker-host localhost --broker-port 1883 --truck-id truck_01 --samples 300 --out monitoring/reference_dist.json

 once its completed in terminal 1 run simulator with different modes

 python data_pipeline/simulator.py --anomaly none --runtime 10
 python data_pipeline/simulator.py --anomaly combined --runtime 55

 In terminal 2 run Alert Generator:

 python monitoring/drift_monitor.py --broker-host localhost --broker-port 1883 --truck-id truck_01 --reference monitoring/reference_dist.json --window-size 100 --interval-sec 60

### Optimization

python optimisation/benchmark.py --data training/logibridge_dataset.csv --fp32-model training/models/fp32_model.keras --outdir optimisation/results  

### Deployment with ansible
1> wsl
1> ansible-playbook -i deployment/inventory.ini deployment/logibridge_deploy.yml -K

Note: for running ansible playbook run the terminal/powershell with admin mode

### For Benchmarking run the below

python optimisation/benchmark.py --data training/logibridge_dataset.csv --fp32-model training/models/fp32_model.keras --outdir optimisation/results

