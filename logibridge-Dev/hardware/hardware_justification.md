## COMPONENT B – HARDWARE SELECTION AND DEPLOYMENT JUSTIFICATION

The hardware platform plays a vital role in determining the performance, scalability, and operational efficiency of the proposed Edge AI system. This component evaluates multiple hardware platforms using the Constraint Triangle approach and identifies the most suitable device for FreightBridge's cold-chain monitoring application. Furthermore, the computational performance of the selected hardware is analysed using the Roofline Model.

## B.1 Constraint Triangle Analysis

The Constraint Triangle is a widely used decision-making framework for embedded system design. It considers three competing objectives that influence hardware selection.

- Performance (Compute Capability)

- Power Consumption

- Unit Cost

Since improving one objective often affects the others, selecting an appropriate Edge AI device requires balancing all three constraints.

## B.1.1 Constraint Triangle Overview

## B.1.1.1 Performance (Compute Capability)

Performance represents the computational capability of the Edge AI device. Higher computational performance enables faster machine learning inference, lower response latency, and support for more complex AI models.

For FreightBridge, sufficient computational capability is essential to classify refrigeration anomalies within the required 90-second Service Level Agreement (SLA).

## B.1.1.2 Power Consumption

Since the Edge AI device operates inside refrigerated trucks, power consumption must remain below the available onboard power budget.

FreightBridge specifies a maximum allowable power consumption of 10 W to prevent excessive battery drain and maintain continuous operation during transportation.

## B.1.1.3 Unit Cost

The cost of the Edge AI hardware directly affects fleet-wide deployment expenses.


Although high-performance hardware improves computational capability, excessive hardware cost significantly increases the total investment required for pilot and large-scale deployment.

Therefore, hardware selection must balance computational performance with deployment cost.

## B.1.2 Hardware Option 1 – Raspberry Pi 5 (8 GB) with Hailo-8L AI HAT

## B.1.2.1 Hardware Specifications

Device : Raspberry Pi 5 (8 GB) with Hailo-8L AI HAT

Price : ₹15,000

AI Performance : 13 TOPS

Power Consumption : 7.5 W

## B.1.2.2 Advantages

The Raspberry Pi 5 provides several advantages for Edge AI deployment.

- Operates within the 10 W power budget.

- Easily satisfies the 90-second latency requirement.

- Supports Docker container deployment.

- Provides native support for MQTT communication.

- Supports TensorFlow Lite for lightweight AI inference.

- Enables Over-the-Air (OTA) software and model updates.

- Provides excellent scalability for fleet-wide deployment.

## B.1.2.3 Limitations

Although highly suitable, the Raspberry Pi platform has certain limitations.

- Lower computational capability compared with high-end GPU platforms.

- Requires an external AI accelerator (Hailo-8L) for optimal inference performance.

- Less suitable for computationally intensive deep learning models.

## B.1.2.4 Cost Analysis


Pilot Deployment (85 Trucks)

= 85 × ₹15,000

- = ₹12.75 lakh

Full Fleet Deployment (265 Trucks)

= 265 × ₹15,000

- = ₹39.75 lakh

The deployment cost remains affordable while providing sufficient computational capability.

## B.1.2.5 Suitability Assessment

The Raspberry Pi 5 with the Hailo-8L AI accelerator provides an effective balance between computational performance, power efficiency, and deployment cost.

It fully satisfies FreightBridge's operational requirements and is therefore considered the most suitable hardware platform.

## B.1.3 Hardware Option 2 – NVIDIA Jetson Orin Nano Super

## B.1.3.1 Hardware Specifications

Device : NVIDIA Jetson Orin Nano Super

Price : ₹45,000

AI Performance : 67 TOPS

Power Consumption : 15 W

## B.1.3.2 Advantages

- Extremely high AI computational capability.

- Excellent support for deep learning applications.

- Suitable for large computer vision workloads.

- High GPU acceleration.

## B.1.3.3 Limitations


- Exceeds the 10 W power budget.

- Nearly three times more expensive than the Raspberry Pi solution.

- Higher operational power requirements.

- Increased deployment cost for large fleets.

## B.1.3.4 Cost Analysis

Pilot Deployment (85 Trucks)

- = 85 × ₹45,000

- = ₹38.25 lakh

Full Fleet Deployment (265 Trucks)

- = 265 × ₹45,000

- = ₹1.19 crore

The deployment cost is considerably higher than the Raspberry Pi solution.

## B.1.3.5 Suitability Assessment

Although the Jetson Orin Nano Super offers outstanding computational performance, its high cost and power consumption make it unsuitable for FreightBridge's lightweight MLP-based Edge AI application.

Therefore, this hardware option is not recommended.

## B.1.4 Hardware Option 3 – STM32H7 Microcontroller

## B.1.4.1 Hardware Specifications

Device : STM32H7 Microcontroller

Price : ₹3,500

Power Consumption : 0.4 W

## B.1.4.2 Advantages

- Lowest hardware cost.

- Extremely low power consumption.


- Suitable for simple embedded control applications.

- Compact form factor.

## B.1.4.3 Limitations

- Limited RAM capacity.

- Limited onboard storage.

- Difficult TensorFlow Lite deployment.

- Limited Docker support.

- Reduced scalability for future AI applications.

- Insufficient computational resources for real-time fleet analytics.

## B.1.4.4 Cost Analysis

Although the STM32H7 is inexpensive, its computational limitations prevent practical deployment for FreightBridge's AI application.

Consequently, additional hardware would be required, increasing overall system complexity.

## B.1.4.5 Suitability Assessment

The STM32H7 provides excellent energy efficiency but lacks sufficient computational capability for real-time machine learning inference.

Therefore, it is not recommended for fleet-scale deployment.

## B.1.5 Constraint Triangle Discussion

## B.1.5.1 Dominant Constraint

For FreightBridge, the dominant design objective is achieving an optimal balance between Performance and Cost.

Although power consumption remains an important consideration because of the 10 W operating limit, every selected device must satisfy this requirement before computational performance and deployment cost are evaluated.

## B.1.5.2 Comparative Evaluation

Among the evaluated hardware platforms:

- Raspberry Pi 5 provides the best balance between cost, computational performance, and power efficiency.


- NVIDIA Jetson Orin Nano Super provides excessive computational capability that is unnecessary for the proposed lightweight MLP model.

- STM32H7 minimizes cost but lacks sufficient computational resources for reliable Edge AI inference.

## B.1.5.3 Final Decision

Based on the Constraint Triangle analysis, the Raspberry Pi 5 achieves the most balanced compromise among all competing design objectives.

## B.1.6 Recommended Hardware

## B.1.6.1 Selected Device

Recommended Hardware:

Raspberry Pi 5 (8 GB) with Hailo-8L AI HAT

## B.1.6.2 Justification

The Raspberry Pi 5 is recommended because it:

- Meets the 90-second latency requirement.

- Operates below the 10 W power budget.

- Supports Docker containerization.

- Supports TensorFlow Lite deployment.

- Supports MQTT communication.

- Enables Over-the-Air software updates.

- Remains affordable for pilot deployment.

- Easily scales from 85 to 265 refrigerated trucks.

## B.2 Arithmetic Intensity and Roofline Analysis

Arithmetic Intensity and Roofline Analysis are used to evaluate whether the proposed Edge AI workload is limited by computational capability or memory bandwidth.


## B.2.1 Problem Statement

## B.2.1.1 Given Parameters

The following hardware specifications are provided for performance analysis.

Model Computation = 45 MFLOPs

Memory Access = 18 MB

CPU Peak Performance = 16 GFLOPs/s

Memory Bandwidth = 12 GB/s

## B.2.2 Arithmetic Intensity Calculation

## B.2.2.1 Formula

Arithmetic Intensity (AI) = Model Computation ÷ Memory Access

## B.2.2.2 Calculation

AI = 45 MFLOPs ÷ 18 MB

AI = 2.5 FLOPs/Byte

Therefore, the Arithmetic Intensity of the proposed Edge AI model is 2.5 FLOPs/Byte.

## B.2.3 Ridge Point Calculation

## B.2.3.1 Formula

Ridge Point = Peak Compute ÷ Memory Bandwidth

## B.2.3.2 Calculation

Ridge Point = 16 GFLOPs/s ÷ 12 GB/s

Ridge Point = 1.33 FLOPs/Byte

## B.2.4 Roofline Model Interpretation

## B.2.4.1 Workload Classification


Arithmetic Intensity = 2.5 FLOPs/Byte

Ridge Point = 1.33 FLOPs/Byte

Since the Arithmetic Intensity is greater than the Ridge Point (2.5 > 1.33), the workload is classified as Compute-Bound.

This indicates that the computational capability of the processor is the primary limiting factor rather than memory bandwidth.

## B.2.5 Performance Estimation

## B.2.5.1 Maximum Achievable Performance

Performance = Minimum (Peak Compute, Arithmetic Intensity × Memory Bandwidth)

- = Minimum (16, 2.5 × 12)

- = Minimum (16, 30)

- = 16 GFLOPs/s

Hence, the maximum achievable performance is limited by the processor's computational capability rather than memory bandwidth.

## B.2.6 Optimization Recommendations

The following optimization techniques can further improve inference performance and reduce latency.

- INT8 Quantization

- Structured Pruning

- Hailo-8L AI Accelerator Utilization

- Operator Fusion

- Reduced Hidden Layer Dimensions

These optimization techniques reduce computational complexity, improve inference speed, and enhance the overall efficiency of the Edge AI deployment while maintaining acceptable prediction accuracy.

## B.2.7 Summary


The Constraint Triangle analysis identifies the Raspberry Pi 5 (8 GB) with Hailo-8L AI HAT as the most suitable hardware platform for FreightBridge's Edge AI deployment because it provides the best balance between computational performance, power consumption, and deployment cost.

Furthermore, the Roofline analysis demonstrates that the proposed workload is Compute-Bound, indicating that computational capability is the primary performance constraint. The recommended optimization techniques further improve inference efficiency, enabling reliable, scalable, and real-time cold-chain monitoring across the FreightBridge fleet.