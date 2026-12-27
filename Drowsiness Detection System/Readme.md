# 🚗 Drowsiness Detection System

### AI-Powered Driver Drowsiness Monitoring Using Deep Learning and Computer Vision

## 📌 Project Overview

The **Drowsiness Detection System** is an Artificial Intelligence and Computer Vision-based application designed to identify signs of driver fatigue and drowsiness in real time.

The system uses a webcam to capture facial images, detects the driver's face and eyes using Haar Cascade classifiers, and employs a Convolutional Neural Network (CNN) to classify eye-related visual information.

When drowsiness is identified, an audio alarm is triggered to alert the driver.

This project demonstrates the practical application of Deep Learning, Computer Vision, and Python in developing intelligent road-safety solutions.

## 🎯 Objectives

- Develop an AI-powered driver drowsiness detection application.
- Detect facial features and eyes using OpenCV.
- Implement a CNN-based image classification model.
- Monitor driver alertness using a webcam.
- Generate an audio warning when drowsiness is detected.
- Explore AI applications in intelligent transportation and road safety.

## ✨ Key Features

- **Real-Time Face Detection:** Detects the driver's face using Haar Cascade classifiers.
- **Eye Detection:** Identifies eye regions for visual analysis.
- **CNN-Based Classification:** Uses a trained deep learning model for classification.
- **Audio Alert System:** Plays an alarm when drowsiness is detected.
- **Image Capture:** Stores captured images in the history directory.
- **Python-Based Application:** Built using Python and computer vision libraries.

## 🧠 Deep Learning Model

The project uses a Convolutional Neural Network (CNN) for binary image classification.

**Model specifications:**

| Parameter | Configuration |
|---|---|
| Input Image | 24 × 24 pixels |
| Image Format | Grayscale |
| Convolution Layers | 3 |
| Filters | 32, 32, 64 |
| Activation | ReLU |
| Pooling | MaxPooling2D |
| Regularization | Dropout |
| Dense Layer | 128 neurons |
| Output Layer | 2 classes |
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Training Epochs | 15 |

The trained model is stored in HDF5 format (`cnnCat2.h5`).

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Haar Cascade Classifiers

## 📂 Project Structure

```text
Drowsiness Detection System/
│
├── main.pyw
├── model.py
├── alarm.wav
├── R.ico
│
├── models/
│   └── cnnCat2.h5
│
├── haar cascade files/
│   ├── haarcascade_frontalface_alt.xml
│   ├── haarcascade_lefteye_2splits.xml
│   └── haarcascade_righteye_2splits.xml
│
├── history/
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/SARAVANSOWRICHANDRAMOULI/Projects-done-by-me.git
```

### Step 2: Navigate to the project folder

```bash
cd "Projects-done-by-me/Drowsiness Detection System"
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
python main.pyw
```

**Requirements:**
- Python installed on your system.
- A working webcam.
- Required Python dependencies.
- CNN model and Haar Cascade files available in their respective directories.

## 🌍 Real-World Applications

- Driver fatigue monitoring.
- Intelligent transportation systems.
- Automotive safety research.
- AI-based driver assistance solutions.
- Computer vision-based alertness monitoring.

## 🔮 Future Enhancements

- Improve classification accuracy using larger datasets.
- Integrate facial landmark detection.
- Add yawning and head-pose detection.
- Develop a mobile application.
- Explore real-time deployment using edge AI devices.
- Improve performance under different lighting conditions.

## 👨‍💻 Developer

**Saravan Sowri Chandramouli**

AI Educator | AI & Machine Learning Enthusiast | Deep Learning Developer

- **GitHub:** [SARAVANSOWRICHANDRAMOULI](https://github.com/SARAVANSOWRICHANDRAMOULI)
- **Portfolio:** [Personal Portfolio](https://sites.google.com/view/chandramoulisaravansowri/home)
- **LinkedIn:** [Connect on LinkedIn](https://www.linkedin.com/in/ch-saravan-sowri-961b05358/)

## 📜 Disclaimer

This project is developed for educational and research purposes. It is a prototype and should not be used as a replacement for certified automotive safety systems.

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback!