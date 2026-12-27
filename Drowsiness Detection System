# Driver Drowsiness Detection System

## Project Overview

The Driver Drowsiness Detection System is a computer vision-based application designed to monitor a driver's eye movements and identify signs of drowsiness in real time.

The system uses OpenCV for facial and eye detection and a Convolutional Neural Network (CNN) to classify eye states as Open or Closed. When prolonged eye closure is detected, the application triggers an audio alarm to alert the driver.

## Objectives

- Detect the driver's face and eyes using computer vision.
- Classify eye states as Open or Closed using a CNN model.
- Monitor consecutive eye-closure predictions.
- Generate an audio alert when the drowsiness threshold is exceeded.
- Capture and store images of detected drowsiness events for history and review.

## Technologies Used

- Python
- OpenCV
- Convolutional Neural Networks (CNN)
- Keras
- NumPy
- Pygame
- Tkinter

## System Workflow

1. Initialize the webcam and capture live video frames.
2. Convert video frames into grayscale images.
3. Detect facial regions and eyes using Haar Cascade classifiers.
4. Preprocess eye images by resizing them to 24 × 24 pixels and normalizing pixel values.
5. Pass the processed eye images to the trained CNN model.
6. Classify each eye as Open or Closed.
7. Monitor consecutive closed-eye predictions using a counter.
8. Trigger an audio alert when the predefined threshold is exceeded.
9. Save captured event images in the history directory.

## Key Features

- Real-time webcam-based monitoring.
- Face and eye detection.
- CNN-based eye-state classification.
- Audio alert mechanism.
- Automatic image capture during detected drowsiness events.
- Graphical user interface with Start and History options.

## Project Structure

```text
Drowsiness-Detection/
│
├── main.pyw
├── models/
│   └── cnncat2.h5
│
├── haar cascade files/
│   ├── haarcascade_frontalface_alt.xml
│   ├── haarcascade_lefteye_2splits.xml
│   └── haarcascade_righteye_2splits.xml
│
├── history/
│
├── alarm.wav
├── R.ico
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Drowsiness-Detection
```

### 2. Install dependencies

```bash
pip install opencv-python numpy pygame tensorflow
```

### 3. Prepare project resources

Ensure that the trained CNN model, Haar Cascade XML files, audio file and application icon are placed in their respective directories.

Create the `history` directory if it does not already exist.

### 4. Run the application

```bash
python main.pyw
```

Allow webcam access when prompted.

## Applications

- Driver safety monitoring.
- Real-time eye-state monitoring.
- Computer vision-based alert systems.
- Intelligent transportation safety applications.

## Future Enhancements

- Improve detection robustness under varying lighting conditions.
- Incorporate head-pose estimation and facial landmarks.
- Develop more reliable temporal drowsiness detection.
- Add detection confidence and performance evaluation.
- Develop a deployable application with improved monitoring and reporting.

## Author

**Chandramouli Saravan Sowri**

AI/ML Engineering | Computer Vision | Deep Learning

