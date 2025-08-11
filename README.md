# 👨‍💻 Real-Time Face Recognition System

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg)](https://www.tensorflow.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F89939.svg)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Identify individuals in real-time video streams using deep learning and classical machine learning** 🚀

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Live Demo](#-live-demo)
- [Core Features](#-core-features)
- [Getting Started](#-getting-started)
- [Technologies](#-technologies)
- [Contributing](#-contributing)

---

## 🎯 Overview

**Real-Time Face Recognition System** is a robust solution for identifying individuals in real-time video streams. The system combines deep learning for feature extraction and classical machine learning for classification, ensuring efficient and accurate recognition.

The pipeline includes:
- **Face Detection**: Using MTCNN to detect and extract faces.
- **Feature Extraction**: Generating embeddings with a pre-trained MobileNetV2 model.
- **Classification**: Training an SVM classifier on these embeddings for recognition.

### ✨ Key Highlights
- 👤 **Accurate Face Detection** using Multi-task Cascaded Convolutional Networks (MTCNN)
- 🧠 **Deep Learning Embeddings** via MobileNetV2 for robust feature extraction
- 📈 **High-Performance Classification** with Support Vector Machine (SVM)
- 📹 **Real-time Webcam Integration** using OpenCV
- 📊 **Confidence Scoring** to distinguish known individuals from "Unknown" faces
- 🎨 **Intuitive Visual Feedback** with color-coded bounding boxes and labels

---

## 🖥️ Live Demo

<div align="center">
  <img src="assets/demo-1.png" alt="Real-Time Implementation & Features" width="80%"/>
  <br/>
  <sub><strong>📊 Real-Time Implementation & Features:</strong> Showcases live processing capabilities, recognition features, and performance metrics including confidence score display, visual indicators, and multi-face handling capability.</sub>
  <br/><br/>
  <img src="assets/demo-2.png" alt="Test Cases" width="80%"/>
  <br/>
  <sub><strong>📸 Test Cases:</strong> Highlights the system's ability to identify individuals with confidence percentages and handle multiple faces in real-time.</sub>
</div>

---

## 🚀 Core Features

### 🔍 **Detection & Recognition Engine**
- **Live Face Detection**: Employs MTCNN to accurately locate and crop multiple faces from each frame.
- **Feature Extraction**: Uses the MobileNetV2 deep learning model to convert each face into a 1280-dimension feature vector (embedding).
- **SVM Classification**: A linear Support Vector Machine (SVM) classifies the embeddings to predict the person's identity.
- **Confidence Threshold**: Utilizes a 45% confidence threshold to minimize false positives and reliably label unknown individuals.

### 🖥️ **Real-Time Interface**
- **Live Webcam Feed**: Processes video streams directly from a webcam using OpenCV.
- **Visual Feedback**: Displays bounding boxes and labels for recognized faces in real-time.

---

## 🛠️ Getting Started

### 📋 Prerequisites
- **Python** (3.9 or higher)
- **TensorFlow** (2.x)
- **Scikit-learn** (1.x)
- **OpenCV** (4.x)

### ⚡ Quick Start

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd mobilenet-face-recognition
   ```

2. **Organize your dataset**
   ```
   ├── data/
   │   ├── person_1_name/
   │   │   ├── image1.jpg
   │   │   └── image2.png
   │   └── person_2_name/
   │       ├── image3.jpg
   │       └── image4.png
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model**
   ```bash
   python train_facenet.py
   ```

5. **Run the application**
   ```bash
   python realtime_recognition.py
   ```

6. **View the live feed**: The application will open a webcam feed with real-time face recognition.

---

## 🛡️ Technologies

| Technology       | Version | Purpose                          |
|------------------|---------|----------------------------------|
| **Python**       | 3.9+    | Programming language             |
| **TensorFlow**   | 2.x     | Deep learning framework          |
| **Scikit-learn** | 1.x     | Machine learning library         |
| **OpenCV**       | 4.x     | Computer vision library          |

---

## 🤝 Contributing

We welcome contributions! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch** (`git checkout -b feature/amazing-feature`)
3. **Commit your changes** (`git commit -m 'Add amazing feature'`)
4. **Push to the branch** (`git push origin feature/amazing-feature`)
5. **Open a Pull Request**

### 📝 Development Guidelines
- Follow Python best practices
- Maintain code quality with linters
- Write meaningful commit messages
- Test thoroughly before submitting

---

<div align="center">
  <strong>👨‍💻 Accurate • Real-Time • Reliable</strong>
  <br/>
  <em>Built with ❤️ using cutting-edge machine learning and computer vision technologies</em>
</div>

> _For any questions or contributions, feel free to open an issue or pull request!_