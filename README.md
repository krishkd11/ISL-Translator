# 🤟 ISL Translator — Indian Sign Language Recognition System

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange.svg)
![Flask](https://img.shields.io/badge/Flask-3.0.0-lightgrey.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

A full-stack, end-to-end Indian Sign Language (ISL) recognition and translation system. This project bridges the communication gap by utilizing computer vision and deep learning to translate both static and dynamic gestures into spoken language. It features a complete machine learning pipeline—from custom dataset collection and preprocessing to model training and real-time inference via a web-based user interface.

---

## ✨ Key Features

### Core Recognition
* **Real-time Webcam Inference:** Live ISL recognition using MediaPipe hand tracking.
* **Multi-Modal Uploads:** Test predictions via image or video file uploads.
* **Dynamic Sign Recognition:** Captures temporal motion sequences using Bi-LSTM.
* **Static Sign Recognition:** High-accuracy static gesture classification using 1D CNNs and Random Forests.

### Application Layer
* **Sentence Builder:** Automatically concatenates recognized words into logical sequences.
* **Translation & TTS:** Built-in Google Translate support and Web Speech API for text-to-speech feedback.
* **Dynamic/Static Switching:** Seamlessly switch between alphabet, number, and word modes.

### ML Pipeline & Data Management
* **Integrated Dataset Collector:** Built-in UI for automated data capture and video recording.
* **One-Click Pipeline:** Automated Python scripts for extracting landmarks and training all models simultaneously.

---

## 🛠️ Technology Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend API** | Python, Flask | Serves the web application and handles inference requests. |
| **Deep Learning** | TensorFlow / Keras | Bi-LSTM for dynamic sequences; 1D CNN for static features. |
| **Machine Learning** | Scikit-learn | Random Forest classifier for fast static gesture inference. |
| **Computer Vision** | OpenCV, MediaPipe | Image processing and real-time hand landmark extraction. |
| **Frontend** | HTML, CSS, JavaScript | Interactive UI for real-time tracking, testing, and collection. |
| **Integrations** | Googletrans, Web Speech API | Language translation and text-to-speech output. |

---

## 🧠 System Architecture & Models

This system deploys an ensemble of models depending on the temporal nature of the sign being processed.

### 1. Bidirectional LSTM (Dynamic Words)
* **Target:** Dynamic words requiring motion sequences (e.g., "Hello", "Thank You").
* **Why:** Excellent at learning temporal dependencies and motion over time by processing video sequences forward and backward.

### 2. 1D Convolutional Neural Network (Static Signs)
* **Target:** Complex static gestures (Alphabets, Numbers, Static Words).
* **Why:** Superior automated feature extraction, resulting in higher accuracy for similar-looking spatial patterns.

### 3. Random Forest (Static Signs - Fallback)
* **Target:** Alphabets, numbers, and simple static words.
* **Why:** Lightweight, highly interpretable, and offers extremely fast inference.

---

## 📂 Project Structure 

    isl-translator/
    ├── app.py                      # Main Flask application server
    ├── train_all_models.py         # Automated model training script
    ├── build_all_dataset.py        # MediaPipe landmark extraction script
    │
    ├── templates/                  # Frontend UI files
    │   ├── realtime.html           # Live webcam prediction interface
    │   ├── collect.html            # Dataset collection & management UI
    │   └── upload.html             # Image/video testing interface
    │
    ├── models/                     # Generated trained models (.pkl, .keras)
    │
    ├── raw_dataset/                # Raw captured media
    │   ├── alphabet/               # e.g., A/, B/, C/
    │   ├── number/                 # e.g., 0/, 1/, 2/
    │   ├── static_word/            # e.g., Hello/, Yes/
    │   └── word/                   # Video sequences (mp4, avi)
    │
    ├── real_landmark_data/         # Extracted CSVs for static signs
    ├── video_landmark_data/        # Extracted CSV sequences for dynamic signs
    │
    └── requirements.txt            # Python dependencies

---

## 🚀 Installation & Setup

### 1. Clone the Repository

    git clone <your-repository-link>
    cd <project-folder>

### 2. Create a Virtual Environment (Recommended)

    # Windows
    python -m venv venv
    venv\Scripts\activate

    # macOS/Linux
    python3 -m venv venv
    source venv/bin/activate

### 3. Install Dependencies

    pip install -r requirements.txt

*Verify TensorFlow is installed correctly by running:*
    
    python -c "import tensorflow as tf; print(tf.__version__)"

---

## 🏃‍♂️ Running the Application

To run the application using existing models, simply start the backend server:

    python app.py

* **Live App:** http://127.0.0.1:5000
* **Dataset Collector:** http://127.0.0.1:5000/collect
* **Upload Tester:** http://127.0.0.1:5000/upload

---

## 🛠️ Optional: Retraining the Models

If you want to train the models from scratch or add custom signs, follow these steps:

### 1. Add Your Dataset
Create the exact folder structure inside `raw_dataset/` as outlined in the Project Structure above and add your image/video samples.

### 2. Build Landmark Dataset
Extract MediaPipe landmarks and generate CSV sequence data from your raw files:

    python build_all_dataset.py

### 3. Train Models
Train the Random Forest, CNN, and Bi-LSTM models simultaneously. The new models will be saved automatically to the `models/` directory:

    python train_all_models.py

---

## 📊 Dataset Guidelines

Model quality is entirely dependent on dataset quality. Use real-world datasets for reliable prediction if you choose to retrain.

### Recommended Dataset Sizes
* **Alphabets/Numbers/Static Words:** 300 - 500+ images per class.
* **Dynamic Words:** 200+ video sequences per class.

### Collection Rules
* **Static:** Vary backgrounds, lighting, multiple users, and camera angles. Avoid duplicate frames and blur.
* **Dynamic:** Record full gesture motion from start to end. Maintain a stable camera angle with smooth movement. *Bad sequence datasets will result in a useless LSTM model.*

---

## ⚠️ Troubleshooting

| Error | Cause & Fix |
| :--- | :--- |
| `ModuleNotFoundError` | Run `pip install <missing-module>` (e.g., `pip install requests`). |
| `No module named mediapipe` | Run `pip install mediapipe`. |
| **Camera not opening** | Ensure browser permissions are granted. Close other apps using the webcam. Restart the browser if necessary. |
| **Predictions are inaccurate** | Usually caused by a weak, small, or repetitive dataset causing overfitting. Add diverse, real-world samples with different users and lighting. |

---

## 🚧 Technical Assessment & Roadmap

This project features a comprehensive ML pipeline and is technically stronger than many prototypes, but it is currently a **prototype** and not yet production-ready. 

**Current Limitations:**
* Frontend logic (HTML/CSS/JS) is currently monolithic and requires component separation.
* Lack of exception handling in some backend endpoints can obscure debugging.
* Deployed locally only (No Docker or Cloud architecture yet).

**Future Roadmap:**
* **Short-Term:** Implement modular frontend code (React/Vue), add robust error handling, and generate precision/recall evaluation matrices.
* **Medium-Term:** Integrate Transformer models for better temporal sequence understanding and implement grammar correction for the sentence builder.
* **Advanced:** Package as a mobile application, optimize for Edge AI deployment, and implement full NLP contextual sentence translation.