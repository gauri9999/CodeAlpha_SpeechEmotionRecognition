# 🎙️ Speech Emotion Recognition Using Deep Learning

## 📌 Project Overview

Speech Emotion Recognition is a Deep Learning project that identifies human emotions from speech audio recordings.

This project uses MFCC (Mel-Frequency Cepstral Coefficients) for speech feature extraction and a Convolutional Neural Network (CNN) to classify emotions.

Users can upload a WAV audio file through an interactive Streamlit web application and receive the predicted emotion along with its confidence score.

## 🎯 CodeAlpha Internship Task 2

**Task:** Emotion Recognition from Speech

**Objective:** Recognize human emotions such as happy, angry, and sad from speech audio.

**Approach:** Apply Deep Learning and Speech Signal Processing techniques.

### Key Requirements Implemented

- Extract MFCC features from speech audio.
- Apply a Deep Learning CNN model.
- Use the RAVDESS speech emotion dataset.
- Predict emotions from uploaded audio recordings.
- Display prediction results through a Streamlit application.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## 📂 Dataset

**RAVDESS – Ryerson Audio-Visual Database of Emotional Speech and Song**

Dataset details:

- 24 professional actors
- 1,440 audio recordings
- WAV audio format
- 8 emotion categories

### Emotion Categories

1. Neutral
2. Calm
3. Happy
4. Sad
5. Angry
6. Fearful
7. Disgust
8. Surprised

Note: The dataset is not included in this GitHub repository.

## 🧠 Model Architecture

A Convolutional Neural Network (CNN) is used for emotion classification.

### CNN Components

- Convolutional Layers
- Batch Normalization
- Max Pooling
- Global Average Pooling
- Dense Layer
- Dropout
- Softmax Output Layer

### Audio Feature Extraction

MFCC (Mel-Frequency Cepstral Coefficients) features are extracted using Librosa to represent important characteristics of speech audio.

## 📊 Model Evaluation

The model is evaluated using:

- Accuracy
- Loss
- Precision
- Recall
- F1-Score
- Confusion Matrix

### Actor-Wise Test Results

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 31.67% |
| Weighted F1-Score | 0.27 |
| Emotion Classes | 8 |

The model uses an actor-independent train, validation, and test split.

*Note: These results represent the evaluation on the held-out RAVDESS test set. Performance may vary on other audio recordings.*

## ✨ Key Features

- Upload WAV audio files.
- Listen to uploaded audio.
- Extract speech features using MFCC.
- Predict emotions using a trained CNN model.
- Display the predicted emotion.
- Show model confidence score.
- Display emotion probability distribution.
- Interactive Streamlit interface.

## 📁 Project Structure

```text
CodeAlpha_SpeechEmotionRecognition/
│
├── app.py
├── audio_features.py
├── train.py
├── requirements.txt
├── README.md
│
├── speech_emotion_model.keras
├── emotion_labels.npy
│
└── models/
    ├── best_speech_emotion_model.keras
    ├── training_accuracy.png
    ├── training_loss.png
    └── confusion_matrix.png
```

## ⚙️ Installation and Setup

### 1. Clone Repository

```bash
git clone https://github.com/gauri9999/CodeAlpha_SpeechEmotionRecognition.git
```

### 2. Navigate to Project Folder

```bash
cd CodeAlpha_SpeechEmotionRecognition
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Application

```bash
streamlit run app.py
```

The application will open in your web browser.

**Note:** The trained model and emotion labels must be present in the project root directory. To retrain the model, place the RAVDESS dataset in `dataset/RAVDESS/` and run `python train.py`.


## 💻 GitHub Repository

https://github.com/gauri9999/CodeAlpha_SpeechEmotionRecognition

## ⚠️ Limitations

- Model performance is limited on the current actor-independent test split.
- Different speaking styles and background noise may affect predictions.
- The model is trained using the RAVDESS dataset.
- Confidence scores are model outputs and should not be interpreted as guaranteed prediction reliability.

## 👩‍💻 Author

**Gauri P. Mahajan**

- GitHub: https://github.com/gauri9999
- LinkedIn: https://www.linkedin.com/in/gauri-mahajan-b17806294/

## 🏢 Internship

Developed as part of the **CodeAlpha Machine Learning Internship**.

---

⭐ If you find this project interesting, feel free to explore the repository!
