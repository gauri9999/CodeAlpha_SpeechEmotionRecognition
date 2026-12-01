import os
import tempfile
from pathlib import Path

import streamlit as st
import numpy as np
import tensorflow as tf

from audio_features import extract_features


# Page Configuration
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)


# Project Directory
BASE_DIR = Path(__file__).resolve().parent


# Load Trained Model
@st.cache_resource
def load_model():

    model_path = BASE_DIR / "speech_emotion_model.keras"
    labels_path = BASE_DIR / "emotion_labels.npy"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    if not labels_path.exists():
        raise FileNotFoundError(
            f"Emotion labels file not found: {labels_path}"
        )

    model = tf.keras.models.load_model(
        str(model_path),
        compile=False
    )

    labels = np.load(
        str(labels_path),
        allow_pickle=True
    )

    return model, labels


# Load Model Safely
try:
    model, emotion_labels = load_model()

except Exception as e:
    st.error("Unable to load the trained emotion recognition model.")
    st.exception(e)
    st.stop()


# Application Interface
st.title("🎙️ Speech Emotion Recognition")

st.write(
    "Upload an audio file and let our Deep Learning "
    "CNN model identify the emotion in your voice."
)

st.divider()


# Audio Upload
uploaded_file = st.file_uploader(
    "Upload your audio file (WAV)",
    type=["wav"]
)


if uploaded_file is not None:

    st.audio(
        uploaded_file,
        format="audio/wav"
    )

    if st.button(
        "Analyze Emotion",
        type="primary"
    ):

        with st.spinner("Analyzing your voice..."):

            temp_path = None

            try:

                # Save Temporary Audio File
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getvalue()
                    )

                    temp_path = temp_file.name


                # Extract Audio Features
                features = extract_features(temp_path)

                if features is None:
                    st.error("Could not process audio.")
                    st.stop()


                # Prepare Input
                features = np.asarray(
                    features,
                    dtype=np.float32
                )

                features = np.expand_dims(
                    features,
                    axis=0
                )

                features = np.expand_dims(
                    features,
                    axis=-1
                )


                # Model Prediction
                predictions = model.predict(
                    features,
                    verbose=0
                )[0]

                predicted_index = np.argmax(predictions)

                predicted_emotion = emotion_labels[
                    predicted_index
                ]

                confidence = float(
                    predictions[predicted_index] * 100
                )


                # Display Result
                st.success("Analysis Completed!")

                st.subheader("Predicted Emotion")

                st.markdown(
                    f"## 🎯 {str(predicted_emotion).upper()}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )


                # Emotion Probability Distribution
                st.subheader(
                    "Emotion Probability Distribution"
                )

                for label, probability in zip(
                    emotion_labels,
                    predictions
                ):

                    percentage = float(
                        probability * 100
                    )

                    st.write(
                        f"**{str(label).capitalize()}**: "
                        f"{percentage:.2f}%"
                    )

                    st.progress(
                        min(max(percentage / 100, 0.0), 1.0)
                    )


            except Exception as e:

                st.error(
                    f"Prediction Error: {str(e)}"
                )


            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# Footer
st.divider()

st.caption(
    "Speech Emotion Recognition | "
    "Deep Learning CNN | RAVDESS Dataset"
)
