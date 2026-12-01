import streamlit as st
import numpy as np
import tensorflow as tf
import tempfile
import os

from audio_features import extract_features


# Page Configuration
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)


# Load Model
@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "models/speech_emotion_model.keras"
    )

    labels = np.load(
        "models/emotion_labels.npy"
    )

    return model, labels


model, emotion_labels = load_model()


# Application Title
st.title("🎙️ Speech Emotion Recognition")

st.write(
    "Upload an audio file and let our Deep Learning "
    "model identify the emotion in your voice."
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

    if st.button("Analyze Emotion"):

        with st.spinner("Analyzing your voice..."):

            temp_path = None

            try:

                # Save Uploaded Audio Temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getvalue()
                    )

                    temp_path = temp_file.name


                # Extract MFCC Features
                features = extract_features(
                    temp_path
                )

                if features is None:
                    st.error("Could not process audio.")
                    st.stop()


                # Prepare Input
                features = np.expand_dims(
                    features,
                    axis=0
                )

                features = np.expand_dims(
                    features,
                    axis=-1
                )


                # Predict Emotion
                predictions = model.predict(
                    features,
                    verbose=0
                )[0]


                predicted_index = np.argmax(
                    predictions
                )

                predicted_emotion = emotion_labels[
                    predicted_index
                ]

                confidence = predictions[
                    predicted_index
                ] * 100


                # Display Result
                st.success("Analysis Completed!")

                st.subheader("Predicted Emotion")

                st.markdown(
                    f"## 🎯 {predicted_emotion.upper()}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )


                # All Emotion Probabilities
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
                        f"**{label.capitalize()}**: "
                        f"{percentage:.2f}%"
                    )

                    st.progress(
                        percentage / 100
                    )


            except Exception as e:

                st.error(
                    f"Prediction Error: {str(e)}"
                )

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


st.divider()

st.caption(
    "Speech Emotion Recognition | "
    "Deep Learning CNN | RAVDESS Dataset"
)