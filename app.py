import streamlit as st
import numpy as np
import tensorflow as tf
import tempfile
import os

from pathlib import Path
from audio_features import extract_features


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered"
)


# ==========================================
# MODEL PATHS
# ==========================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "speech_emotion_model.keras"

LABELS_PATH = BASE_DIR / "models" / "emotion_labels.npy"


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    # Check model file
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    # Check labels file
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Emotion labels file not found: {LABELS_PATH}"
        )

    # Load trained CNN model
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    # Load emotion labels
    labels = np.load(
        str(LABELS_PATH),
        allow_pickle=True
    )

    return model, labels


# ==========================================
# MODEL INITIALIZATION
# ==========================================

try:

    model, emotion_labels = load_model()

except Exception as e:

    st.error("Unable to load the trained emotion recognition model.")

    st.exception(e)

    st.stop()


# ==========================================
# APPLICATION TITLE
# ==========================================

st.title("🎙️ Speech Emotion Recognition")

st.write(
    "Upload an audio file and let our Deep Learning "
    "model identify the emotion in your voice."
)

st.info(
    "This application uses a CNN model trained "
    "on the RAVDESS speech emotion dataset."
)

st.divider()


# ==========================================
# AUDIO UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your audio file (WAV)",
    type=["wav"]
)


if uploaded_file is not None:

    # Play uploaded audio
    st.audio(
        uploaded_file,
        format="audio/wav"
    )

    if st.button("Analyze Emotion", type="primary"):

        temp_path = None

        with st.spinner("Analyzing your voice..."):

            try:

                # Save uploaded audio temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getvalue()
                    )

                    temp_path = temp_file.name


                # ==================================
                # FEATURE EXTRACTION
                # ==================================

                features = extract_features(temp_path)

                if features is None:

                    st.error(
                        "Could not extract features from audio."
                    )

                    st.stop()


                # ==================================
                # PREPARE MODEL INPUT
                # ==================================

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


                # ==================================
                # PREDICTION
                # ==================================

                predictions = model.predict(
                    features,
                    verbose=0
                )[0]


                # Find predicted emotion
                predicted_index = int(
                    np.argmax(predictions)
                )

                predicted_emotion = str(
                    emotion_labels[predicted_index]
                )


                confidence = float(
                    predictions[predicted_index] * 100
                )


                # ==================================
                # DISPLAY RESULT
                # ==================================

                st.success("Analysis Completed!")

                st.subheader("Predicted Emotion")

                st.markdown(
                    f"## 🎯 {predicted_emotion.upper()}"
                )

                st.metric(
                    label="Model Confidence",
                    value=f"{confidence:.2f}%"
                )


                # ==================================
                # EMOTION PROBABILITY DISTRIBUTION
                # ==================================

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
                    "An error occurred while analyzing the audio."
                )

                st.exception(e)


            finally:

                # Remove temporary audio file
                if temp_path and os.path.exists(temp_path):

                    os.remove(temp_path)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Speech Emotion Recognition | "
    "Deep Learning CNN | RAVDESS Dataset"
)
