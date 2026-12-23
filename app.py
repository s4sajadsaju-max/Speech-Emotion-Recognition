import io
from pathlib import Path

import joblib
import librosa
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="centered",
)

st.title("🎙️ Speech Emotion Recognition")
st.write(
    "Upload a WAV speech recording to predict the emotion "
    "using the trained Support Vector Machine (SVM) model."
)

MODEL_FILES = ["svm_model.pkl", "scaler.pkl", "encoder.pkl"]

missing_files = [name for name in MODEL_FILES if not Path(name).is_file()]
if missing_files:
    st.error(
        "Model files are missing: "
        + ", ".join(missing_files)
        + ". Copy the three files downloaded from Google Colab "
          "into the same folder as app.py, then restart the app."
    )
    st.stop()

# Load only your own trusted model files.
svm_model = joblib.load("svm_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")

uploaded_file = st.file_uploader(
    "Upload a speech recording",
    type=["wav"],
    help="Use a clear speech recording. The model was trained on RAVDESS speech data.",
)

if uploaded_file is not None:
    audio_bytes = uploaded_file.getvalue()
    st.audio(audio_bytes, format="audio/wav")

    if st.button("Predict emotion", type="primary"):
        try:
            audio, sample_rate = librosa.load(
                io.BytesIO(audio_bytes),
                sr=22050,
                mono=True,
            )

            if audio.size == 0:
                st.error("The uploaded audio appears to be empty.")
                st.stop()

            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sample_rate,
                n_mfcc=40,
            )
            features = np.mean(mfcc.T, axis=0).reshape(1, -1)
            scaled_features = scaler.transform(features)

            prediction = svm_model.predict(scaled_features)
            emotion = encoder.inverse_transform(prediction)[0]

            emotion_icons = {
                "angry": "😠",
                "calm": "😌",
                "disgust": "🤢",
                "fearful": "😨",
                "happy": "😊",
                "neutral": "😐",
                "sad": "😢",
                "surprised": "😲",
            }

            st.success("Prediction completed")
            st.subheader("Predicted emotion")
            st.markdown(
                f"## {emotion_icons.get(emotion, '🎙️')} {emotion.capitalize()}"
            )
            st.caption(
                "This is a model prediction, not a reliable determination "
                "of a person's actual feelings."
            )

        except Exception as error:
            st.error(f"Could not process this audio: {error}")
else:
    st.info("Upload a WAV file to get started.")
