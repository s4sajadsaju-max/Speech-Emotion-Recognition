# Speech Emotion Recognition

A Streamlit application that predicts an emotion label from an uploaded WAV
speech recording using an SVM model trained with MFCC features from RAVDESS.

## Project files

- `app.py` — Streamlit application
- `requirements.txt` — Python dependencies
- `svm_model.pkl`, `scaler.pkl`, `encoder.pkl` — trained files exported from
  your Google Colab notebook (not included in this ZIP)

## Setup

1. Install Python 3.10 or 3.11.
2. Copy `svm_model.pkl`, `scaler.pkl`, and `encoder.pkl` from your Colab
   downloads into this folder, beside `app.py`.
3. Open a terminal in this folder and run:

   ```bash
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

   On Windows, if `python` is not recognized, try `py` instead:

   ```powershell
   py -m pip install -r requirements.txt
   py -m streamlit run app.py
   ```

4. Open the local address printed by Streamlit (normally
   `http://localhost:8501`).

## Notes

- The app currently accepts WAV files.
- The app uses the same 40-MFCC mean feature extraction and scaler pipeline
  used for the SVM model in the notebook. Keep preprocessing consistent.
- Only load trusted `.pkl` files that you created yourself.
- Model predictions are estimates and should not be treated as a definitive
  assessment of a speaker's feelings.
- The RAVDESS dataset has its own licence and attribution requirements.
  Review the dataset terms before redistributing data or derived materials.
