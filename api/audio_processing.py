import librosa
import numpy as np
import pandas as pd
import joblib

# (Code for loading ML transformers remains the same)
pca = joblib.load('models/pca_transformer.pkl')
poly = joblib.load('models/poly_transformer.pkl')
selector = joblib.load('models/selector.pkl')
scaler = joblib.load('models/scaler.pkl')
top_features_idx = joblib.load('models/top_features.pkl')

# --- ML Feature Extraction Pipeline (no changes) ---
def extract_features_ml(audio_path):
    # ... (function code from the previous step) ...
    try:
        y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=60)
        # Placeholder for comprehensive feature extraction
        num_original_features = pca.n_features_in_
        placeholder_features = np.zeros((1, num_original_features))
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        for i in range(20):
            if i < placeholder_features.shape[1]:
                placeholder_features[0, i] = np.mean(mfccs[i])
        pca_features = pca.transform(placeholder_features)
        pca_cols = [f'PC{i}' for i in range(pca_features.shape[1])]
        pca_df = pd.DataFrame(pca_features, columns=pca_cols)
        features_top = pca_df[top_features_idx]
        features_poly = poly.transform(features_top)
        features_selected = selector.transform(features_poly)
        features_scaled = scaler.transform(features_selected)
        return features_scaled
    except Exception as e:
        print(f"Error during ML feature extraction: {e}")
        return None


# --- DL Spectrogram Creation Pipeline ---
# CORRECTED: The target shape's width is now 1293 to match the model
def create_spectrogram_dl(audio_path, target_shape=(128, 1293)):
    """
    Creates a Mel spectrogram, pads/truncates to the correct fixed size (128, 1293),
    and normalizes it for the DL model.
    """
    try:
        y, sr = librosa.load(audio_path, sr=22050, mono=True) # Load full audio for DL

        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=target_shape[0])
        log_mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)

        # Pad or truncate to the target shape
        if log_mel_spectrogram.shape[1] < target_shape[1]:
            padding = target_shape[1] - log_mel_spectrogram.shape[1]
            log_mel_spectrogram = np.pad(log_mel_spectrogram, ((0, 0), (0, padding)), mode='constant')
        else:
            log_mel_spectrogram = log_mel_spectrogram[:, :target_shape[1]]

        # Normalize to [0, 1] range for the model
        normalized_spectrogram = (log_mel_spectrogram - np.min(log_mel_spectrogram)) / \
                                 (np.max(log_mel_spectrogram) - np.min(log_mel_spectrogram) + 1e-6)

        # Add a channel dimension for the CNN
        final_spectrogram = normalized_spectrogram[..., np.newaxis]

        return final_spectrogram

    except Exception as e:
        print(f"Error during DL spectrogram creation: {e}")
        return None