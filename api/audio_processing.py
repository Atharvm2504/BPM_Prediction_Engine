import librosa
import numpy as np
import pandas as pd
import joblib

# --- Your models are loaded once when the app starts (No changes here) ---
pca = joblib.load('models/pca_transformer.pkl')
poly = joblib.load('models/poly_transformer.pkl')
selector = joblib.load('models/selector.pkl')
scaler = joblib.load('models/scaler.pkl')
top_features_idx = joblib.load('models/top_features.pkl')

# --- Your original function is untouched, we'll keep it for the old endpoint ---
def extract_features_ml(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=60)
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

# --- NEW ---
# A modified feature extraction function that works with an audio chunk (numpy array)
# instead of a file path. This is much faster for our loop.
def extract_features_from_chunk(y, sr=22050):
    try:
        # The logic is identical to your original function, but uses 'y' directly
        num_original_features = pca.n_features_in_
        placeholder_features = np.zeros((1, num_original_features))
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        for i in range(20):
            if i < placeholder_features.shape[1]:
                placeholder_features[0, i] = np.mean(mfccs[i])
        # The rest of your proven transformation pipeline
        pca_features = pca.transform(placeholder_features)
        pca_cols = [f'PC{i}' for i in range(pca_features.shape[1])]
        pca_df = pd.DataFrame(pca_features, columns=pca_cols)
        features_top = pca_df[top_features_idx]
        features_poly = poly.transform(features_top)
        features_selected = selector.transform(features_poly)
        features_scaled = scaler.transform(features_selected)
        return features_scaled
    except Exception as e:
        print(f"Error during chunk feature extraction: {e}")
        return None

# --- NEW ---
# The function to assign a Smart Tag based on the list of BPMs
def assign_smart_tag(bpm_list):
    if not bpm_list:
        return "N/A"

    std_dev = np.std(bpm_list)
    num_chunks = len(bpm_list)

    # Rule 1: High variation -> Dynamic Peaks
    if std_dev > 15:
        return "Dynamic Peaks (Intervals) 🎢"

    # Rule 2: Low variation -> Consistent Drive
    if std_dev < 5:
        return "Consistent Drive 🚗"

    # Rule 3: Builds up over the whole song
    if num_chunks >= 3:
        start_avg = np.mean(bpm_list[:num_chunks//3])
        end_avg = np.mean(bpm_list[-num_chunks//3:])
        if end_avg > start_avg + 20:
            return "Builds Up crescendo"

    # Rule 4: Sudden jump near the start
    if num_chunks >= 2 and bpm_list[0] < 100 and (bpm_list[1] > bpm_list[0] + 40):
         return "Slow Intro / Fast Chorus 🤫→🎉"

    # Rule 5: Dip in the middle
    avg_bpm = np.mean(bpm_list)
    middle_index = num_chunks // 2
    if num_chunks > 2 and bpm_list[middle_index] < avg_bpm * 0.8:
        return "Energy Drop / Breakdown ⏸️"

    # Fallback tag
    return "Mixed Energy 🎶"

# --- NEW ---
# The main dynamic analysis function that orchestrates everything
def get_dynamic_bpm_analysis(y, sr, ml_model):
    duration = librosa.get_duration(y=y, sr=sr)
    
    # If the song is too short, fall back to a single prediction
    if duration < 30:
        feature_vector = extract_features_from_chunk(y, sr)
        if feature_vector is not None:
            bpm = ml_model.predict(feature_vector)[0]
            return {
                "average_bpm": round(float(bpm), 2),
                "smart_tag": "Short Clip",
                "tempo_flow": [round(float(bpm), 2)]
            }
        else:
            return {"error": "Could not process short clip."}

    # Define chunk size (15s) and hop size (10s step) for overlap
    chunk_duration = 15 
    hop_duration = 10 
    samples_per_chunk = int(chunk_duration * sr)
    hop_samples = int(hop_duration * sr)
    bpm_over_time = []

    # Loop through the audio in chunks
    for i in range(0, len(y) - samples_per_chunk + 1, hop_samples):
        chunk = y[i:i + samples_per_chunk]
        feature_vector = extract_features_from_chunk(chunk, sr)
        
        if feature_vector is not None:
            predicted_bpm = ml_model.predict(feature_vector)[0]
            bpm_over_time.append(predicted_bpm)
    
    if not bpm_over_time:
        return {"error": "Feature extraction failed for all chunks."}

    # Calculate results
    average_bpm = np.mean(bpm_over_time)
    smart_tag = assign_smart_tag(bpm_over_time)
    
    return {
        "average_bpm": round(float(average_bpm), 2),
        "smart_tag": smart_tag,
        "tempo_flow": [round(float(b), 2) for b in bpm_over_time]
    }


# --- DL Spectrogram Creation Pipeline (no changes) ---
def create_spectrogram_dl(audio_path, target_shape=(128, 1293)):
    try:
        y, sr = librosa.load(audio_path, sr=22050, mono=True)
        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=target_shape[0])
        log_mel_spectrogram = librosa.power_to_db(mel_spectrogram, ref=np.max)
        if log_mel_spectrogram.shape[1] < target_shape[1]:
            padding = target_shape[1] - log_mel_spectrogram.shape[1]
            log_mel_spectrogram = np.pad(log_mel_spectrogram, ((0, 0), (0, padding)), mode='constant')
        else:
            log_mel_spectrogram = log_mel_spectrogram[:, :target_shape[1]]
        normalized_spectrogram = (log_mel_spectrogram - np.min(log_mel_spectrogram)) / \
                                 (np.max(log_mel_spectrogram) - np.min(log_mel_spectrogram) + 1e-6)
        final_spectrogram = normalized_spectrogram[..., np.newaxis]
        return final_spectrogram
    except Exception as e:
        print(f"Error during DL spectrogram creation: {e}")
        return None
