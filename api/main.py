import joblib
import tempfile
import numpy as np
from fastapi import FastAPI, UploadFile, File, Query
from tensorflow.keras.models import load_model
from api.audio_processing import extract_features_ml, create_spectrogram_dl

# Initialize FastAPI app
app = FastAPI(title="BPM Prediction API")

# --- Load Models at Startup ---
ml_model = joblib.load('models/best_model.pkl')
dl_model = load_model('models/cnn_rnn_bpm_final.keras')

# ADDED: Load the scaler for the DL model's labels
dl_label_scaler = joblib.load('models/dl_label_scaler.pkl')

@app.get("/", tags=["Root"])
def home():
    return {"message": "Welcome to the BPM Prediction API. Go to /docs for usage."}

@app.post("/predict", tags=["Prediction"])
async def predict_bpm(
    file: UploadFile = File(...),
    model_type: str = Query("ml", enum=["ml", "dl"])
):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        temp_audio.write(await file.read())
        temp_audio_path = temp_audio.name

    prediction = 0.0

    if model_type == "ml":
        feature_array = extract_features_ml(temp_audio_path)
        if feature_array is not None:
            prediction = ml_model.predict(feature_array)[0]
        else:
            return {"error": "Failed to extract ML features."}

    elif model_type == "dl":
        spectrogram = create_spectrogram_dl(temp_audio_path)
        if spectrogram is not None:
            spectrogram_batch = np.expand_dims(spectrogram, axis=0)
            
            # Get the scaled prediction from the model (e.g., 0.36)
            scaled_prediction = dl_model.predict(spectrogram_batch)[0][0]
            
            # ADDED: Inverse transform the prediction to get the actual BPM
            # The scaler expects a 2D array, so we reshape the prediction
            reshaped_pred = np.array([[scaled_prediction]])
            actual_bpm_prediction = dl_label_scaler.inverse_transform(reshaped_pred)[0][0]
            prediction = actual_bpm_prediction
        else:
            return {"error": "Failed to create DL spectrogram."}

    return {
        "filename": file.filename,
        "predicted_bpm": round(float(prediction), 2),
        "model_used": "Best ML Model" if model_type == "ml" else "CNN-RNN (DL)"
    }