import joblib
import tempfile
import numpy as np
import io
import librosa
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from tensorflow.keras.models import load_model
# --- NEW --- Import the new main analysis function
from api.audio_processing import extract_features_ml, create_spectrogram_dl, get_dynamic_bpm_analysis

# Initialize FastAPI app
app = FastAPI(title="BPM Prediction API")

# --- Load Models at Startup (No changes here) ---
ml_model = joblib.load('models/best_model.pkl')
dl_model = load_model('models/cnn_rnn_bpm_final.keras')
dl_label_scaler = joblib.load('models/dl_label_scaler.pkl')

@app.get("/", tags=["Root"])
def home():
    return {"message": "Welcome to the BPM Prediction API. We now have an /analyze endpoint!"}


# --- NEW ---
# The new endpoint for our dynamic tempo analysis feature.
@app.post("/analyze", tags=["Analysis"])
async def analyze_tempo(file: UploadFile = File(...)):
    if not file.content_type.startswith('audio/'):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an audio file.")
        
    try:
        # Read audio file in-memory (more efficient than temp files)
        audio_bytes = await file.read()
        audio_stream = io.BytesIO(audio_bytes)
        y, sr = librosa.load(audio_stream, sr=22050, mono=True)

        # Call the new dynamic analysis function, passing the loaded model
        analysis_result = get_dynamic_bpm_analysis(y, sr, ml_model)
        
        if "error" in analysis_result:
             raise HTTPException(status_code=500, detail=analysis_result["error"])
        
        analysis_result['filename'] = file.filename
        return analysis_result

    except Exception as e:
        print(f"An error occurred during analysis: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing audio file: {str(e)}")


# --- Your original /predict endpoint is untouched ---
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
            scaled_prediction = dl_model.predict(spectrogram_batch)[0][0]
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
