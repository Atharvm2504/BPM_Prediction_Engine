import streamlit as st
import requests
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# --- Page Configuration ---
st.set_page_config(
    page_title="BPM Prediction Engine",
    page_icon="🎵",
    layout="wide"
)

# --- API URL ---
# This should be updated to your deployed Render URL in the final step
API_URL = "https://bpm-prediction-engine.onrender.com/predict"

# --- UI Elements ---
st.title("🎵 BPM Prediction Engine")
st.markdown("Upload an audio file (.wav, .mp3) to predict its tempo (Beats Per Minute). You can choose between a classic Machine Learning model and a Deep Learning model.")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Controls")
    model_choice = st.radio(
        "Choose a Prediction Model:",
        ('Random Forest (ML)', 'CNN-RNN (Deep Learning)'),
        horizontal=True
    )
    uploaded_file = st.file_uploader("Upload your audio file", type=["wav", "mp3", "ogg"])

if uploaded_file is not None:
    with col2:
        st.subheader("Audio Analysis")
        st.audio(uploaded_file, format='audio/wav')

        # Prediction button
        if st.button("Predict BPM"):
            model_param = "ml" if model_choice == 'Random Forest (ML)' else "dl"

            with st.spinner(f"Analyzing with the {model_choice} model... This may take a moment."):
                files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                api_url_with_param = f"{API_URL}?model_type={model_param}"

                try:
                    response = requests.post(api_url_with_param, files=files, timeout=300)
                    
                    if response.status_code == 200:
                        result = response.json()

                        # ADDED: This line helps with debugging by showing the exact API response.
                        st.write("Debug: Data received from API:", result)

                        # ADDED: Check if the expected key exists before trying to access it.
                        if "predicted_bpm" in result:
                            predicted_bpm = result.get("predicted_bpm")
                            model_used = result.get("model_used")
                            st.metric(label=f"Predicted BPM ({model_used})", value=f"{predicted_bpm}")
                            st.success("Prediction successful!")
                        else:
                            st.error(f"API returned a success status, but the 'predicted_bpm' key was not found. Response: {result}")
                    else:
                        st.error(f"Error from API: {response.status_code} - {response.text}")
                except requests.exceptions.RequestException as e:
                    st.error(f"Could not connect to the API. Please ensure the backend is running. Error: {e}")

        st.subheader("Visualizations")
        # To avoid re-reading the file, use the uploaded_file object directly
        y, sr = librosa.load(uploaded_file, sr=None)

        # Waveform Plot
        fig_wave, ax_wave = plt.subplots()
        librosa.display.waveshow(y, sr=sr, ax=ax_wave)
        ax_wave.set_title('Audio Waveform')
        ax_wave.set_xlabel('Time')
        ax_wave.set_ylabel('Amplitude')
        st.pyplot(fig_wave)

        # Spectrogram Plot
        fig_spec, ax_spec = plt.subplots()
        D = librosa.stft(y)
        DB = librosa.amplitude_to_db(np.abs(D), ref=np.max)
        librosa.display.specshow(DB, sr=sr, x_axis='time', y_axis='log', ax=ax_spec)
        ax_spec.set_title('Spectrogram')
        ax_spec.set_xlabel('Time')
        ax_spec.set_ylabel('Frequency (Hz)')
        st.pyplot(fig_spec)