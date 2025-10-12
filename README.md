BPM Prediction Engine 🎵

A complete end-to-end machine learning application that predicts the Beats Per Minute (BPM) of a song directly from its audio file. This project explores both a classic, feature-engineered approach and a deep learning approach.

🚀 Live Demo

You can try the live application here: https://bpm-prediction-engine.streamlit.app/

✨ Features
1. Audio Upload: Upload .wav or .mp3 audio files.
2. Dual Model Prediction: Choose between two different models for prediction:

   • A Machine Learning model (Random Forest) trained on handcrafted audio features.
   
   • A Deep Learning model (CNN-RNN) trained on Mel spectrograms.
4. Instant Results: Get the predicted BPM for your track.
5. Audio Visualization: View the audio's waveform and spectrogram after uploading.

📸 Screenshots of BPM Prediction Engine 

<img width="1226" height="869" alt="localhost_8501_ (1)" src="https://github.com/user-attachments/assets/d3506982-b7b0-4b3d-8173-f14830ea4b54" />

<img width="1226" height="869" alt="localhost_8501_" src="https://github.com/user-attachments/assets/7fd04195-9a56-4872-9a44-d4738eaa7ca4" />


🛠️ Tech Stack & Architecture

This project is built using a modern, decoupled architecture.
1. Backend: A robust API built with FastAPI that handles audio processing, feature extraction, and model inference.
2. Frontend: An interactive web application built with Streamlit.
3. Deployment:
   
   • The backend API is containerized with Docker and deployed on Render.

   • The frontend UI is deployed on Streamlit Community Cloud.

4. Core Libraries: scikit-learn, TensorFlow/Keras, librosa, pandas, numpy.

📊 Model Performance

Two primary models were developed and evaluated. The machine learning model trained on a PCA-reduced feature set demonstrated superior performance.

<img width="970" height="189" alt="image" src="https://github.com/user-attachments/assets/2f8684b0-94b0-4606-9d5e-2f9cedaa5695" />


The deployed ML model uses the full feature engineering pipeline including PCA, polynomial features, and scaling for optimal results.

⚙️ Setup and Local Installation

To run this project on your local machine, follow these steps:

1. Clone the repository:

git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)

cd your-repo-name

2. Create and activate a virtual environment:

# Create the environment
python -m venv venv

# Activate it (on Windows Git Bash)
source venv/Scripts/activate

3. Install dependencies:

pip install -r requirements.txt

4. Run the application:
You will need two separate terminals.

In Terminal 1, start the backend API server:

python -m uvicorn api.main:app --reload

In Terminal 2, start the frontend Streamlit app:

streamlit run app/app.py

The application should open in your browser at http://localhost:8501.

🐳 Docker Usage
The backend API is containerized. To build and run it locally with Docker:

1. Build the Docker image:

docker build -t bpm-api .

2. Run the Docker container:

docker run -p 8000:8000 bpm-api

The API will be available at http://localhost:8000.

🔮 Future Work

Based on the project roadmap, future improvements could include:

CI/CD Pipeline: Automate testing and deployment using GitHub Actions.

Monitoring: Implement a monitoring dashboard with Prometheus and Grafana to track API performance and prediction statistics.

Advanced Models: Experiment with more advanced, pre-trained deep learning models like ResNet or EfficientNet on a larger, augmented dataset.

📄 License

This project is licensed under the MIT License.
