import streamlit as st
import requests
import pandas as pd
import altair as alt

# --- Page Configuration ---
st.set_page_config(
    page_title="BPM Prediction Engine",
    page_icon="🎵",
    layout="wide"
)

# --- API URLs ---
# FOR LOCAL TESTING:
# ANALYZE_API_URL = "http://127.0.0.1:8000/analyze"
# FOR DEPLOYMENT:
ANALYZE_API_URL = "https://bpm-prediction-engine.onrender.com/analyze"

# --- NEW ---
# A dictionary to hold the descriptions for our Smart Tags.
# This makes the code clean and easy to update.
TAG_DESCRIPTIONS = {
    "Consistent Drive 🚗": "This track maintains a steady, unwavering tempo from start to finish. Perfect for running, focusing, or steady-state workouts.",
    "Dynamic Peaks (Intervals) 🎢": "This song has significant changes in energy, with clear high and low-tempo sections. Ideal for High-Intensity Interval Training (HIIT) or dynamic workouts.",
    "Builds Up crescendo": "This track starts at a lower energy level and gradually increases in tempo and intensity, creating a sense of progression. Great for motivational playlists or creating tension in videos.",
    "Slow Intro / Fast Chorus 🤫→🎉": "This song begins with a slow, calm introduction before suddenly jumping to a high-energy chorus. A classic structure used by DJs for exciting transitions.",
    "Energy Drop / Breakdown ⏸️": "This track features a distinct section in the middle where the beat drops out or the tempo slows down significantly, providing a brief rest before building back up.",
    "Mixed Energy 🎶": "This song has moderate tempo variations but doesn't fit a specific dynamic structure like a build-up or interval.",
    "Short Clip": "The audio was too short for a full dynamic analysis, so a single overall BPM was calculated."
}

# --- UI Elements ---
st.title("🎵 BPM Prediction Engine")
st.markdown("""
Upload an audio file to get a deep analysis of its tempo. Our engine provides:
- An **average BPM** for the whole track.
- A **"Smart Tag"** describing the song's energy structure.
- A **"Tempo Flow"** graph showing how the BPM changes over time.
""")

st.subheader("Upload Your Audio File")
uploaded_file = st.file_uploader("Choose a .wav or .mp3 file", type=["wav", "mp3", "ogg"])

if uploaded_file is not None:
    st.audio(uploaded_file, format='audio/wav')

    if st.button("Analyze Tempo Journey", type="primary"):
        with st.spinner("Performing dynamic tempo analysis... This may take a moment."):
            files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
            
            try:
                response = requests.post(ANALYZE_API_URL, files=files, timeout=300)
                
                if response.status_code == 200:
                    results = response.json()
                    st.success("Analysis Complete!")

                    col1, col2 = st.columns(2)
                    col1.metric(label="Average BPM", value=f"{results.get('average_bpm', 0):.2f}")
                    
                    smart_tag = results.get('smart_tag', 'N/A')
                    col2.metric(label="Smart Tag", value=smart_tag)

                    # --- NEW --- Display the description for the specific tag found
                    tag_description = TAG_DESCRIPTIONS.get(smart_tag, "No description available for this tag.")
                    st.info(tag_description, icon="💡")

                    st.subheader("Tempo Flow Graph")
                    
                    tempo_flow_data = results.get('tempo_flow', [])
                    if tempo_flow_data and len(tempo_flow_data) > 1:
                        time_steps = [i * 10 for i in range(len(tempo_flow_data))]
                        df = pd.DataFrame({'Time (seconds)': time_steps, 'BPM': tempo_flow_data})
                        
                        chart = alt.Chart(df).mark_line(
                            point=alt.OverlayMarkDef(color="red", size=50),
                            strokeWidth=3
                        ).encode(
                            x=alt.X('Time (seconds)', axis=alt.Axis(title='Time (s)', labelAngle=0)),
                            y=alt.Y('BPM', scale=alt.Scale(zero=False), axis=alt.Axis(title='Beats Per Minute')),
                            tooltip=['Time (seconds)', 'BPM']
                        ).properties(
                            title="BPM Variation Over Time"
                        ).interactive()
                        
                        st.altair_chart(chart, use_container_width=True)
                    elif tempo_flow_data:
                         st.info("This is a short clip with a single predicted BPM.")
                    else:
                        st.warning("Could not generate a Tempo Flow graph.")

                    # --- NEW --- Add an expandable section for all tag definitions
                    with st.expander("Learn more about what each Smart Tag means"):
                        for tag, desc in TAG_DESCRIPTIONS.items():
                            st.markdown(f"**{tag}:** {desc}")

                else:
                    st.error(f"Error from API: {response.status_code} - {response.text}")

            except requests.exceptions.RequestException as e:
                st.error(f"Could not connect to the API. Please ensure the backend is running. Error: {e}")

