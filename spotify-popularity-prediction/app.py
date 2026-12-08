"""

Menjalankan: streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Folder tempat app.py berada, supaya file selalu ditemukan
FOLDER = Path(__file__).parent

model = joblib.load(FOLDER / "models" / "model.pkl")
genre_list = sorted(pd.read_csv(FOLDER / "data" / "processed" / "spotify_clean.csv")["track_genre"].unique())

st.title("🎵 Prediksi Lagu Populer Spotify")
st.write("Atur ciri-ciri lagu, lalu lihat apakah lagu itu berpeluang populer.")

genre = st.selectbox("Genre", genre_list, index=genre_list.index("pop"))
danceability = st.slider("Danceability (enak untuk joget)", 0.0, 1.0, 0.7)
energy = st.slider("Energy (bertenaga)", 0.0, 1.0, 0.7)
valence = st.slider("Valence (keceriaan)", 0.0, 1.0, 0.5)
acousticness = st.slider("Acousticness (akustik)", 0.0, 1.0, 0.2)
speechiness = st.slider("Speechiness (bagian bicara/rap)", 0.0, 1.0, 0.05)
instrumentalness = st.slider("Instrumentalness (tanpa vokal)", 0.0, 1.0, 0.0)
liveness = st.slider("Liveness (kesan live)", 0.0, 1.0, 0.1)
loudness = st.slider("Loudness (dB)", -40.0, 0.0, -6.0)
tempo = st.slider("Tempo (BPM)", 50.0, 220.0, 120.0)
duration_min = st.slider("Durasi (menit)", 1.0, 8.0, 3.5)
explicit = st.checkbox("Lirik eksplisit")

if st.button("Prediksi"):
    data = pd.DataFrame([{
        "danceability": danceability, "energy": energy, "loudness": loudness,
        "speechiness": speechiness, "acousticness": acousticness,
        "instrumentalness": instrumentalness, "liveness": liveness,
        "valence": valence, "tempo": tempo, "duration_min": duration_min,
        "explicit": int(explicit), "key": 5, "mode": 1, "time_signature": 4,
        "track_genre": genre,
    }])
    peluang = model.predict_proba(data)[0][1]
    if peluang >= 0.5:
        st.success(f"Lagu ini berpeluang POPULER ({peluang:.0%}) 🎉")
    else:
        st.warning(f"Lagu ini kurang berpeluang populer ({peluang:.0%})")
