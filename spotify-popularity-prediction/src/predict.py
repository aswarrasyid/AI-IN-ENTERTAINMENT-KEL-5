"""
LANGKAH 3: Menjalankan model untuk lagu baru
Menjalankan: python src/predict.py
Silakan ubah angka-angka di bawah untuk mencoba lagu lain.
"""
import joblib
import pandas as pd

model = joblib.load("models/model.pkl")

lagu_baru = {
    "danceability": 0.75,      # 0-1: seberapa enak untuk joget
    "energy": 0.80,            # 0-1: seberapa bertenaga
    "loudness": -5.0,          # desibel, biasanya -60 sampai 0
    "speechiness": 0.05,       # 0-1: seberapa banyak bagian bicara/rap
    "acousticness": 0.10,      # 0-1: seberapa akustik
    "instrumentalness": 0.0,   # 0-1: seberapa tanpa vokal
    "liveness": 0.12,          # 0-1: kesan rekaman konser
    "valence": 0.60,           # 0-1: seberapa ceria
    "tempo": 120.0,            # ketukan per menit (BPM)
    "duration_min": 3.3,       # durasi dalam menit
    "explicit": 0,             # 1 jika ada lirik kasar
    "key": 5,                  # nada dasar 0-11
    "mode": 1,                 # 1 = mayor, 0 = minor
    "time_signature": 4,       # birama
    "track_genre": "pop",      # genre (contoh: pop, k-pop, rock, indie, jazz)
}

data = pd.DataFrame([lagu_baru])
hasil = model.predict(data)[0]
peluang = model.predict_proba(data)[0][1]

print("Hasil prediksi:", "POPULER 🎉" if hasil == 1 else "KURANG POPULER")
print(f"Peluang populer: {peluang:.0%}")
