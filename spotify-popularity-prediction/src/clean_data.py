"""
LANGKAH 1: Membersihkan data
Menjalankan: python src/clean_data.py
Hasil: data/processed/spotify_clean.csv
"""
import pandas as pd

RAW_PATH = "data/raw/spotify-tracks-dataset.csv"
CLEAN_PATH = "data/processed/spotify_clean.csv"
BATAS_POPULER = 50  # lagu dengan skor popularitas >= 50 dianggap "populer"

# 1. Baca data mentah
df = pd.read_csv(RAW_PATH)
print(f"Data awal: {df.shape[0]} baris, {df.shape[1]} kolom")

# 2. Buang kolom nomor urut yang tidak berguna (sisa dari file asli)
df = df.drop(columns=["Unnamed: 0.1", "Unnamed: 0"], errors="ignore")

# 3. Buang baris yang datanya kosong
df = df.dropna()

# 4. Buang lagu yang muncul lebih dari sekali (lagu yang sama bisa tercatat di beberapa genre)
df = df.drop_duplicates(subset="track_id", keep="first")

# 5. Ubah durasi dari milidetik ke menit supaya mudah dibaca
df["duration_min"] = df["duration_ms"] / 60000

# 6. Ubah kolom True/False menjadi angka 1/0
df["explicit"] = df["explicit"].astype(int)

# 7. Buat label target: 1 = populer, 0 = tidak populer
df["is_popular"] = (df["popularity"] >= BATAS_POPULER).astype(int)

# 8. Simpan hanya kolom yang dipakai model
kolom_dipakai = [
    "track_name", "artists", "track_genre",
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_min",
    "explicit", "key", "mode", "time_signature",
    "popularity", "is_popular",
]
df = df[kolom_dipakai]
df.to_csv(CLEAN_PATH, index=False)

print(f"Data bersih: {df.shape[0]} baris")
print(f"Persentase lagu populer: {df['is_popular'].mean():.1%}")
print(f"Tersimpan di {CLEAN_PATH}")
