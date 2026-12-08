"""
LANGKAH 2: Membangun dan menguji model
Menjalankan: python src/train_model.py
Hasil: models/model.pkl dan models/hasil_evaluasi.txt
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FITUR_ANGKA = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_min",
    "explicit", "key", "mode", "time_signature",
]
FITUR_TEKS = ["track_genre"]

# 1. Baca data bersih
df = pd.read_csv("data/processed/spotify_clean.csv")
X = df[FITUR_ANGKA + FITUR_TEKS]   # ciri-ciri lagu (soal)
y = df["is_popular"]                # jawaban: populer atau tidak

# 2. Bagi data: 80% untuk latihan, 20% untuk ujian
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Siapkan data: angka diseragamkan skalanya, genre diubah jadi angka
persiapan = ColumnTransformer([
    ("angka", StandardScaler(), FITUR_ANGKA),
    ("genre", OneHotEncoder(handle_unknown="ignore"), FITUR_TEKS),
])

# 4. Dua model yang akan dibandingkan
kandidat = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=20, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1,
    ),
}

laporan = []
terbaik_nama, terbaik_model, terbaik_f1 = None, None, -1

for nama, algoritma in kandidat.items():
    model = Pipeline([("persiapan", persiapan), ("model", algoritma)])
    model.fit(X_train, y_train)            # model belajar
    prediksi = model.predict(X_test)       # model mengerjakan ujian

    akurasi = accuracy_score(y_test, prediksi)
    f1 = f1_score(y_test, prediksi)
    teks = (f"=== {nama} ===\nAkurasi: {akurasi:.3f} | F1-score (populer): {f1:.3f}\n"
            + classification_report(y_test, prediksi,
                                    target_names=["Tidak populer", "Populer"]))
    print(teks)
    laporan.append(teks)

    if f1 > terbaik_f1:
        terbaik_nama, terbaik_model, terbaik_f1 = nama, model, f1

# 5. Simpan model terbaik
joblib.dump(terbaik_model, "models/model.pkl", compress=3)
laporan.append(f"Model terbaik: {terbaik_nama} (F1 = {terbaik_f1:.3f})")
with open("models/hasil_evaluasi.txt", "w") as f:
    f.write("\n".join(laporan))

print(f"Model terbaik: {terbaik_nama}, tersimpan di models/model.pkl")
