# 🎵 Prediksi Lagu Populer Spotify

Proyek machine learning bertema **AI in Entertainment**. Model ini menebak apakah sebuah lagu berpeluang **populer** di Spotify berdasarkan ciri-ciri audionya, seperti _danceability_, _energy_, tempo, dan genre.

## Tujuan

Membantu musisi atau label musik memperkirakan peluang sebuah lagu menjadi populer sebelum dirilis.

## Dataset

- Sumber: Spotify Tracks Dataset (Kaggle), file `data/raw/spotify-tracks-dataset.csv`
- Ukuran awal: 114.000 lagu, 22 kolom
- Target: kolom `popularity` (skor 0–100) diubah menjadi label **populer (1)** jika skornya ≥ 50, dan **tidak populer (0)** jika di bawahnya.

## Struktur Folder

```
├── data/
│   ├── raw/                 # data mentah dari Kaggle
│   └── processed/           # data hasil pembersihan
├── models/
│   ├── model.pkl            # model terbaik yang sudah dilatih
│   └── hasil_evaluasi.txt   # hasil pengujian model
├── notebooks/               # tempat eksplorasi data (opsional)
├── src/
│   ├── clean_data.py        # 1. membersihkan data
│   ├── train_model.py       # 2. melatih dan menguji model
│   └── predict.py           # 3. memprediksi lagu baru
├── app.py                   # tampilan web (Streamlit)
├── requirements.txt         # daftar library
└── README.md
```

## Proses Pembersihan Data (`src/clean_data.py`)

1. Menghapus kolom nomor urut yang tidak berguna (`Unnamed: 0`, `Unnamed: 0.1`).
2. Menghapus baris yang memiliki data kosong.
3. Menghapus lagu duplikat berdasarkan `track_id` (lagu yang sama tercatat di beberapa genre), sekitar 24 ribu baris.
4. Mengubah durasi dari milidetik ke menit.
5. Mengubah kolom `explicit` dari True/False menjadi 1/0.
6. Membuat label target `is_popular`.

Hasil: **89.740 lagu**, dengan sekitar **23,6%** di antaranya tergolong populer.

## Pembangunan dan Pengujian Model (`src/train_model.py`)

- Data dibagi **80% untuk latihan** dan **20% untuk pengujian**.
- Fitur angka diseragamkan skalanya (StandardScaler), sedangkan genre diubah menjadi angka (One-Hot Encoding).
- Karena jumlah lagu populer jauh lebih sedikit, model memakai `class_weight="balanced"` supaya tidak hanya menebak "tidak populer".
- Dua model dibandingkan:

| Model                   | Akurasi   | F1-score (kelas populer) |
| ----------------------- | --------- | ------------------------ |
| **Logistic Regression** | **0.732** | **0.582**                |
| Random Forest           | 0.717     | 0.563                    |

Model terbaik dipilih berdasarkan **F1-score** kelas populer, karena akurasi saja bisa menyesatkan pada data yang tidak seimbang. Model terbaik adalah **Logistic Regression**, yang mampu menemukan sekitar 79% lagu populer pada data uji.

## Cara Menjalankan

```bash
# 1. Instal library
pip install -r requirements.txt

# 2. Bersihkan data
python src/clean_data.py

# 3. Latih dan uji model
python src/train_model.py

# 4. Coba prediksi lagu baru (ubah angkanya di dalam file)
python src/predict.py

# 5. (Opsional) Jalankan tampilan web
streamlit run app.py
```

Semua perintah dijalankan dari folder utama proyek.

## Keterbatasan

Popularitas lagu juga sangat dipengaruhi hal yang tidak ada di dataset, seperti ketenaran artis, promosi, dan tren media sosial. Karena itu, model ini hanya memberi perkiraan berdasarkan ciri audio dan genre.

## Kolaborasi

| Anggota                    | Tugas                          | Branch                |
| -------------------------- | ------------------------------ | --------------------- |
| Aswar Rasyid Muzafar       | Repositori dan dataset         | `tambah-dataset`      |
| Al Ghifari Fahmi Nuur Alim | Pembersihan data               | `bersihkan-data`      |
| Aswar Rasyid Muzafar       | Model dan evaluasi             | `bangun-model`        |
| Al Ghifari Fahmi Nuur Alim | Prediksi, aplikasi, dan README | `prediksi-dan-readme` |
