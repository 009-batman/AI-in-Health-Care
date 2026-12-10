# AI-in-Health-Care
# Klasifikasi Keluhan Pasien dan Rekomendasi Rujukan Poli

Prototipe sistem **triase digital** yang membaca keluhan pasien (teks bebas), lalu merekomendasikan **poli rujukan** yang sesuai. Proyek ini mencakup seluruh alur kerja *machine learning*: pembersihan data, eksplorasi, pelatihan dan perbandingan model, evaluasi, sampai aplikasi web interaktif berbasis Gradio.

> ⚠️ **Disclaimer:** Data bersifat **sintetis (buatan)** dan belum divalidasi tenaga medis. Aturan gawat darurat di dalam program hanyalah contoh untuk prototipe. Proyek ini **bukan alat diagnosis** dan tidak menggantikan pemeriksaan tenaga medis.

---

## Fitur Utama

- **Pembersihan data kotor**: menghapus duplikat, memperbaiki singkatan/typo (`nyri` → `nyeri`, `btuk` → `batuk`), menyeragamkan format tanggal, jenis kelamin, dan nama poli, serta menangani nilai tidak valid.
- **Perbandingan 3 model**: Logistic Regression, Multinomial Naive Bayes, dan Linear SVM, dengan *5-fold cross-validation* (metrik F1 macro).
- **14 kelas poli**: Anak, Kandungan, Andrologi, Kulit, THT, Umum, Orthopedi, Penyakit Dalam, Saraf, Jantung, Gigi, Mata, Paru, Jiwa.
- **Perawat triase digital** (pengembangan):
  - 🚨 **Alarm IGD** berbasis aturan untuk tanda bahaya (mis. nyeri dada menjalar, tanda stroke, sesak berat, kejang, perdarahan serius, risiko menyakiti diri).
  - ❓ **Pertanyaan lanjutan dinamis** (checkbox gejala) sesuai keluhan yang diketik.
  - 💡 **Alasan keputusan**: kata/frasa yang paling memengaruhi prediksi model.
  - 🔒 **Aturan konsistensi**: poli Kandungan hanya untuk perempuan, Andrologi hanya untuk laki-laki, dan Anak hanya untuk usia < 18 tahun.
  - Jika keyakinan model < 50%, sistem meminta detail tambahan, bukan menebak.
- **Antarmuka Gradio** bertema gelap, lengkap dengan tombol *Flag* untuk menyimpan kasus yang perlu ditinjau ke `flag.csv`.

---

## Struktur Repositori

```
.
├── triase_poli_aestetik.ipynb               # Notebook utama (semua tahap ada di sini)
├── data_keluhan_pasien_kotor_dengan_jiwa.csv # Data mentah (2.033 baris, belum dibersihkan)
├── data_keluhan_pasien_bersih.csv            # Data hasil pembersihan (1.724 baris)
└── README.md
```

> Notebook sudah menanamkan (*embed*) data kotor di dalamnya, sehingga **tidak perlu mengunggah file apa pun** saat dijalankan.

---

## Dataset

Setiap baris mewakili satu kunjungan pasien.

| Kolom | Keterangan |
|---|---|
| `id_pasien` | ID unik pasien (contoh: `PS0001`) |
| `tanggal_kunjungan` | Tanggal kunjungan (`YYYY-MM-DD` pada data bersih) |
| `umur` | Umur dalam tahun |
| `jenis_kelamin` | `L` (laki-laki) atau `P` (perempuan) |
| `keluhan` | Keluhan pasien dalam teks bebas bahasa Indonesia |
| `durasi_hari` | Lama keluhan (hari) |
| `skala_nyeri` | Skala nyeri 1–10 |
| `poli_rujukan` | **Label target**: poli tujuan |

### Masalah pada data kotor yang ditangani

| Masalah | Contoh | Penanganan |
|---|---|---|
| ID duplikat | `id_pasien` berulang | Hapus duplikat |
| Typo & singkatan | `nyri`, `kpala`, `sjk`, `yg` | Kamus normalisasi |
| Format jenis kelamin beragam | `Pria`, `laki`, `wanita`, `p` | Dipetakan ke `L` / `P` |
| Nama poli tidak seragam | `poli jantung`, `JANTUNG` | Distandarkan |
| Format tanggal campuran | `09 Jun 2026`, `23/05/2026` | Diubah ke `YYYY-MM-DD` |
| Nilai di luar rentang | `skala_nyeri` = 15, 99, `parah`; umur tidak valid | Dibuang / diisi median |
| Teks bukan angka | `seminggu`, `3 hari` | Dikonversi ke angka |
| Data tidak lengkap | Tanpa keluhan, label poli, umur, atau jenis kelamin | Baris dibuang |

---

## Metodologi

1. **Pembersihan data** → `data_bersih.csv`
2. **Eksplorasi data**: sebaran jumlah data per poli dan sebaran umur.
3. **Pemodelan**
   - Fitur teks: `TF-IDF` (unigram + bigram) pada kolom `keluhan`
   - Fitur umur: `MinMaxScaler`
   - Fitur jenis kelamin: `OneHotEncoder`
   - Data dibagi 80/20 (`stratify`, `random_state=42`) setelah menghapus keluhan duplikat
   - Model terbaik dipilih berdasarkan skor **F1 macro** hasil cross-validation, lalu disimpan sebagai `model_poli.pkl`
4. **Evaluasi**: *classification report* dan *confusion matrix* pada data uji.
5. **Perawat triase digital**: model Logistic Regression yang dapat dijelaskan, dikombinasikan dengan aturan tanda bahaya, pertanyaan lanjutan, dan filter konsistensi demografi.
6. **Aplikasi web** dengan Gradio.

---

## Cara Menjalankan

### Opsi 1: Google Colab (disarankan)

1. Buka `triase_poli_aestetik.ipynb` di [Google Colab](https://colab.research.google.com/) (atau gunakan tombol *Open in Colab* di GitHub jika sudah dipasang).
2. Pilih menu **Runtime → Run all**.
3. Setelah sel terakhir selesai, tautan aplikasi Gradio akan muncul di bagian bawah notebook.

### Opsi 2: Lokal

```bash
# 1. Clone repositori
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>

# 2. (Opsional) buat virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Pasang dependensi
pip install pandas scikit-learn matplotlib joblib gradio jupyter

# 4. Jalankan notebook
jupyter notebook triase_poli_aestetik.ipynb
```

Lalu jalankan semua sel secara berurutan.

---

## Contoh Penggunaan

| Input keluhan | Umur / JK | Hasil yang diharapkan |
|---|---|---|
| *"nyeri dada menjalar ke lengan, keringat dingin"* | 55 / L | 🚨 **Segera ke IGD**: kemungkinan serangan jantung |
| *"batuk berdahak lama dan sesak"* | 40 / P | Rekomendasi poli beserta keyakinan dan alasan |
| *"anak demam dan batuk"* | 5 / L | Rekomendasi poli, dengan poli Anak diizinkan karena umur < 18 |

Output aplikasi berupa poli yang direkomendasikan, **tingkat keyakinan**, dan **kata kunci alasan** di balik keputusan model.

---

## Teknologi

- Python 3
- pandas, NumPy
- scikit-learn (TF-IDF, Logistic Regression, Naive Bayes, LinearSVC)
- matplotlib
- joblib
- Gradio

---

## Keterbatasan

- Data sintetis, sehingga performa pada kasus nyata belum terbukti.
- Aturan tanda bahaya berbasis *regex* dan tidak mencakup seluruh kondisi gawat darurat.
- Model hanya memahami kosakata yang ada pada data latih; keluhan di luar pola tersebut bisa menghasilkan prediksi tidak yakin.
- Belum divalidasi oleh dokter atau tenaga kesehatan.

## Rencana Pengembangan

- [ ] Validasi aturan triase bersama tenaga medis
- [ ] Uji coba dengan data keluhan nyata (dengan anonimisasi)
- [ ] Penanganan negasi dan konteks kalimat yang lebih baik
- [ ] Deploy ke Hugging Face Spaces

---

## Lisensi

Tentukan lisensi proyek Anda di sini (mis. MIT) dan tambahkan file `LICENSE`.

## Kontributor

Dibuat oleh **<Ayumna, Binar, Desty>**.

