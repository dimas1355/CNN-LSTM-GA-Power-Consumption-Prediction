# Prediksi Konsumsi Daya Listrik Rumah Tangga dengan CNN-LSTM: Replikasi dan Usulan Optimasi Hyperparameter

Tugas Besar **Pembelajaran Mendalam untuk Teknik Elektro** (Paper No. 4), Kelompok 5.

- Dimas Rozi Santoso (NIM 101012300402)
- Arif Zaki Risquloh (NIM 101012300049)
- Dzakwan Farrel Kusuma (NIM 101012300347)

Repositori ini berisi dua notebook:

1. **Replikasi** model CNN-LSTM dari Kim & Cho (2019), *Predicting Residential Energy Consumption using CNN-LSTM Neural Networks*, *Energy*, vol. 182, hlm. 72–81. DOI: [10.1016/j.energy.2019.05.230](https://doi.org/10.1016/j.energy.2019.05.230).
2. **Usulan** pengembangan: optimasi hyperparameter CNN-LSTM dengan *Genetic Algorithm* (GA-CNN-LSTM), sebagai tindak lanjut (*future work*) dari paper tersebut.

## Isi repositori

| Berkas | Isi |
|---|---|
| `replikasi-paper-power-comsumption.ipynb` | Replikasi paper: Gambar 1–8 dan Tabel 2, 4, 5, 6, 7, 8 (14 sel). |
| `usulan-paper-power-comsumption.ipynb` | Sel 1–13 **identik** dengan notebook replikasi, ditambah sel 14: optimasi GA dan perbandingan dengan baseline (Gambar 9, Tabel 9). |
| `README.md` | Dokumen ini. |

> Sesuaikan nama berkas pada tabel di atas dengan nama berkas yang sebenarnya di repositori.

Keluaran yang dihasilkan saat notebook dijalankan (disimpan otomatis):

- `figures/`: `fig1_decomposition.png`, `fig2_var_irf.png`, `fig3_architecture.png`, `fig4_cv_boxplot.png`, `fig5_prediction_comparison.png`, `fig6_multi_resolution.png`, `fig7_kernel_internal.png`, `fig8_cam_features.png`, `fig_training_curve.png`, dan (khusus notebook usulan) `fig9_ga_convergence.png`. Gambar disimpan pada 600 DPI.
- `tables/`: `table2_architecture.csv`, `table4_dataset_stats.csv`, `table_cv_10fold_summary.csv`, `table6_dl_comparison.csv`, `table7_multi_resolution.csv`, `table8_benchmarks.csv`, `fig8_cam_scores.csv`, dan (khusus notebook usulan) `table9_ga_vs_baseline.csv`, `ga_best_hyperparameters.csv`.

Di Kaggle kedua folder ini berada di `/kaggle/working/`.

## Sumber dataset

**Individual Household Electric Power Consumption**, UCI Machine Learning Repository.

- Halaman dataset: <https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption>
- DOI: [10.24432/C58K54](https://doi.org/10.24432/C58K54)
- Pembuat: Georges Hébrail dan Alice Bérard
- Lisensi: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Unduhan langsung: <https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip> (zip ±19,7 MB; berkas `household_power_consumption.txt` ±126,8 MB setelah diekstrak)

Isi: 2.075.259 pengukuran per menit dari satu rumah, Desember 2006 s.d. November 2010, dengan 25.979 baris bernilai hilang (ditandai `?`). Pada notebook, baris hilang dibuang sehingga tersisa 2.049.280 baris (rentang 2006-12-16 17:24:00 s.d. 2010-11-26 21:02:00).

**Catatan:** notebook kami membaca dataset dari salinan di Kaggle, yaitu `eunolayo/power-comsumption` (jalur `/kaggle/input/datasets/eunolayo/power-comsumption/household_power_consumption.txt`). Itu adalah salinan pihak ketiga dari data UCI di atas. Sel 2 memeriksa bahwa jumlah baris (2.075.259) dan jumlah nilai hilang (25.979) sama dengan angka di paper dan di UCI. Dataset **tidak disertakan** di repositori ini; unduh sendiri dari UCI.

## Lingkungan dan versi library

Notebook dijalankan di **Kaggle Notebooks** dengan akselerator **GPU T4 x2**.

| Komponen | Versi | Sumber informasi |
|---|---|---|
| TensorFlow / Keras | **2.21.0** | tercatat di keluaran sel 1 |
| Python | 3.10.0 | metadata notebook (verifikasi dengan `python --version`; metadata tidak selalu sama dengan runtime sebenarnya) |
| GPU | 2 × NVIDIA T4, `MirroredStrategy` (NCCL), presisi `mixed_float16` | keluaran sel 1 |
| NumPy, pandas, Matplotlib, scikit-learn, statsmodels | **tidak tercatat di notebook** | memakai versi bawaan image Kaggle saat dijalankan |

Versi library selain TensorFlow tidak dicetak oleh notebook. Agar hasil dapat direproduksi, jalankan sel berikut di lingkungan Anda lalu catat keluarannya pada tabel di atas (atau simpan sebagai `requirements.txt`):

```python
import sys, numpy, pandas, matplotlib, sklearn, statsmodels, tensorflow as tf
for nama, modul in [("python", sys), ("numpy", numpy), ("pandas", pandas), ("matplotlib", matplotlib),
                    ("scikit-learn", sklearn), ("statsmodels", statsmodels), ("tensorflow", tf)]:
    print(nama, getattr(modul, "__version__", sys.version.split()[0]))
```

`requirements.txt` minimal (hanya TensorFlow yang dikunci karena hanya itu yang tercatat):

```text
tensorflow==2.21.0
numpy
pandas
matplotlib
scikit-learn
statsmodels
```

Notebook tidak berisi perintah `pip install`; semua library di atas sudah tersedia di image Kaggle.

## Cara menjalankan

### Opsi A: Kaggle (yang kami pakai)

1. Buat notebook baru di [kaggle.com](https://www.kaggle.com), lalu **File → Import Notebook** dan pilih `replikasi-paper-power-comsumption.ipynb` (ulangi untuk notebook usulan bila diperlukan).
2. Tambahkan dataset lewat **Add Input**: cari `power-comsumption` (pemilik `eunolayo`), atau unggah sendiri `household_power_consumption.txt` dari UCI sebagai dataset Kaggle. Sel 2 mencari berkas `*household_power_consumption*.txt` di `/kaggle/input` secara otomatis.
3. Atur **Settings → Accelerator → GPU T4 x2** (P100 juga mungkin bisa, tetapi belum kami uji).
4. Jalankan semua sel (**Run All**). Gambar dan tabel muncul di `/kaggle/working/figures` dan `/kaggle/working/tables`.

Sebagai gambaran waktu: pada T4 x2, satu epoch model utama (minutely, 1.441 langkah, *batch* 1.024) memakan ±133–143 detik. Waktu total seluruh notebook tidak kami catat.

### Opsi B: Google Colab atau komputer lokal (belum kami uji)

Ubah dua hal saja:

1. Sel 1, jalur keluaran:
   ```python
   FIG_DIR = "./figures"
   TBL_DIR = "./tables"
   ```
2. Sel 2, ganti blok pencarian `glob` (dari `matches = ...` sampai `DATA_PATH = matches[0]`) dengan:
   ```python
   DATA_PATH = "household_power_consumption.txt"  # letakkan berkas hasil unduhan UCI di folder yang sama
   ```

Pastikan TensorFlow 2.21.0 terpasang dan sebaiknya ada GPU. Tanpa GPU, pelatihan pada 1,47 juta window per epoch akan sangat lambat. Dengan satu GPU, *batch* otomatis menjadi 512 (`512 × jumlah GPU`).

## Ringkasan protokol eksperimen

**Data dan pembagian**

- Fitur masukan (10): `Sub_metering_3`, `Sub_metering_2`, `Sub_metering_1`, `Global_intensity`, `Voltage`, `Global_reactive_power`, `Global_active_power`, `Time` (jam), `Date` (hari dalam bulan), `Month`. Target: `Global_active_power` (kW).
- Jendela masukan 60 langkah → keluaran 60 langkah berikutnya, `stride = 1` untuk semua resolusi (menit, jam, hari, minggu). Resolusi jam/hari/minggu dibentuk dengan rata-rata (`resample().mean()`).
- Normalisasi `MinMaxScaler` yang dilatih hanya pada data latih.
- Resolusi menit: pembagian **kronologis** 72% latih / 8% validasi / 20% uji, yaitu 1.475.362 / 163.824 / 409.737 window.
- Resolusi jam/hari/minggu: 80% window pertama untuk latih dan 20% terakhir untuk uji (jam 27.239/6.810; hari 1.051/263; minggu 70/18). Validasi diambil 10% dari data latih (`validation_split=0.1`).
- *Streaming* `tf.data` (`timeseries_dataset_from_array`) memotong jendela per *batch*, sehingga RAM yang dipakai hanya ±90 MB.

**Model replikasi (Tabel 2 paper, 192.988 parameter; diverifikasi di sel 5)**

`Conv2D(64, (2,1), ReLU)` → `MaxPool(2,1)` → `Conv2D(64, (2,1), ReLU)` → `MaxPool(2,1)` → `TimeDistributed(Flatten)` → `LSTM(64)` → `Dense(32)` → `Dense(60)`.
Optimizer Adam (lr 1e-3), loss MSE, maksimum 20 epoch, `EarlyStopping` (patience 4, bobot terbaik dipulihkan) dan `ReduceLROnPlateau` (faktor 0,5, patience 2, lr minimum 1e-5).

**Pembanding di notebook replikasi**: Linear Regression, Decision Tree, Random Forest, MLP (validasi silang 10-lipat pada maksimum 15.000 window), serta LSTM, GRU, Bi-LSTM, dan Attention-LSTM (Tabel 6).

**Usulan: Genetic Algorithm (sel 14 notebook usulan)**

- Ruang pencarian: `conv1_filters` dan `conv2_filters` ∈ {32, 64, 96, 128}; `lstm_units` ∈ {32, 64, 96, 128}; `dense_units` ∈ {16, 32, 64}; `dropout` ∈ {0,0; 0,1; 0,2}; `lr` ∈ {5e-4, 1e-3, 2e-3}.
- Populasi 6, 4 generasi, elitisme (2 terbaik), *crossover* seragam dan mutasi (peluang 0,25) dari 3 induk terbaik. Individu awal pertama adalah konfigurasi paper (64/64/64/32/0,0/1e-3).
- Fitness: MSE validasi terbaik setelah maksimum 5 epoch pada data proxy `stride = 15`.
- Konfigurasi terbaik dilatih ulang pada seluruh data (`stride = 1`) dengan skema pelatihan yang sama seperti replikasi, lalu dibandingkan pada data uji.

## Hasil dari keluaran notebook (satu kali jalan)

Replikasi, data uji, skala kW, dari keluaran sel 11 (CNN-LSTM):

| Resolusi | MSE | RMSE | MAE | MAPE (%) | MSE paper |
|---|---|---|---|---|---|
| Menit | 0,4184 | 0,6469 | 0,4110 | 63,53 | 0,3738 |
| Jam | 0,4001 | 0,6326 | 0,4680 | 65,60 | 0,3549 |
| Hari | 0,0765 | 0,2766 | 0,2161 | 25,21 | 0,1037 |
| Minggu | 0,0492 | 0,2218 | 0,1713 | 19,35 | 0,0952 |

Usulan GA-CNN-LSTM dibandingkan dengan baseline, resolusi menit (sel 14):

| Model | Parameter | MSE | RMSE | MAE | MAPE (%) |
|---|---|---|---|---|---|
| CNN-LSTM baseline (Tabel 2) | 192.988 | 0,4184 | 0,6469 | 0,4110 | 63,53 |
| GA-CNN-LSTM (usulan) | 550.556 | 0,4091 | 0,6396 | 0,4092 | 64,72 |

Hyperparameter terbaik hasil GA: `conv1_filters=64`, `conv2_filters=128`, `lstm_units=96`, `dense_units=32`, `dropout=0,0`, `lr=1e-3`.

**Catatan penting:** setiap angka di atas berasal dari **satu kali pelatihan**. Notebook tidak mengatur *seed* TensorFlow dan hanya `random`/`numpy` yang di-*seed* (42), sehingga hasil Anda dapat sedikit berbeda dan selisih sekecil 2% (MSE 0,4184 vs 0,4091) belum tentu melebihi variasi antar-*run*. MAPE usulan bahkan sedikit lebih buruk daripada baseline.

## Referensi

1. T.-Y. Kim dan S.-B. Cho, "Predicting residential energy consumption using CNN-LSTM neural networks," *Energy*, vol. 182, hlm. 72–81, 2019. doi:10.1016/j.energy.2019.05.230
2. G. Hébrail dan A. Bérard, "Individual Household Electric Power Consumption," UCI Machine Learning Repository. doi:10.24432/C58K54

## Lisensi

Kode: tentukan lisensi repositori (misalnya MIT) dan tambahkan berkas `LICENSE`. Dataset: CC BY 4.0 (Hébrail & Bérard, UCI), wajib mencantumkan atribusi.
