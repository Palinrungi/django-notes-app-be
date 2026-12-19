# Laporan Proyek Machine Learning - [Nama Anda]

## Domain Proyek

Konsumsi listrik rumah tangga merupakan salah satu komponen utama dalam total beban energi nasional. Fluktuasi permintaan daya listrik yang dipengaruhi oleh pola aktivitas harian, hari kerja dibandingkan akhir pekan, serta perubahan musim sering kali menyulitkan pengelolaan beban (*load management*) dan perencanaan biaya energi. Bagi konsumen, ketidaktahuan terhadap pola pemakaian dapat menyebabkan pemborosan dan lonjakan tagihan listrik; sementara bagi penyedia energi, ketidakakuratan estimasi beban meningkatkan risiko ketidakseimbangan pasokan dan permintaan [1].

Dengan tersedianya data pengukuran *smart meter* beresolusi tinggi, pendekatan *predictive analytics* berbasis *machine learning* dapat dimanfaatkan untuk memprediksi konsumsi daya aktif listrik pada periode berikutnya secara otomatis. Permasalahan ini diselesaikan dengan mengolah data historis deret waktu (*time series*) konsumsi listrik menjadi fitur-fitur informatif—seperti pola waktu siklikal, *lag* konsumsi sebelumnya, dan statistik bergerak (*rolling statistics*)—lalu melatih beberapa algoritma regresi untuk memperoleh model dengan tingkat kesalahan prediksi terendah [2].

### Referensi
[1] G. Hebrail and A. Berard, "Individual Household Electric Power Consumption," *UCI Machine Learning Repository*, 2012. [Online]. Available: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

[2] R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. Melbourne, Australia: OTexts, 2021. [Online]. Available: https://otexts.com/fpp3/

[3] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. New York, NY, USA: Springer, 2009.

---

## Business Understanding

### Problem Statements
1. Bagaimana mengolah dan menyiapkan data konsumsi listrik rumah tangga beresolusi per menit (`2.075.259` baris) yang mengandung *missing values* agar siap digunakan untuk pemodelan *time series* tanpa menimbulkan *data leakage*?
2. Fitur apa saja (pola waktu, riwayat konsumsi sebelumnya, dan statistik bergerak) yang berperan penting dalam membentuk pola konsumsi daya aktif listrik per jam?
3. Algoritma regresi manakah yang memberikan performa paling akurat dalam memprediksi konsumsi daya aktif listrik rumah tangga (`Global_active_power`) per jam pada data masa depan yang belum pernah dilihat model?

### Goals
1. Menghasilkan dataset deret waktu per jam yang bersih (bebas *missing values*), terstruktur, dan bebas dari *data leakage* melalui pemisahan data berbasis waktu (*time-based split*).
2. Mengidentifikasi pola konsumsi listrik harian, mingguan, dan bulanan melalui *Exploratory Data Analysis* (EDA) serta mengevaluasi kontribusi fitur (*feature importance*) terhadap prediksi.
3. Membangun, membandingkan, dan memilih model regresi terbaik untuk memprediksi `Global_active_power` (kW) per jam dengan kesalahan prediksi (MAE dan RMSE) serendah mungkin serta nilai koefisien determinasi ($R^2$) setinggi mungkin.

### Solution statements
Untuk mencapai *goals* di atas, diterapkan tiga pendekatan algoritma regresi yang hasilnya diukur secara kuantitatif menggunakan metrik **MAE**, **RMSE**, dan **$R^2$** pada data uji kronologis (20% periode terakhir):

1. **Ridge Regression (Baseline Linear):** Model regresi linear dengan regularisasi L2 yang dipadukan dengan `StandardScaler` di dalam `Pipeline`. Digunakan sebagai *baseline* untuk mengukur seberapa jauh hubungan linear sederhana dapat menjelaskan variasi konsumsi listrik.
2. **Random Forest Regressor (Ensemble Bagging):** Model *ensemble* berbasis banyak pohon keputusan yang dilatih secara paralel untuk menangkap hubungan non-linear serta interaksi antar fitur waktu dan *lag*.
3. **HistGradientBoostingRegressor (Ensemble Gradient Boosting):** Model *boosting* berbasis histogram yang secara bertahap memperbaiki kesalahan prediksi model sebelumnya, sehingga efisien dan akurat pada data tabular berukuran puluhan ribu baris.

Model dengan nilai **RMSE** terendah (serta didukung **MAE** terendah dan **$R^2$** tertinggi) dipilih sebagai solusi terbaik.

---

## Data Understanding

Dataset yang digunakan adalah **Individual Household Electric Power Consumption** (`household_power_consumption.csv`) yang bersumber dari [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).

- **Ukuran dataset mentah:** `2.075.259` baris × `9` kolom.
- **Rentang waktu:** `16 Desember 2006 17:24:00` hingga `26 November 2010 21:02:00` (interval pencatatan per 1 menit).
- **Kondisi data:** Setiap kolom pengukuran numerik memiliki `25.979` nilai kosong (`1,25%`) yang pada file mentah direpresentasikan dengan karakter `?`.

### Variabel-variabel pada dataset adalah sebagai berikut:
- `Date` : Tanggal pencatatan dalam format `dd/mm/yyyy`.
- `Time` : Waktu pencatatan dalam format `hh:mm:ss`.
- `Global_active_power` : Daya aktif rata-rata per menit rumah tangga (kilowatt / kW). Variabel ini menjadi **target (`y`)** yang diprediksi.
- `Global_reactive_power` : Daya reaktif rata-rata per menit rumah tangga (kilowatt / kW).
- `Voltage` : Tegangan listrik rata-rata per menit (Volt / V).
- `Global_intensity` : Intensitas arus listrik rata-rata per menit (Ampere / A).
- `Sub_metering_1` : Konsumsi energi aktif pada area dapur seperti mesin cuci piring, oven, dan microwave (watt-hour / Wh).
- `Sub_metering_2` : Konsumsi energi aktif pada ruang cuci seperti mesin cuci, pengering, kulkas, dan lampu (watt-hour / Wh).
- `Sub_metering_3` : Konsumsi energi aktif untuk pemanas air listrik dan *air conditioner* (watt-hour / Wh).

### Ringkasan Missing Values (Data Mentah)
| Kolom | Jumlah Missing | Persentase (%) |
| :--- | :---: | :---: |
| `Global_active_power` | 25.979 | 1,25% |
| `Global_reactive_power` | 25.979 | 1,25% |
| `Voltage` | 25.979 | 1,25% |
| `Global_intensity` | 25.979 | 1,25% |
| `Sub_metering_1` | 25.979 | 1,25% |
| `Sub_metering_2` | 25.979 | 1,25% |
| `Sub_metering_3` | 25.979 | 1,25% |

### Ringkasan Statistik Setelah Resampling Per Jam (`34.589` baris)
| Fitur | Mean | Std | Min | Median (50%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Global_active_power` (kW) | 1,090 | 0,894 | 0,124 | 0,803 | 6,561 |
| `Global_reactive_power` (kW) | 0,124 | 0,067 | 0,000 | 0,107 | 0,774 |
| `Voltage` (V) | 240,833 | 3,002 | 225,835 | 240,975 | 251,902 |
| `Global_intensity` (A) | 4,622 | 3,744 | 0,503 | 3,423 | 28,383 |
| `Sub_metering_1` (Wh) | 66,566 | 211,103 | 0,000 | 0,000 | 2.902,000 |
| `Sub_metering_2` (Wh) | 77,351 | 250,098 | 0,000 | 20,000 | 2.786,000 |
| `Sub_metering_3` (Wh) | 386,528 | 440,442 | 0,000 | 99,000 | 1.471,470 |

### Exploratory Data Analysis (EDA)
Pada [project.ipynb](project.ipynb), eksplorasi data dilakukan melalui beberapa visualisasi:
1. **Tren Harian & Rata-rata Bergerak 30 Hari:** Memperlihatkan fluktuasi musiman tahunan yang konsisten sepanjang 2006–2010.
2. **Pola Musiman (Per Jam, Hari, dan Bulan):** Menunjukkan perbedaan jelas konsumsi listrik berdasarkan jam aktivitas (puncak pada pagi dan malam hari), variasi antara hari kerja dan akhir pekan, serta kenaikan konsumsi pada bulan-bulan musim dingin.
3. **Distribusi Target:** Histogram `Global_active_power` per jam bersifat miring ke kanan (*right-skewed*), di mana sebagian besar nilai berada di bawah `1,58 kW` (kuartil ke-3).
4. **Heatmap Korelasi:** Memperlihatkan hubungan sangat kuat antara `Global_active_power` dan `Global_intensity` serta korelasi positif dengan `Sub_metering_3` dan korelasi negatif moderat dengan `Voltage`. Temuan ini menegaskan pentingnya menghindari penggunaan variabel listrik pada waktu yang sama (`t`) sebagai fitur agar tidak terjadi *data leakage*.

---

## Data Preparation

Seluruh tahapan *data preparation* berikut dilakukan secara berurutan sesuai dengan alur kode di [project.ipynb](project.ipynb):

1. **Penggabungan Kolom Waktu (`Date` + `Time`) dan Konversi Numerik**
   - Kolom `Date` dan `Time` digabungkan menjadi `DatetimeIndex` dengan format `%d/%m/%Y %H:%M:%S` lalu diurutkan secara kronologis.
   - Seluruh kolom pengukuran dikonversi menjadi tipe numerik (`pd.to_numeric(..., errors="coerce")`) karena adanya karakter `?` pada data mentah.
   - *Alasan:* Diperlukan agar operasi interpolasi waktu, *resampling*, dan perhitungan *lag* berjalan akurat.

2. **Penanganan *Missing Values* dengan Interpolasi Waktu**
   - Sebanyak `25.979` baris kosong (`1,25%`) diisi menggunakan `interpolate(method="time").bfill().ffill()` sehingga tersisa `0` missing values.
   - *Alasan:* Data bersifat deret waktu kontinu sehingga interpolasi berdasarkan jarak waktu lebih realistis dibandingkan menghapus baris atau mengisi dengan rata-rata global.

3. **Resampling dari Per Menit ke Per Jam (`1h`)**
   - Data diagregasikan dari `2.075.259` baris per menit menjadi `34.589` baris per jam menggunakan `mean` untuk daya, tegangan, dan arus, serta `sum` untuk ketiga kolom *sub-metering* (satuan energi Wh).
   - *Alasan:* Mengurangi *noise* fluktuasi menit-ke-menit, mempercepat pelatihan model, dan lebih relevan untuk kebutuhan prediksi konsumsi listrik operasional.

4. **Feature Engineering (Bebas *Data Leakage*)**
   - Dibentuk `24` fitur prediktor untuk memprediksi `Global_active_power` pada jam ke-`t`:
     - **Fitur kalender & siklikal (9 fitur):** `hour`, `dayofweek`, `day`, `month`, `is_weekend`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos`.
     - **Lag target (6 fitur):** `lag_1`, `lag_2`, `lag_3`, `lag_24`, `lag_48`, `lag_168` (1 jam hingga 1 minggu sebelumnya).
     - **Lag fitur listrik lain pada `t-1` (6 fitur):** `Global_reactive_power_lag_1`, `Voltage_lag_1`, `Global_intensity_lag_1`, `Sub_metering_1_lag_1`, `Sub_metering_2_lag_1`, `Sub_metering_3_lag_1`.
     - **Rolling statistics dari `shift(1)` (3 fitur):** `roll_mean_3`, `roll_mean_24`, `roll_std_24`.
   - Baris awal yang memiliki nilai `NaN` akibat proses *shift/lag* dihapus (`dropna()`), menghasilkan `34.421` baris × `25` kolom (`24` fitur + `1` target).
   - *Alasan:* Menangkap pola harian/mingguan dan autokorelasi konsumsi listrik sekaligus mencegah kebocoran informasi masa kini/masa depan (`t`) ke dalam fitur.

   ```python
   # Contoh cuplikan feature engineering dari project.ipynb
   for lag in [1, 2, 3, 24, 48, 168]:
       data[f"lag_{lag}"] = df_hourly["Global_active_power"].shift(lag)

   shifted_target = df_hourly["Global_active_power"].shift(1)
   data["roll_mean_3"] = shifted_target.rolling(3).mean()
   data["roll_mean_24"] = shifted_target.rolling(24).mean()
   data["roll_std_24"] = shifted_target.rolling(24).std()
   ```

5. **Pembagian Data Berbasis Waktu (*Time-Based Split*)**
   - Data dibagi secara kronologis (tanpa pengacakan) dengan proporsi **80% data latih** dan **20% data uji**:
     - **Data Train:** `27.536` baris (`2006-12-23 17:00:00` s.d. `2010-02-13 00:00:00`).
     - **Data Test:** `6.885` baris (`2010-02-13 01:00:00` s.d. `2010-11-26 21:00:00`).
   - *Alasan:* Pada kasus *time series*, pengacakan acak dapat membuat model "mengintip" data masa depan saat pelatihan dan menghasilkan evaluasi yang terlalu optimistis.

6. **Standardisasi Fitur (*Feature Scaling*) pada Pipeline Linear**
   - `StandardScaler` diterapkan khusus pada *pipeline* **Ridge Regression** agar skala setiap fitur seragam sebelum regularisasi L2 bekerja.

---

## Modeling

Pada tahap pemodelan, tiga algoritma regresi dilatih pada `X_train` (`27.536` baris × `24` fitur) dan dievaluasi pada `X_test` (`6.885` baris):

### 1. Ridge Regression
- **Implementasi & Parameter:** `Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])`.
- **Kelebihan:** Sangat cepat dilatih, mudah diinterpretasi, dan tahan terhadap multikolinearitas antar fitur *lag* berkat regularisasi L2.
- **Kekurangan:** Hanya mampu memodelkan hubungan linear sehingga kurang fleksibel menangkap pola non-linear antara jam, musim, dan lonjakan daya listrik.

### 2. Random Forest Regressor
- **Implementasi & Parameter:** `RandomForestRegressor(n_estimators=100, max_depth=16, min_samples_leaf=4, n_jobs=-1, random_state=42)`.
- **Kelebihan:** Mampu menangkap interaksi non-linear antar fitur, tidak sensitif terhadap skala fitur, dan menyediakan *feature importance* untuk interpretasi.
- **Kekurangan:** Cenderung lebih lambat serta membutuhkan memori lebih besar dibandingkan *linear model*, dan dapat menghasilkan prediksi yang sedikit *smooth* pada puncak konsumsi ekstrem.

### 3. HistGradientBoostingRegressor
- **Implementasi & Parameter:** `HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=8, random_state=42)`.
- **Kelebihan:** Menggabungkan kecepatan *binning* histogram dengan kekuatan *gradient boosting* yang secara iteratif menekan *residual error*, sangat efektif untuk data tabular berukuran besar.
- **Kekurangan:** Memiliki lebih banyak *hyperparameter* yang perlu disesuaikan dan interpretasinya kurang langsung dibandingkan regresi linear.

### Pemilihan Model Terbaik
Berdasarkan hasil evaluasi pada data uji (dijelaskan secara rinci pada bagian *Evaluation*), **HistGradientBoostingRegressor** dipilih sebagai model terbaik karena memperoleh nilai **RMSE terendah (`0,4537 kW`)**, **MAE terendah (`0,3121 kW`)**, dan **$R^2$ tertinggi (`0,6117`)**, mengungguli *Random Forest* maupun *Ridge Regression*.

---

## Evaluation

Evaluasi performa model dilakukan menggunakan tiga metrik regresi yang sesuai dengan sifat target numerik kontinu (`Global_active_power` dalam kW):

1. **Mean Absolute Error (MAE)**
   Mengukur rata-rata selisih absolut antara nilai aktual ($y_i$) dan nilai prediksi ($\hat{y}_i$). Semakin kecil nilai MAE, semakin akurat prediksi dalam satuan asli (kW).
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$

2. **Root Mean Squared Error (RMSE)**
   Akar dari rata-rata kuadrat kesalahan prediksi. RMSE memberi bobot penalti lebih besar terhadap kesalahan besar (*outlier* / lonjakan beban), sehingga sangat relevan untuk perencanaan daya listrik.
   $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$

3. **Koefisien Determinasi ($R^2$ Score)**
   Mengukur proporsi varians target yang berhasil dijelaskan oleh model. Nilai mendekati `1` menunjukkan kemampuan penjelasan yang semakin baik, sedangkan `0` setara dengan prediksi konstan rata-rata.
   $$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$$

### Hasil Evaluasi pada Data Uji (`6.885` baris)
| Model | MAE (kW) | RMSE (kW) | R² |
| :--- | :---: | :---: | :---: |
| **HistGradientBoosting** | **0,3121** | **0,4537** | **0,6117** |
| Random Forest | 0,3133 | 0,4588 | 0,6030 |
| Ridge Regression | 0,3556 | 0,5018 | 0,5250 |

### Analisis Hasil
- **Peningkatan terhadap Baseline:** Dibandingkan *baseline* **Ridge Regression** (RMSE `0,5018 kW`, $R^2$ `0,5250`), model **HistGradientBoosting** berhasil menurunkan RMSE sebesar `0,0481 kW` (~**9,6%**), menurunkan MAE sebesar `0,0435 kW` (~**12,2%**), dan meningkatkan $R^2$ sebesar `+0,0867` menjadi **`0,6117`**.
- **Perbandingan Antar Ensemble:** *HistGradientBoosting* juga sedikit mengungguli *Random Forest* di seluruh metrik (RMSE `0,4537 kW` vs `0,4588 kW`, MAE `0,3121 kW` vs `0,3133 kW`, $R^2$ `0,6117` vs `0,6030`).
- **Ketercapaian Goals:** Seluruh tahapan mulai dari pembersihan data tanpa *data leakage*, analisis pola musiman & *feature importance*, hingga perbandingan tiga model telah tercapai. Model mampu menjelaskan sekitar **61,2%** variasi konsumsi listrik per jam di masa depan hanya dari fitur waktu dan riwayat historisnya, dengan rata-rata kesalahan sekitar `0,31 kW`.
- **Rekomendasi Pengembangan:** Untuk meningkatkan akurasi lebih lanjut, dapat dilakukan *hyperparameter tuning* dengan `TimeSeriesSplit`, penambahan data cuaca eksternal (suhu/kelembapan yang memengaruhi pemanas dan AC), atau eksperimen model *Deep Learning* berbasis sekuens seperti LSTM/GRU.

**---Ini adalah bagian akhir laporan---**
