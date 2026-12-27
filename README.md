# Prediksi Arah Harga dan Sinyal Trading Bitcoin: LSTM vs XGBoost

Proyek UAP Machine Learning (tema: Economy). Model memprediksi apakah harga *close* BTCUSDT satu jam ke depan naik atau tidak, lalu mengubahnya menjadi sinyal **BUY / HOLD / SELL**.

> Proyek akademik, bukan saran investasi.

Latar belakang. Harga Bitcoin bergerak sangat fluktuatif, sehingga banyak orang tertarik memprediksi arah geraknya. Namun harga aset kripto per jam sangat volatil dan mendekati random walk, jadi pertanyaan yang menarik bukan hanya "apakah model bisa menebak?", tetapi juga "seberapa baik, dan apakah cukup untuk dijadikan strategi?".

## Dataset
- Sumber : Kaggle (https://www.kaggle.com/datasets/novandraanugrah/bitcoin-historical-datasets-2018-2024?select=btc_1h_data_2018_to_2025.csv)
- BTCUSDT per jam, 1 Januari 2018 s/d 15 Juni 2026 (73.989 baris)
- 12 fitur: return, log volume, RSI, MACD, posisi dan lebar Bollinger Bands, jarak EMA 12 dan 50, rasio taker buy, log jumlah transaksi, rentang high-low, volatilitas 24 jam
- Input model: 30 jam terakhir
- Pembagian urut waktu: 70% latih, 15% validasi, 15% uji

## Model
- **LSTM**: dua layer LSTM (32 dan 16 unit), dropout 0.2, output sigmoid
- **XGBoost**: gradient boosting pada jendela 30 jam yang diratakan
- Sinyal diberikan jika keyakinan model melewati ambang yang ditentukan dari data validasi, selain itu HOLD

## Hasil pada data uji (15 Maret 2025 s/d 15 Juni 2026)

| Metrik | LSTM | XGBoost | Tebak mayoritas |
|---|---|---|---|
| Accuracy | 52,4% | 52,7% | 50,0% |
| F1 (macro) | 0,523 | 0,527 | 0,333 |
| AUC | 0,537 | 0,539 | 0,500 |
| Akurasi sinyal BUY/SELL | 54,2% | 54,7% | - |

**Analisis:** XGBoost sedikit lebih tinggi, tetapi selisih accuracy tidak signifikan secara statistik (uji McNemar, p = 0,43). Pada backtest dengan biaya 0,1% per transaksi, kedua model rugi besar (sekitar -99%), sehingga sinyal ini belum layak dipakai untuk trading.

## Instalasi
```bash
git clone https://github.com/rraa-dev/UAP_ML_RAFI-387.git
cd UAP_ML_RAFI-387
pip install -r requirements.txt
pip install -r requirements.txt
```

Melatih ulang model (opsional):
```bash
<<<<<<< HEAD
pip install jupyter matplotlib
=======
>>>>>>> da9aea7b973d6982590581ffa7123a377bd5bac8
jupyter notebook uap_btc_lstm_xgboost.ipynb
```

## Menjalankan web
```bash
<<<<<<< HEAD
streamlit run app.py
```
Buka http://localhost:8501

Fitur web:
- **Prediksi**: pilih tanggal dan jam dari periode uji (atau unggah CSV sendiri), lihat peluang naik, sinyal BUY/HOLD/SELL dari LSTM dan XGBoost, serta grafik candlestick
- **Perbandingan Model**: tabel metrik, kurva ROC, confusion matrix, uji McNemar
- **Backtest**: simulasi mengikuti sinyal dengan biaya transaksi yang bisa diatur
- **Penjelasan Model (XAI)**: SHAP untuk XGBoost dan analisis perturbasi fitur untuk LSTM

## Struktur
```
app.py                        alur halaman dan logika (Streamlit)
ui.py                         komponen tampilan dan tema grafik
assets/style.css              seluruh CSS
fitur.py                      pembersihan data dan pembuatan fitur
uap_btc_lstm_xgboost.ipynb    pelatihan dan evaluasi model
data/btc_1h.csv               data BTCUSDT per jam
model/                        lstm.keras, xgboost.json, scaler.pkl, info.json, prediksi_uji.csv
.streamlit/config.toml        tema tampilan
```
=======
python app.py
```
Buka http://127.0.0.1:5000
>>>>>>> da9aea7b973d6982590581ffa7123a377bd5bac8

## Live Demo
https://uapmlrafi-387-r6ltqx434hgpuh7dzcyydz.streamlit.app/
