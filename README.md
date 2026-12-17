# Prediksi Arah Harga dan Sinyal Trading Bitcoin: LSTM vs XGBoost

Proyek UAP Machine Learning (tema: Economy). Model memprediksi apakah harga *close* BTCUSDT satu jam ke depan naik atau tidak, lalu mengubahnya menjadi sinyal **BUY / HOLD / SELL**.

> Proyek akademik, bukan saran investasi.

## Dataset
- BTCUSDT per jam, 1 Januari 2018 s/d 15 Juni 2026 (73.989 baris setelah dibersihkan)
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
git clone https://github.com/USERNAME/btc-signal-lstm-xgboost.git
cd btc-signal-lstm-xgboost
pip install -r requirements.txt
```

Melatih ulang model (opsional):
```bash
jupyter notebook uap_btc_lstm_xgboost.ipynb
```

## Menjalankan web
```bash
python app.py
```
Buka http://127.0.0.1:5000

## Live Demo
(isi link setelah web di-deploy)
