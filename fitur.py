"""Pembersihan data dan fitur. Dipakai bersama oleh notebook dan web Flask."""
import numpy as np
import pandas as pd

WINDOW = 30  # jumlah jam ke belakang yang dibaca model
FITUR = ["return", "log_volume", "rsi", "macd", "bb_posisi", "bb_lebar",
         "jarak_ema12", "jarak_ema50", "taker_buy_ratio", "log_trades",
         "rentang_hl", "volatilitas_24j"]


def muat_data(path):
    df = pd.read_csv(path)
    df["waktu"] = pd.to_datetime(df["Open time"], errors="coerce")

    # Perbaikan 1: waktu kosong diisi 1 jam setelah baris sebelumnya
    df["waktu"] = df["waktu"].fillna(df["waktu"].shift() + pd.Timedelta(hours=1))

    # Perbaikan 2: baris 2025 yang tertulis 2018 (harga 100 ribuan di tahun 2018)
    salah = (df["waktu"].dt.year == 2018) & (df["Close"] > 50000)
    df.loc[salah, "waktu"] += pd.DateOffset(years=7)

    return (df.drop(columns=["Open time", "Close time", "Ignore"])
              .drop_duplicates("waktu").sort_values("waktu").reset_index(drop=True))


def buat_fitur(df):
    d = df.copy()
    c = d["Close"]
    d["return"] = c.pct_change()
    d["log_volume"] = np.log1p(d["Volume"])
    delta = c.diff()
    naik = delta.clip(lower=0).rolling(14).mean()
    turun = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100 * naik / (naik + turun)
    d["macd"] = (c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()) / c
    sma, std = c.rolling(20).mean(), c.rolling(20).std()
    d["bb_posisi"] = (c - (sma - 2 * std)) / (4 * std)
    d["bb_lebar"] = 4 * std / sma
    for n in (12, 50):
        d[f"jarak_ema{n}"] = c / c.ewm(span=n, adjust=False).mean() - 1
    d["taker_buy_ratio"] = (d["Taker buy base asset volume"] / d["Volume"]).where(d["Volume"] > 0, 0.5)
    d["log_trades"] = np.log1p(d["Number of trades"])
    d["rentang_hl"] = (d["High"] - d["Low"]) / c
    d["volatilitas_24j"] = d["return"].rolling(24).std()
    return d.replace([np.inf, -np.inf], np.nan).dropna(subset=FITUR).reset_index(drop=True)


def sinyal(p_naik, ambang):
    """BUY / SELL kalau model cukup yakin, selain itu HOLD."""
    yakin = np.abs(np.asarray(p_naik) - 0.5) >= ambang
    return np.where(~yakin, "HOLD", np.where(np.asarray(p_naik) >= 0.5, "BUY", "SELL"))
