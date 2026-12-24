"""RAPP Signal - prediksi arah harga Bitcoin per jam dengan LSTM dan XGBoost (Streamlit).

app.py hanya berisi alur halaman dan logika. Tampilan ada di ui.py dan assets/style.css.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, roc_curve

import ui
from fitur import FITUR, WINDOW, buat_fitur, muat_data, sinyal
from ui import EMAS, EMAS2, PERAK, angka_id, pct, tgl_id, tgl_pendek, usd

BASE = Path(__file__).parent
st.set_page_config(page_title="RAPP Signal | Bitcoin LSTM vs XGBoost", page_icon="◆",
                   layout="wide", initial_sidebar_state="collapsed")
ui.muat_css(BASE / "assets/style.css")

NAMA_FITUR = {"return": "Return 1 jam", "log_volume": "Log volume", "rsi": "RSI (14)",
              "macd": "MACD (dinormalisasi)", "bb_posisi": "Posisi di Bollinger Bands",
              "bb_lebar": "Lebar Bollinger Bands", "jarak_ema12": "Jarak ke EMA 12",
              "jarak_ema50": "Jarak ke EMA 50", "taker_buy_ratio": "Rasio taker buy",
              "log_trades": "Log jumlah transaksi", "rentang_hl": "Rentang High-Low",
              "volatilitas_24j": "Volatilitas 24 jam"}
NAMA_BARIS = [NAMA_FITUR[f] for f in FITUR]


# ---------------------------------------------------------------- muat model & data
@st.cache_resource(show_spinner="Memuat model...")
def muat_semua():
    import tensorflow as tf
    lstm = tf.keras.models.load_model(BASE / "model/lstm.keras")
    mx = xgb.XGBClassifier()
    mx.load_model(BASE / "model/xgboost.json")
    scaler = joblib.load(BASE / "model/scaler.pkl")
    info = json.load(open(BASE / "model/info.json"))
    mentah = muat_data(BASE / "data/btc_1h.csv")
    df = buat_fitur(mentah)
    Z = np.clip(scaler.transform(df[FITUR]), -10, 10).astype("float32")
    h = pd.read_csv(BASE / "model/prediksi_uji.csv", parse_dates=["waktu"])
    pos = pd.Series(df.index, index=df.waktu).reindex(h.waktu).to_numpy()
    h["pos"] = pos
    h["ret_next"] = (df.Close.shift(-1) / df.Close - 1).to_numpy()[pos]
    return lstm, mx, scaler, info, df, Z, h, len(mentah)


lstm, mx, scaler, info, df, Z, H, N_MENTAH = muat_semua()
AMBANG = info["ambang"]


def prediksi(w):
    return {"LSTM": float(lstm.predict(w[None], verbose=0)[0, 0]),
            "XGBoost": float(mx.predict_proba(w.reshape(1, -1))[0, 1])}


def iterasi_terbaik():
    try:
        return {"iteration_range": (0, mx.best_iteration + 1)}
    except Exception:  # noqa: BLE001
        return {}


# ---------------------------------------------------------------- hero
ui.hero(angka_id(N_MENTAH), angka_id(len(H)), f"{H.waktu.min():%b %Y} - {H.waktu.max():%b %Y}")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Prediksi", "Perbandingan Model", "Backtest", "Penjelasan Model (XAI)", "Tentang"])

# ================================================================ TAB 1: PREDIKSI
with tab1:
    ts_uji = H.waktu
    if "tgl" not in st.session_state:
        st.session_state.tgl = (ts_uji.max() - pd.Timedelta(days=21)).date()
        st.session_state.jam = 14

    def acak():
        r = H.sample(1).iloc[0]
        st.session_state.tgl, st.session_state.jam = r.waktu.date(), int(r.waktu.hour)

    mode = st.radio("Sumber data", ["Data uji (2025-2026)", "Unggah CSV sendiri"], horizontal=True, label_visibility="collapsed")
    w = hasil_aktual = d_candle = None

    if mode.startswith("Data uji"):
        c1, c2, c3, _ = st.columns([1.3, 1, 1, 1.2], vertical_alignment="bottom")
        c1.date_input("Tanggal", min_value=ts_uji.min().date(), max_value=ts_uji.max().date(), key="tgl")
        c2.selectbox("Jam (UTC)", list(range(24)), format_func=lambda x: f"{x:02d}:00", key="jam")
        c3.button("🎲 Acak waktu", on_click=acak)
        pilih = pd.Timestamp(st.session_state.tgl) + pd.Timedelta(hours=st.session_state.jam)
        i = max(int(ts_uji.searchsorted(pilih, side="right")) - 1, 0)
        r = H.iloc[i]
        if r.waktu != pilih:
            ui.catatan(f"Data untuk jam itu tidak ada di periode uji, jadi dipakai waktu terdekat: <b>{tgl_id(r.waktu)}</b>.", peringatan=True)
        p0 = int(r.pos)
        w = Z[p0 - WINDOW + 1:p0 + 1]
        hasil_aktual = (bool(r.aktual_naik), float(r.ret_next))
        d_candle = df.iloc[p0 - 71:p0 + 2]
        t_now, t_tgt = df.waktu[p0], df.waktu[p0 + 1]
        harga_now, harga_tgt = df.Close[p0], df.Close[p0 + 1]
        label_xai = tgl_id(t_now)
    else:
        ui.catatan("Unggah CSV per jam dengan kolom <b>Open time, Open, High, Low, Close, Volume, Number of trades, "
                   "Taker buy base asset volume</b> (format Binance), minimal 100 baris berurutan. Prediksi dibuat untuk jam setelah baris terakhir.")
        contoh = pd.read_csv(BASE / "data/btc_1h.csv").iloc[-200:]
        st.download_button("Unduh contoh CSV (200 jam terakhir)", contoh.to_csv(index=False).encode(), "contoh_btc_1h.csv", "text/csv")
        up = st.file_uploader("Berkas CSV", type="csv", label_visibility="collapsed")
        if up is not None:
            try:
                u = pd.read_csv(up)
                kol = {c.lower().strip(): c for c in u.columns}
                wajib = {"open time": "waktu", "open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume",
                         "number of trades": "Number of trades", "taker buy base asset volume": "Taker buy base asset volume"}
                hilang = [k for k in wajib if k not in kol]
                if hilang:
                    st.error("Kolom belum lengkap: " + ", ".join(hilang))
                else:
                    u = u.rename(columns={kol[k]: v for k, v in wajib.items()})[list(wajib.values())]
                    u["waktu"] = pd.to_datetime(u["waktu"], errors="coerce")
                    u = u.dropna().drop_duplicates("waktu").sort_values("waktu").reset_index(drop=True)
                    if len(u) < 100:
                        st.error("Data kurang. Minimal 100 baris.")
                    else:
                        fu = buat_fitur(u)
                        Zu = np.clip(scaler.transform(fu[FITUR]), -10, 10).astype("float32")
                        w = Zu[-WINDOW:]
                        if (fu.waktu.iloc[-1] - fu.waktu.iloc[-WINDOW]) != pd.Timedelta(hours=WINDOW - 1):
                            ui.catatan("Ada jam yang bolong di 30 baris terakhir, hasil prediksi kurang andal.", peringatan=True)
                        d_candle = fu.iloc[-72:]
                        t_now, t_tgt = fu.waktu.iloc[-1], None
                        harga_now, harga_tgt = fu.Close.iloc[-1], None
                        label_xai = tgl_id(t_now) + " (data unggahan)"
            except Exception as e:  # noqa: BLE001
                st.error(f"Berkas tidak bisa dibaca: {e}")

    if w is None:
        st.info("Pilih waktu atau unggah data untuk melihat prediksi.")
        st.session_state.pop("xai", None)
    else:
        st.session_state["xai"] = (w, label_xai)
        probs = prediksi(w)
        st.markdown("<br>", unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        with s1:
            ui.stat("Candle terakhir diketahui", usd(harga_now), tgl_id(t_now))
        if hasil_aktual:
            naik, rt = hasil_aktual
            with s2:
                ui.stat("Candle target (1 jam kemudian)", usd(harga_tgt), tgl_id(t_tgt))
            with s3:
                ui.stat("Perubahan sebenarnya", pct(rt, 2, True), "naik" if naik else "turun", "up" if naik else "down")
        else:
            with s2:
                ui.stat("Target prediksi", "Close +1 jam", tgl_id(t_now + pd.Timedelta(hours=1)))
            with s3:
                ui.stat("Hasil sebenarnya", "belum ada", "masa depan belum terjadi")

        st.markdown("<br>", unsafe_allow_html=True)
        k1, k2 = st.columns(2)
        with k1:
            sl = ui.kartu_sinyal("LSTM", "Deep learning · membaca urutan 30 jam terakhir", probs["LSTM"], AMBANG["LSTM"], hasil_aktual)
        with k2:
            sx = ui.kartu_sinyal("XGBoost", "Gradient boosting · pohon keputusan berurutan", probs["XGBoost"], AMBANG["XGBoost"], hasil_aktual)
        if sl == sx:
            teks = f"Kedua model sepakat: <b>{sl}</b>" if sl != "HOLD" else "Kedua model ragu, sinyal <b>HOLD</b>"
        else:
            teks = f"Model berbeda pendapat: LSTM <b>{sl}</b>, XGBoost <b>{sx}</b>"
        ui.konsensus(teks)

        st.markdown("### Grafik harga")
        ui.tampil(ui.candle(d_candle, t_now, t_tgt if hasil_aktual else None))
        with st.expander("Lihat nilai fitur yang dibaca model (candle terakhir)"):
            st.dataframe(pd.DataFrame({"Fitur": NAMA_BARIS, "Nilai terstandar": w[-1].round(3)}), hide_index=True, width="stretch")

# ================================================================ TAB 2: PERBANDINGAN
with tab2:
    st.markdown("### Perbandingan LSTM vs XGBoost")
    st.caption(f"Data uji: {tgl_id(H.waktu.min())} sampai {tgl_id(H.waktu.max())}. Kedua model memakai data latih, fitur, dan jendela 30 jam yang sama.")
    m = pd.DataFrame(info["metrik"]).T
    fm = {c: (lambda x: pct(x, 2)) if c == "Accuracy" else (lambda x: f"{x:.4f}".replace(".", ",")) for c in m.columns}
    ui.panel_tabel(m, fm, best=list(m.columns), baris_dasar=("Tebak mayoritas",))

    st.markdown("<br>", unsafe_allow_html=True)
    cA, cB = st.columns(2)
    with cA:
        fig = go.Figure()
        for nama, warna in [("LSTM", EMAS), ("XGBoost", EMAS2), ("Tebak mayoritas", "#5b5a55")]:
            fig.add_bar(name=nama, x=list(m.columns), y=m.loc[nama], marker_color=warna)
        fig.update_layout(barmode="group")
        fig.update_yaxes(range=[0, 0.75])
        ui.judul(fig, "Metrik pada data uji")
        ui.tampil(ui.tema(fig, 400))
    with cB:
        fig = go.Figure()
        for kol, nama, warna in [("p_lstm", "LSTM", EMAS), ("p_xgboost", "XGBoost", EMAS2)]:
            fpr, tpr, _ = roc_curve(H.aktual_naik, H[kol])
            fig.add_scatter(x=fpr, y=tpr, name=nama, line=dict(color=warna, width=2.4))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Tebak acak", line=dict(color="#5b5a55", dash="dash"))
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
        ui.judul(fig, "Kurva ROC")
        ui.tampil(ui.tema(fig, 400))

    st.markdown("### Confusion matrix")
    for ctn, (kolom, nama) in zip(st.columns(2), [("p_lstm", "LSTM"), ("p_xgboost", "XGBoost")]):
        cm = confusion_matrix(H.aktual_naik, (H[kolom] >= 0.5).astype(int))
        fig = go.Figure(go.Heatmap(z=cm, x=["Prediksi turun", "Prediksi naik"], y=["Aktual turun", "Aktual naik"],
                                   colorscale=[[0, "#14141A"], [1, "#D4AF37"]], showscale=False,
                                   text=cm, texttemplate="%{text}", textfont=dict(size=22, color="#F5F1E6")))
        fig.update_yaxes(autorange="reversed")
        ui.judul(fig, nama)
        ui.tampil(ui.tema(fig, 330), ctn)

    a = (H.p_lstm >= .5) == H.aktual_naik
    b = (H.p_xgboost >= .5) == H.aktual_naik
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    pv = binomtest(n10, n10 + n01).pvalue
    selisih = "tidak signifikan" if pv >= 0.05 else "signifikan"
    ui.catatan(f"<b>Uji McNemar:</b> LSTM benar sendirian {n10} kali, XGBoost benar sendirian {n01} kali, p = {pv:.2f}".replace(".", ",", 1) +
               f". Selisih akurasi kedua model <b>{selisih}</b> secara statistik. Keduanya hanya sedikit di atas tebak acak (50%), "
               "wajar untuk arah harga per jam yang sangat berisik.")

    st.markdown("### Kualitas sinyal BUY / HOLD / SELL")
    sg = pd.DataFrame(info["sinyal"]).T
    fs = {"Ambang": lambda x: f"{x:.4f}".replace(".", ","), "Cakupan sinyal": lambda x: pct(x), "Akurasi sinyal": lambda x: pct(x, 2),
          "Return tanpa biaya": lambda x: pct(x, 1, True), "Return dengan biaya": lambda x: pct(x, 1, True)}
    ui.panel_tabel(sg, fs)
    st.caption("Ambang keyakinan ditentukan dari data validasi. Return dihitung pada periode uji, biaya 0,1% per jam yang memiliki posisi.")

# ================================================================ TAB 3: BACKTEST
with tab3:
    st.markdown("### Simulasi mengikuti sinyal")
    ui.catatan("BUY = posisi beli, SELL = posisi jual (short) selama 1 jam, HOLD = tanpa posisi. Hasil dikompound tiap jam pada periode uji. "
               "Ini simulasi sederhana, bukan jaminan hasil nyata.")
    bc1, bc2 = st.columns([1, 2])
    biaya = bc1.select_slider("Biaya per jam yang punya posisi", options=[0.0, 0.0002, 0.0005, 0.001], value=0.001,
                              format_func=lambda x: f"{x * 100:.2f}%".replace(".", ","))
    rentang = bc2.slider("Rentang tanggal", H.waktu.min().date(), H.waktu.max().date(),
                         (H.waktu.min().date(), H.waktu.max().date()), format="DD MMM YYYY")
    Hb = H[(H.waktu.dt.date >= rentang[0]) & (H.waktu.dt.date <= rentang[1])].reset_index(drop=True)

    def jalankan(kolom, nama):
        s = sinyal(Hb[kolom].to_numpy(), AMBANG[nama])
        aktif = s != "HOLD"
        posisi = np.where(s == "BUY", 1, np.where(s == "SELL", -1, 0))
        kotor = posisi * Hb.ret_next.to_numpy()
        eq = np.cumprod(1 + kotor - biaya * aktif)
        dd = (eq / np.maximum.accumulate(eq) - 1).min()
        return eq, dict(total=eq[-1] - 1, dd=dd, win=(kotor[aktif] > 0).mean() if aktif.any() else np.nan, n=int(aktif.sum()))

    eq_l, ml = jalankan("p_lstm", "LSTM")
    eq_x, mxg = jalankan("p_xgboost", "XGBoost")
    eq_b = np.cumprod(1 + Hb.ret_next.to_numpy())

    cards = st.columns(3)
    for kol, nama, mm in [(cards[0], "LSTM", ml), (cards[1], "XGBoost", mxg)]:
        with kol:
            ui.stat(f"{nama} · total return", pct(mm["total"], 1, True),
                    f'drawdown maks {pct(mm["dd"], 1)} · win rate {pct(mm["win"], 1)} · {angka_id(mm["n"])} jam berposisi',
                    "up" if mm["total"] >= 0 else "down")
    with cards[2]:
        ui.stat("Buy and hold · total return", pct(eq_b[-1] - 1, 1, True), "beli di awal, tahan sampai akhir", "up" if eq_b[-1] >= 1 else "down")

    fig = go.Figure()
    fig.add_scatter(x=Hb.waktu, y=eq_l, name="LSTM", line=dict(color=EMAS, width=2))
    fig.add_scatter(x=Hb.waktu, y=eq_x, name="XGBoost", line=dict(color=EMAS2, width=2, dash="dot"))
    fig.add_scatter(x=Hb.waktu, y=eq_b, name="Buy and hold", line=dict(color=PERAK, width=1.6))
    fig.add_hline(y=1, line=dict(color="rgba(255,255,255,.25)", dash="dash"))
    ui.judul(fig, "Nilai modal (awal = 1, skala log)")
    semua = np.r_[eq_l, eq_x, eq_b]
    tv = [v for v in [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5] if semua.min() / 1.6 <= v <= semua.max() * 1.6]
    fig.update_yaxes(type="log", tickvals=tv, ticktext=[f"{v:g}" for v in tv], minor=dict(ticks="", showgrid=False))
    ui.tampil(ui.tema(fig, 440))
    if biaya > 0 and max(eq_l[-1], eq_x[-1]) < 1:
        ui.catatan("Dengan biaya ini, kedua strategi merugi. Akurasi sinyal hanya sekitar 54%, sementara hampir separuh jam berposisi dan tiap posisi satu jam dikenai biaya, "
                   "sehingga biaya lebih besar daripada keunggulan model.", peringatan=True)

# ================================================================ TAB 4: XAI
with tab4:
    st.markdown("### Kenapa model memprediksi begitu?")

    @st.cache_data(show_spinner="Menghitung nilai SHAP...")
    def shap_global():
        X = np.stack([Z[p - WINDOW + 1:p + 1].reshape(-1) for p in H.pos.astype(int)])
        c = mx.get_booster().predict(xgb.DMatrix(X), pred_contribs=True, **iterasi_terbaik())[:, :-1]
        return np.abs(c.reshape(-1, WINDOW, len(FITUR)).sum(1)).mean(0)

    ui.tampil(ui.bar_horizontal(shap_global(), NAMA_BARIS, "Fitur terpenting XGBoost", warna="emas"))
    ui.catatan("Nilai SHAP dijumlahkan untuk 30 jam di tiap fitur. Semakin besar, semakin sering fitur itu menggeser peluang naik atau turun.")

    st.markdown("### Penjelasan untuk satu prediksi")
    if "xai" not in st.session_state:
        st.info("Buat prediksi di tab Prediksi dulu, lalu penjelasannya muncul di sini.")
    else:
        w_x, lab = st.session_state["xai"]
        st.caption(f"Prediksi untuk candle {lab}")
        cc = mx.get_booster().predict(xgb.DMatrix(w_x.reshape(1, -1)), pred_contribs=True, **iterasi_terbaik())[0]
        sh = cc[:-1].reshape(WINDOW, len(FITUR)).sum(0)
        # LSTM: netralkan satu fitur (ke rata-rata data latih = 0 setelah scaling) selama 30 jam, lihat perubahan peluang naik
        uji = w_x.copy()[None].repeat(len(FITUR), 0)
        for j in range(len(FITUR)):
            uji[j, :, j] = 0.0
        okl = float(lstm.predict(w_x[None], verbose=0)[0, 0]) - lstm.predict(uji, verbose=0).ravel()
        e1, e2 = st.columns(2)
        ui.tampil(ui.bar_horizontal(sh, NAMA_BARIS, "XGBoost · kontribusi SHAP"), e1)
        ui.tampil(ui.bar_horizontal(okl, NAMA_BARIS, "LSTM · pengaruh fitur"), e2)
        ui.catatan("<b>Hijau</b> mendorong prediksi ke arah naik, <b>merah</b> ke arah turun. Untuk LSTM, pengaruh dihitung dengan perturbasi: "
                   "satu fitur dinetralkan ke rata-rata data latih selama 30 jam, lalu dilihat seberapa besar peluang naik berubah.")

# ================================================================ TAB 5: TENTANG
with tab5:
    st.markdown("### Tentang proyek")
    t1, t2 = st.columns(2)
    with t1:
        ui.panel(f"""
<h4>Data</h4>
BTCUSDT per jam dari Binance, {tgl_pendek(df.waktu.min())} sampai {tgl_pendek(df.waktu.max())}, <b>{angka_id(N_MENTAH)}</b> baris setelah pembersihan.<br><br>
<h4>Target</h4>
Apakah harga close satu jam berikutnya lebih tinggi dari close candle terakhir.<br><br>
<h4>Fitur (12)</h4>
Return, log volume, RSI, MACD, posisi dan lebar Bollinger Bands, jarak ke EMA 12 dan 50, rasio taker buy, log jumlah transaksi, rentang High-Low, volatilitas 24 jam.""")
    with t2:
        ui.panel("""
<h4>Metodologi</h4>
Pembagian data berurutan waktu: 70% latih, 15% validasi, 15% uji. Scaler hanya belajar dari data latih, sehingga tidak ada kebocoran data masa depan.
Konfigurasi model dipilih dari AUC validasi. Jendela 30 jam yang melewati celah waktu dibuang.<br><br>
<h4>Model</h4>
<b>LSTM</b>: dua layer LSTM, dropout, output sigmoid.<br><b>XGBoost</b>: gradient boosting pada jendela 30 jam yang diratakan.<br><br>
<h4>Sinyal</h4>
BUY atau SELL jika keyakinan model melewati ambang dari data validasi, selain itu HOLD.""")
    ui.catatan("<b>Keterbatasan:</b> akurasi sekitar 52-53% hanya sedikit di atas tebakan acak, dan strategi sinyal tidak untung setelah biaya transaksi. "
               "Aplikasi ini proyek akademik, bukan saran investasi.", peringatan=True)

ui.footer()