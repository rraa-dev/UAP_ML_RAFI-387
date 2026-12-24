"""Komponen tampilan: pemuat CSS, potongan HTML, format angka, dan tema grafik Plotly.

Tidak ada logika model di sini. Semua fungsi `st.markdown(...)` hanya menampilkan data yang diberikan.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fitur import sinyal

EMAS, EMAS2, GADING, REDUP = "#D4AF37", "#F1D98A", "#F5F1E6", "#9A9486"
HIJAU, MERAH, PERAK = "#3DDC97", "#FF5C6C", "#9FB0C3"
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
JUDUL_GRAFIK = dict(family="Cormorant Garamond", size=19)


# ------------------------------------------------------------------ CSS
def muat_css(path):
    css = Path(path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def html(teks):
    st.markdown(teks, unsafe_allow_html=True)


# ------------------------------------------------------------------ format angka dan tanggal
def tgl_id(ts):
    return f"{ts.day} {BULAN[ts.month - 1]} {ts.year}, {ts:%H:%M} UTC"


def tgl_pendek(ts):
    return f"{ts.day} {BULAN[ts.month - 1]} {ts.year}"


def pct(x, d=1, tanda=False):
    s = f"{x * 100:+.{d}f}" if tanda else f"{x * 100:.{d}f}"
    return s.replace(".", ",") + "%"


def angka_id(n):
    return f"{n:,}".replace(",", ".")


def usd(x):
    return "$" + f"{x:,.2f}"


# ------------------------------------------------------------------ komponen HTML
def hero(n_data, n_uji, periode):
    html(f"""
<div class="hero">
 <div class="eyebrow">◆ BITCOIN SIGNAL BY RAPP</div>
 <h1 class="title">RAPP Signal</h1>
 <p class="sub">Prediksi arah harga BTC/USDT satu jam ke depan dengan LSTM dan XGBoost, lengkap dengan sinyal BUY, HOLD, SELL.</p>
 <div class="chips">
  <div class="chip"><b>{n_data}</b><span>jam data historis</span></div>
  <div class="chip"><b>2 model</b><span>LSTM · XGBoost</span></div>
  <div class="chip"><b>{n_uji}</b><span>sampel uji</span></div>
  <div class="chip"><b>{periode}</b><span>periode uji</span></div>
 </div>
</div>""")


def stat(judul, nilai, ket, kls=""):
    html(f'<div class="stat"><div class="k">{judul}</div><div class="v {kls}">{nilai}</div><div class="d">{ket}</div></div>')


def catatan(teks, peringatan=False):
    html(f'<div class="note{" warn" if peringatan else ""}">{teks}</div>')


def konsensus(teks):
    html(f'<div class="consensus">{teks}</div>')


def panel(isi):
    html(f'<div class="card">{isi}</div>')


def footer():
    html('<div class="disc">RAPP Signal · proyek akademik Machine Learning · bukan saran investasi · waktu dalam UTC</div>')


def kartu_sinyal(nama, deskripsi, p, amb, hasil=None):
    """Kartu satu model: sinyal, peluang naik, gauge, dan (opsional) cocok tidaknya dengan kenyataan."""
    sig = str(sinyal([p], amb)[0])
    cls = sig.lower()
    v = ""
    if hasil is not None:
        naik, rt = hasil
        arah = "naik" if naik else "turun"
        if sig == "HOLD":
            v = f'<div class="verdict neutral">◇ Tidak ada posisi. Harga sebenarnya {arah} {pct(rt, 2, True)}</div>'
        elif (sig == "BUY") == naik:
            v = f'<div class="verdict ok">✓ Sinyal benar. Harga {arah} {pct(rt, 2, True)}</div>'
        else:
            v = f'<div class="verdict bad">✕ Sinyal salah. Harga {arah} {pct(rt, 2, True)}</div>'
    html(f"""
<div class="card {cls}">
 <div class="top"><div><div class="mname">{nama}</div><div class="mdesc">{deskripsi}</div></div>
 <div class="badge {cls}">{sig}</div></div>
 <div class="prob"><span class="pv">{pct(p)}</span><span class="pl">peluang harga naik</span></div>
 <div class="gauge"><div class="zone" style="left:{(0.5 - amb) * 100:.1f}%;width:{2 * amb * 100:.1f}%"></div>
 <div class="mark" style="left:{p * 100:.1f}%"></div></div>
 <div class="gl"><span>TURUN</span><span>zona HOLD {pct(0.5 - amb)} - {pct(0.5 + amb)}</span><span>NAIK</span></div>
 {v}
</div>""")
    return sig


def tabel_html(df, fmt, best=None, baris_dasar=()):
    """Tabel bergaya emas. `best` = kolom yang nilai tertingginya disorot (baris dasar tidak ikut dihitung)."""
    kepala = "".join(f"<th>{c}</th>" for c in [""] + list(df.columns))
    model = [i for i in df.index if i not in baris_dasar]
    isi = []
    for idx, r in df.iterrows():
        sel = []
        for c in df.columns:
            unggul = best and c in best and idx not in baris_dasar and r[c] == df.loc[model, c].max()
            sel.append(f'<td class="{"best" if unggul else ""}">{fmt[c](r[c])}</td>')
        isi.append(f'<tr class="{"base" if idx in baris_dasar else ""}"><td>{idx}</td>{"".join(sel)}</tr>')
    return f'<table class="t"><thead><tr>{kepala}</tr></thead><tbody>{"".join(isi)}</tbody></table>'


def panel_tabel(df, fmt, best=None, baris_dasar=()):
    panel(f'<div class="tscroll">{tabel_html(df, fmt, best, baris_dasar)}</div>')


# ------------------------------------------------------------------ grafik Plotly
def tema(fig, h=420, atas=86):
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#CFC9B8", size=12), margin=dict(l=10, r=10, t=atas, b=10),
        xaxis=dict(gridcolor="rgba(255,255,255,.05)", zeroline=False, linecolor="rgba(212,175,55,.25)"),
        yaxis=dict(gridcolor="rgba(255,255,255,.05)", zeroline=False, linecolor="rgba(212,175,55,.25)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#14141A", bordercolor=EMAS, font_color=GADING))
    return fig


def judul(fig, teks):
    fig.update_layout(title=dict(text=teks, font=JUDUL_GRAFIK, x=0, xanchor="left", y=0.97, yanchor="top"))


def tampil(fig, wadah=None):
    """Tampilkan grafik tanpa toolbar Plotly (toolbar menabrak judul di layar HP). `wadah` = kolom tujuan."""
    (wadah or st).plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def candle(d, waktu_prediksi, waktu_target=None, h=430):
    fig = go.Figure(go.Candlestick(
        x=d.waktu, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="BTCUSDT",
        increasing=dict(line=dict(color=HIJAU), fillcolor="rgba(61,220,151,.75)"),
        decreasing=dict(line=dict(color=MERAH), fillcolor="rgba(255,92,108,.75)")))
    fig.add_shape(type="line", x0=waktu_prediksi, x1=waktu_prediksi, y0=0, y1=1, yref="paper",
                  line=dict(color=EMAS2, width=1.4, dash="dot"))
    fig.add_annotation(x=waktu_prediksi, y=1.0, yref="paper", text="◆ saat prediksi", showarrow=False,
                       font=dict(color=EMAS2, size=11), yanchor="bottom")
    if waktu_target is not None:
        fig.add_vrect(x0=waktu_target - pd.Timedelta(minutes=30), x1=waktu_target + pd.Timedelta(minutes=30),
                      fillcolor="rgba(212,175,55,.10)", line_width=0)
    fig.update_layout(xaxis_rangeslider_visible=False, showlegend=False)
    return tema(fig, h, atas=40)


def bar_horizontal(nilai, label, judul_teks, warna="tanda", h=400):
    """Bar horizontal terurut. warna='tanda' (hijau/merah menurut tanda) atau 'emas' (gradasi emas)."""
    import numpy as np
    o = np.argsort(np.abs(nilai))
    x, y = np.asarray(nilai)[o], [label[i] for i in o]
    if warna == "tanda":
        marker = dict(color=[HIJAU if v > 0 else MERAH for v in x])
    else:
        marker = dict(color=x, colorscale=[[0, "#6b5513"], [1, "#F1D98A"]])
    fig = go.Figure(go.Bar(x=x, y=y, orientation="h", marker=marker))
    judul(fig, judul_teks)
    if warna == "tanda":
        fig.add_vline(x=0, line=dict(color="rgba(255,255,255,.3)"))
    return tema(fig, h, atas=56)