import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# ==============================================================================
# 1. KONFIGURASI HALAMAN & GAYA VISUAL (FONT DM SANS BOLD + 100% BIRU + KOTAK)
# ==============================================================================
st.set_page_config(
    page_title="Klasifikasi Material Berdasarkan Sifat Fisis",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,500;0,9..40,600;0,9..40,700;0,9..40,800;1,9..40,500&display=swap');

    :root {
        --primary-color: #2563EB !important;
    }

    header[data-testid="stHeader"], footer {
        display: none !important;
    }

    .block-container {
        padding-top: 1.8rem !important;
        padding-bottom: 3rem !important;
        max-width: 1240px !important;
    }

    html, body, [class*="css"], .stApp, p, span, div, label, input, select, textarea, th, td, button {
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        font-weight: 600 !important;
        font-synthesis: none !important;
    }

    .stApp {
        background-color: #F2F7FD;
        color: #0F172A;
    }

    div[data-baseweb="select"] > div {
        border-color: #93C5FD !important;
        border-radius: 12px !important;
        background-color: #FFFFFF !important;
    }
    div[data-baseweb="select"] > div:focus-within {
        border-color: #2563EB !important;
        box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.2) !important;
    }
    span[data-baseweb="tag"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
    }
    button[data-baseweb="tab"] {
        font-weight: 700 !important;
        color: #475569 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #1D4ED8 !important;
        border-bottom-color: #2563EB !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #2563EB !important;
    }

    .hero-wrapper {
        background: linear-gradient(135deg, #1E3A8A 0%, #1D4ED8 55%, #3B82F6 100%);
        border-radius: 26px;
        padding: 3rem 2.2rem;
        text-align: center;
        margin-bottom: 1.4rem;
        box-shadow: 0 18px 40px rgba(29, 78, 216, 0.16);
    }

    .hero-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.35);
        color: #FFFFFF !important;
        font-size: 0.88rem;
        font-weight: 700 !important;
        padding: 0.45rem 1.2rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }

    .hero-title {
        font-size: clamp(2.15rem, 4.2vw, 3.25rem);
        font-weight: 800 !important;
        color: #FFFFFF !important;
        line-height: 1.16;
        margin-bottom: 0.85rem;
        letter-spacing: -0.02em;
    }

    .hero-desc {
        font-size: 1.04rem;
        font-weight: 600 !important;
        color: #E0F2FE !important;
        max-width: 760px;
        margin: 0 auto 1.35rem auto;
        line-height: 1.65;
    }

    .hero-tags {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 0.6rem;
    }

    .hero-tag-item {
        background: rgba(15, 23, 42, 0.25);
        color: #FFFFFF !important;
        font-size: 0.85rem;
        font-weight: 700 !important;
        padding: 0.38rem 0.95rem;
        border-radius: 10px;
    }

    div[data-testid="stHorizontalBlock"] .stButton > button {
        width: 100%;
        border-radius: 12px !important;
        padding: 0.68rem 0.75rem !important;
        font-size: 0.94rem !important;
        font-weight: 700 !important;
        border: 1.5px solid #BFDBFE !important;
        background-color: #FFFFFF !important;
        color: #1E3A8A !important;
        box-shadow: 0 3px 10px rgba(30, 58, 138, 0.04) !important;
    }

    div[data-testid="stHorizontalBlock"] .stButton > button:hover {
        background-color: #EFF6FF !important;
        border-color: #2563EB !important;
    }

    div[data-testid="stHorizontalBlock"] .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        border-color: #1E3A8A !important;
        box-shadow: 0 8px 20px rgba(37, 99, 235, 0.24) !important;
    }

    .section-box {
        background: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-left: 5px solid #1D4ED8;
        border-radius: 16px;
        padding: 1rem 1.35rem;
        margin: 1.2rem 0 1rem 0;
        box-shadow: 0 4px 14px rgba(30, 58, 138, 0.03);
    }

    .section-box-title {
        font-size: 1.28rem;
        font-weight: 800 !important;
        color: #1E3A8A;
        margin: 0;
    }

    .section-box-sub {
        font-size: 0.93rem;
        font-weight: 600 !important;
        color: #475569;
        margin-top: 0.2rem;
    }

    .blue-card {
        background: #FFFFFF;
        border: 1px solid #DBEAFE;
        border-radius: 18px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 6px 20px rgba(30, 58, 138, 0.04);
        margin-bottom: 1rem;
        height: 100%;
    }

    .compare-card {
        background: linear-gradient(180deg, #EFF6FF 0%, #FFFFFF 100%);
        border: 1.5px solid #93C5FD;
        border-radius: 18px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 0.8rem;
    }

    .kpi-label {
        font-size: 0.82rem;
        font-weight: 700 !important;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .kpi-num {
        font-size: 1.95rem;
        font-weight: 800 !important;
        color: #1D4ED8;
        margin: 0.25rem 0;
    }

    .kpi-sub {
        font-size: 0.89rem;
        font-weight: 600 !important;
        color: #64748B;
    }

    .cat-card {
        background: #FFFFFF;
        border: 1px solid #BFDBFE;
        border-top: 4px solid #2563EB;
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 4px 14px rgba(30, 58, 138, 0.03);
    }

    .cat-title {
        font-size: 1.12rem;
        font-weight: 800 !important;
        color: #1E3A8A;
        margin-bottom: 0.4rem;
    }

    .cat-body {
        font-size: 0.93rem;
        font-weight: 600 !important;
        color: #334155;
        line-height: 1.6;
    }

    .info-banner {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 5px solid #2563EB;
        padding: 1rem 1.25rem;
        border-radius: 14px;
        color: #1E3A8A;
        font-size: 0.94rem;
        font-weight: 600 !important;
        margin-bottom: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. GENERATOR 200 DATASET MATERIAL REALISTIS (TANPA TANDA GARIS BAWAH _)
# ==============================================================================
CATEGORY_INFO = {
    "Logam": {
        "ciri": "Berat, mengilap, ulet (bisa ditempa), penghantar listrik & panas yang sangat baik.",
        "contoh": "Baja Karbon, Aluminium, Tembaga, Titanium",
        "densitas": "2.7 – 8.9 g/cm³",
        "leleh": "650 – 1660 °C"
    },
    "Polimer": {
        "ciri": "Ringan, mudah dibentuk, isolator listrik, dan titik leleh relatif rendah.",
        "contoh": "HDPE, Polikarbonat, Nilon, Akrilik (PMMA)",
        "densitas": "0.9 – 1.4 g/cm³",
        "leleh": "130 – 270 °C"
    },
    "Keramik": {
        "ciri": "Sangat keras, tahan suhu tinggi, tahan korosi, namun bersifat getas.",
        "contoh": "Alumina, Silikon Karbida, Zirkonia, Porselen",
        "densitas": "2.4 – 5.7 g/cm³",
        "leleh": "1400 – 2730 °C"
    },
    "Komposit": {
        "ciri": "Gabungan dua atau lebih bahan untuk menghasilkan rasio kuat-terhadap-berat tinggi.",
        "contoh": "Serat Karbon (CFRP), Fiberglass (GFRP), Beton",
        "densitas": "1.5 – 2.5 g/cm³",
        "leleh": "300 – 1200 °C"
    },
    "Semikonduktor": {
        "ciri": "Daya hantar listrik berada di antara konduktor dan isolator, sensitif terhadap suhu.",
        "contoh": "Silikon Kristal (Si), Germanium, Galium Arsenida",
        "densitas": "2.3 – 5.3 g/cm³",
        "leleh": "938 – 1414 °C"
    },
    "Elastomer": {
        "ciri": "Sangat elastis, mampu meregang berulang kali dan kembali ke bentuk semula.",
        "contoh": "Karet Alam, Silikon Karet, Neoprena, Poliuretan",
        "densitas": "0.9 – 1.3 g/cm³",
        "leleh": "120 – 220 °C"
    },
    "Kaca & Amorf": {
        "ciri": "Struktur atom tidak beraturan (amorf), transparan, keras, dan isolator termal.",
        "contoh": "Kaca Borosilikat, Kaca Soda-Kapur, Kuarsa Lebur",
        "densitas": "2.2 – 2.6 g/cm³",
        "leleh": "700 – 1600 °C"
    },
    "Biomaterial": {
        "ciri": "Kompatibel dengan jaringan tubuh makhluk hidup, tidak beracun, dan stabil.",
        "contoh": "Hidroksiapatit, PLA Medis, Kolagen Sintetis",
        "densitas": "1.1 – 3.1 g/cm³",
        "leleh": "160 – 1100 °C"
    },
    "Material Magnetik": {
        "ciri": "Merespons kuat medan magnet luar dan mampu mempertahankan kemagnetan.",
        "contoh": "Neodimium (NdFeB), Ferit Keras, Baja Silikon",
        "densitas": "4.8 – 7.7 g/cm³",
        "leleh": "1100 – 1500 °C"
    },
    "Refraktori": {
        "ciri": "Tahan panas ekstrem di atas 2000 °C tanpa mengalami deformasi struktur.",
        "contoh": "Tungsten (Wolfram), Molibdenum, Grafit Teknis",
        "densitas": "2.2 – 19.3 g/cm³",
        "leleh": "2620 – 3650 °C"
    }
}

@st.cache_data
def generate_200_materials() -> pd.DataFrame:
    np.random.seed(42)
    seeds = [
        ("Baja Karbon AISI 1045", "Logam", 7.85, 6.2, 50.0, 205.0, 1450, 180, 0.92, 0.00, 1.2, 2.1),
        ("Aluminium 6061", "Logam", 2.70, 25.0, 167.0, 69.0, 650, 95, 0.90, 0.00, 2.8, 8.2),
        ("Tembaga Elektrolitik", "Logam", 8.96, 58.0, 398.0, 117.0, 1085, 50, 0.95, 0.00, 9.5, 3.8),
        ("Polietilena (HDPE)", "Polimer", 0.95, 1e-15, 0.48, 1.1, 130, 5, 0.12, 0.25, 1.6, 1.9),
        ("Polikarbonat (PC)", "Polimer", 1.20, 1e-16, 0.20, 2.4, 265, 18, 0.20, 0.88, 4.2, 5.5),
        ("Alumina (Al2O3)", "Keramik", 3.95, 1e-14, 30.0, 370.0, 2072, 1600, 0.15, 0.05, 18.0, 7.5),
        ("Silikon Karbida (SiC)", "Keramik", 3.21, 1e-4, 120.0, 410.0, 2730, 2400, 0.30, 0.00, 25.0, 9.2),
        ("Serat Karbon (CFRP)", "Komposit", 1.55, 0.05, 7.0, 135.0, 350, 85, 0.28, 0.00, 48.0, 24.0),
        ("Fiberglass (GFRP)", "Komposit", 1.85, 1e-13, 0.35, 26.0, 300, 45, 0.18, 0.20, 8.5, 4.6),
        ("Silikon Kristal (Si)", "Semikonduktor", 2.33, 4.3e-4, 149.0, 130.0, 1414, 950, 0.68, 0.00, 55.0, 32.0),
        ("Galium Arsenida (GaAs)", "Semikonduktor", 5.32, 1e-6, 55.0, 85.0, 1238, 720, 0.65, 0.00, 120.0, 45.0),
        ("Karet Silikon Medis", "Elastomer", 1.15, 1e-15, 0.22, 0.05, 200, 3, 0.10, 0.35, 12.0, 4.1),
        ("Karet Alam Vulkanisat", "Elastomer", 0.93, 1e-14, 0.15, 0.02, 140, 2, 0.08, 0.00, 2.4, 1.5),
        ("Kaca Borosilikat", "Kaca & Amorf", 2.23, 1e-15, 1.14, 64.0, 820, 550, 0.22, 0.94, 3.2, 1.4),
        ("Kuarsa Lebur (Fused Silica)", "Kaca & Amorf", 2.20, 1e-16, 1.38, 72.0, 1600, 620, 0.25, 0.96, 19.0, 5.2),
        ("Hidroksiapatit (HA)", "Biomaterial", 3.16, 1e-12, 1.25, 110.0, 1100, 480, 0.14, 0.05, 65.0, 8.9),
        ("Asam Polilaktat (PLA)", "Biomaterial", 1.24, 1e-15, 0.13, 3.5, 175, 16, 0.18, 0.60, 4.5, 2.2),
        ("Magnet Neodimium (NdFeB)", "Material Magnetik", 7.50, 0.67, 9.0, 160.0, 1180, 580, 0.82, 0.00, 75.0, 29.0),
        ("Barium Ferit (BaFe12O19)", "Material Magnetik", 4.90, 1e-6, 4.2, 150.0, 1350, 700, 0.25, 0.00, 6.8, 4.4),
        ("Tungsten Murni (W)", "Refraktori", 19.25, 18.2, 173.0, 411.0, 3422, 350, 0.89, 0.00, 42.0, 18.5),
    ]

    rows = []
    for i in range(200):
        s = seeds[i % len(seeds)]
        batch = (i // len(seeds)) + 1
        noise = lambda sc: np.random.normal(1.0, sc)

        nama = f"{s[0]} #{i+1:03d}" if batch > 1 else s[0]
        dens = round(max(0.2, s[2] * noise(0.035)), 3)
        k_lis = max(1e-18, s[3] * noise(0.07))
        k_ter = round(max(0.05, s[4] * noise(0.05)), 2)
        mod_e = round(max(0.01, s[5] * noise(0.045)), 2)
        leleh = int(max(90, s[6] * noise(0.025)))
        keras = int(max(2, s[7] * noise(0.05)))
        kilap = round(float(np.clip(s[8] + np.random.normal(0, 0.025), 0.0, 1.0)), 2)
        transp = round(float(np.clip(s[9] + np.random.normal(0, 0.025), 0.0, 1.0)), 2)
        harga = round(max(0.2, s[10] * noise(0.06)), 2)
        co2 = round(max(0.1, s[11] * noise(0.06)), 2)

        sifat_listrik = (
            "Konduktor Baik" if k_lis > 1.0
            else "Semikonduktor" if k_lis > 1e-7
            else "Isolator"
        )
        tampilan = (
            "Transparan" if transp > 0.7
            else "Kilap Logam" if kilap > 0.6
            else "Buram / Doff"
        )

        rows.append({
            "Kode Sampel": f"MAT-{i+1:03d}",
            "Nama Material": nama,
            "Golongan": s[1],
            "Densitas (g/cm³)": dens,
            "Konduktivitas Listrik (MS/m)": k_lis,
            "Konduktivitas Termal (W/m·K)": k_ter,
            "Modulus Young (GPa)": mod_e,
            "Titik Leleh (°C)": leleh,
            "Kekerasan (HV)": keras,
            "Indeks Kilap": kilap,
            "Transparansi": transp,
            "Sifat Listrik": sifat_listrik,
            "Tampilan Visual": tampilan,
            "Estimasi Harga (USD/kg)": harga,
            "Jejak Karbon (kg CO2/kg)": co2,
        })

    return pd.DataFrame(rows)


if "df_mat" not in st.session_state:
    st.session_state.df_mat = generate_200_materials()
if "active_menu" not in st.session_state:
    st.session_state.active_menu = "Beranda"
if "mode_impor" not in st.session_state:
    st.session_state.mode_impor = "Gabungkan dengan dataset aktif"
if "sumber_kamera" not in st.session_state:
    st.session_state.sumber_kamera = "Kamera Webcam Langsung"

df = st.session_state.df_mat

# ==============================================================================
# 3. HERO BANNER MODERN & TOMBOL NAVIGASI TERPUSAT
# ==============================================================================
st.markdown("""
<div class="hero-wrapper">
    <div class="hero-pill">Laboratorium Virtual Fisika Material • Azkia, Thalita, Hytalita Fisika B</div>
    <div class="hero-title">Klasifikasi Material Berdasarkan Sifat Fisis</div>
    <div class="hero-desc">
        Platform pembelajaran interaktif untuk mengenali dan mengelompokkan 10 golongan material secara natural
        melalui massa jenis, daya hantar panas, kelistrikan, kekakuan mekanik, serta analisis kamera visual.
    </div>
    <div class="hero-tags">
        <span class="hero-tag-item">200 Spesimen Referensi</span>
        <span class="hero-tag-item">10 Golongan Material</span>
        <span class="hero-tag-item">Model Kristal 3D Interaktif</span>
        <span class="hero-tag-item">Simulasi Archimedes & Kamera</span>
    </div>
</div>
""", unsafe_allow_html=True)

menu_items = ["Beranda", "Data Material", "Klasifikasi", "Visual & Kamera", "Simulasi & Grafik", "Panduan & About Us"]
nav_cols = st.columns(len(menu_items))
for idx, item_name in enumerate(menu_items):
    with nav_cols[idx]:
        btn_type = "primary" if st.session_state.active_menu == item_name else "secondary"
        if st.button(item_name, key=f"nav_{item_name}", type=btn_type, use_container_width=True):
            st.session_state.active_menu = item_name
            st.rerun()

menu = st.session_state.active_menu
st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 1: BERANDA
# ==============================================================================
if menu == "Beranda":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f'<div class="blue-card"><div class="kpi-label">Total Spesimen</div><div class="kpi-num">{len(df)} Data</div><div class="kpi-sub">Dataset aktif siap uji</div></div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="blue-card"><div class="kpi-label">Golongan Material</div><div class="kpi-num">10 Kelas</div><div class="kpi-sub">Klasifikasi fisika lengkap</div></div>', unsafe_allow_html=True)
    with k3:
        st.markdown('<div class="blue-card"><div class="kpi-label">Parameter Fisis</div><div class="kpi-num">10 Sifat</div><div class="kpi-sub">Termal, listrik, optik, mekanik</div></div>', unsafe_allow_html=True)
    with k4:
        st.markdown('<div class="blue-card"><div class="kpi-label">Input Data Mandiri</div><div class="kpi-num">CSV / XLSX</div><div class="kpi-sub">Mendukung data praktikum</div></div>', unsafe_allow_html=True)

    # FITUR PERBANDINGAN CEPAT DI BERANDA
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Perbandingan Cepat Antar Material (Head-to-Head)</div>
        <div class="section-box-sub">Pilih dua spesimen berbeda untuk langsung membandingkan densitas, titik leleh, kekakuan, dan daya hantar panasnya.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        pilih_a, pilih_b = st.columns(2)
        daftar_mat = df["Nama Material"].tolist()
        with pilih_a:
            mat_a_nama = st.selectbox("Material Pertama (A):", daftar_mat, index=0, key="home_cmp_a")
        with pilih_b:
            mat_b_nama = st.selectbox("Material Kedua (B):", daftar_mat, index=3, key="home_cmp_b")

        row_a = df[df["Nama Material"] == mat_a_nama].iloc[0]
        row_b = df[df["Nama Material"] == mat_b_nama].iloc[0]

        ca, cb = st.columns(2)
        with ca:
            st.markdown(f"""
            <div class="compare-card">
                <div class="kpi-label">Spesimen A • {row_a['Golongan']}</div>
                <div class="cat-title" style="font-size:1.25rem;margin-top:0.2rem;">{row_a['Nama Material']}</div>
                <div class="cat-body">
                    Densitas: <b>{row_a['Densitas (g/cm³)']} g/cm³</b><br>
                    Konduktivitas Termal: <b>{row_a['Konduktivitas Termal (W/m·K)']} W/m·K</b><br>
                    Modulus Young: <b>{row_a['Modulus Young (GPa)']} GPa</b><br>
                    Titik Leleh: <b>{row_a['Titik Leleh (°C)']} °C</b> • Sifat: <b>{row_a['Sifat Listrik']}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)
        with cb:
            st.markdown(f"""
            <div class="compare-card">
                <div class="kpi-label">Spesimen B • {row_b['Golongan']}</div>
                <div class="cat-title" style="font-size:1.25rem;margin-top:0.2rem;">{row_b['Nama Material']}</div>
                <div class="cat-body">
                    Densitas: <b>{row_b['Densitas (g/cm³)']} g/cm³</b><br>
                    Konduktivitas Termal: <b>{row_b['Konduktivitas Termal (W/m·K)']} W/m·K</b><br>
                    Modulus Young: <b>{row_b['Modulus Young (GPa)']} GPa</b><br>
                    Titik Leleh: <b>{row_b['Titik Leleh (°C)']} °C</b> • Sifat: <b>{row_b['Sifat Listrik']}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)

        ringan_winner = mat_a_nama if row_a["Densitas (g/cm³)"] < row_b["Densitas (g/cm³)"] else mat_b_nama
        kaku_winner = mat_a_nama if row_a["Modulus Young (GPa)"] > row_b["Modulus Young (GPa)"] else mat_b_nama
        panas_winner = mat_a_nama if row_a["Titik Leleh (°C)"] > row_b["Titik Leleh (°C)"] else mat_b_nama
        st.info(f"**Ringkasan Perbandingan:** Lebih ringan: **{ringan_winner}** | Lebih kaku: **{kaku_winner}** | Lebih tahan panas: **{panas_winner}**")

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Visualisasi Struktur 3D & Kurva Sebaran 10 Golongan</div>
        <div class="section-box-sub">Putar model kisi kristal 3D dengan mouse dan amati sebaran jumlah spesimen pada kurva di sampingnya.</div>
    </div>
    """, unsafe_allow_html=True)

    col_3d, col_curve = st.columns([1, 1.35])
    with col_3d:
        with st.container(border=True):
            struktur = st.selectbox("Pilih Model Kisi 3D Interaktif:", [
                "Kubus Berpusat Badan (BCC — Logam)",
                "Rantai Polimer Fleksibel",
                "Kisi Kristal Ionik (Keramik)"
            ])
            if "BCC" in struktur:
                pts = np.array([
                    [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1],
                    [0.5, 0.5, 0.5]
                ])
                warna_titik = ["#2563EB"] * 8 + ["#1E3A8A"]
            elif "Polimer" in struktur:
                t = np.linspace(0, 4 * np.pi, 18)
                pts = np.column_stack([np.cos(t) * 0.4 + 0.5, np.sin(t) * 0.4 + 0.5, np.linspace(0, 1.5, 18)])
                warna_titik = ["#3B82F6"] * 18
            else:
                grid = [(x, y, z) for x in [0, 0.5, 1] for y in [0, 0.5, 1] for z in [0, 0.5, 1]]
                pts = np.array(grid)
                warna_titik = ["#1D4ED8" if (i % 2 == 0) else "#93C5FD" for i in range(len(pts))]

            fig_3d = go.Figure(data=[go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="markers",
                marker=dict(size=10, color=warna_titik, opacity=0.95, line=dict(width=1.5, color="#FFFFFF"))
            )])
            fig_3d.update_layout(
                height=320, margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor="white",
                font=dict(family="DM Sans", size=12),
                scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z")
            )
            st.plotly_chart(fig_3d, use_container_width=True)

    with col_curve:
        with st.container(border=True):
            dist_df = df["Golongan"].value_counts().reset_index()
            dist_df.columns = ["Golongan", "Jumlah Sampel"]
            fig_area = px.area(
                dist_df, x="Golongan", y="Jumlah Sampel", markers=True,
                title="Kurva Distribusi Spesimen per Golongan Material"
            )
            fig_area.update_traces(line_color="#1D4ED8", line_width=3, fillcolor="rgba(37, 99, 235, 0.16)", line_shape="spline")
            fig_area.update_layout(
                height=395, plot_bgcolor="white", paper_bgcolor="white",
                font=dict(family="DM Sans", size=12),
                xaxis_title="", yaxis_title="Jumlah Sampel"
            )
            st.plotly_chart(fig_area, use_container_width=True)

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Mengenal 10 Golongan Material Berdasarkan Sifat Fisis</div>
        <div class="section-box-sub">Ringkasan ciri utama, contoh benda sehari-hari, rentang densitas, dan titik leleh setiap golongan.</div>
    </div>
    """, unsafe_allow_html=True)

    cat_items = list(CATEGORY_INFO.items())
    for row_start in range(0, len(cat_items), 2):
        c_left, c_right = st.columns(2)
        for idx_col, col_box in enumerate([c_left, c_right]):
            if row_start + idx_col < len(cat_items):
                nama_gol, detail = cat_items[row_start + idx_col]
                with col_box:
                    st.markdown(f"""
                    <div class="cat-card">
                        <div class="cat-title">{nama_gol}</div>
                        <div class="cat-body">
                            {detail['ciri']}<br>
                            <b>Contoh:</b> {detail['contoh']} •
                            <b>Densitas:</b> {detail['densitas']} •
                            <b>Titik Leleh:</b> {detail['leleh']}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Panduan Singkat & Lisensi Dataset</div>
        <div class="section-box-sub">Langkah penggunaan aplikasi serta atribusi sumber data fisika material.</div>
    </div>
    """, unsafe_allow_html=True)

    p_col, l_col = st.columns(2)
    with p_col:
        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">Panduan Cepat Penggunaan</div>
            <div class="cat-body">
                1. Buka menu <b>Data Material</b> untuk melihat 200 sampel bawaan atau mengunggah file CSV/Excel Anda.<br>
                2. Gunakan menu <b>Klasifikasi</b> untuk memasukkan angka sifat fisis atau memilih kebutuhan proyek.<br>
                3. Gunakan menu <b>Simulasi & Grafik</b> untuk melihat visualisasi bejana Archimedes & grafik radar.
            </div>
        </div>
        """, unsafe_allow_html=True)
    with l_col:
        st.markdown("""
        <div class="blue-card">
            <div class="cat-title">Lisensi & Sumber Rujukan Data</div>
            <div class="cat-body">
                Dataset disusun untuk tujuan edukasi di bawah lisensi terbuka <b>Creative Commons Attribution 4.0 (CC BY 4.0)</b>.
                Rentang nilai fisis mengacu pada standar publikasi ilmiah dari <b>Materials Project</b> (CC BY 4.0),
                <b>NIST Materials Data Repository</b> (Public Domain), <b>MatWeb</b>, dan <b>ASM Handbook</b>.
            </div>
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 2: DATA MATERIAL
# ==============================================================================
elif menu == "Data Material":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Database 200+ Material & Impor Data Mandiri</div>
        <div class="section-box-sub">Jelajahi dataset referensi, unduh template Excel/CSV, atau unggah hasil praktikum Anda sendiri.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        t_lihat, t_unggah, t_tambah = st.tabs(["Jelajahi Data", "Unggah Excel / CSV Sendiri", "Tambah Sampel Manual"])

        with t_lihat:
            f1, f2, f3 = st.columns([1.4, 1, 1])
            with f1:
                q_nama = st.text_input("Cari nama material:", placeholder="Misal: Baja, Kaca, Silikon, Karet...")
            with f2:
                f_gol = st.multiselect("Filter Golongan:", list(CATEGORY_INFO.keys()), default=list(CATEGORY_INFO.keys()))
            with f3:
                f_lis = st.selectbox("Sifat Kelistrikan:", ["Semua", "Konduktor Baik", "Semikonduktor", "Isolator"])

            df_sub = df[df["Golongan"].isin(f_gol)]
            if q_nama:
                df_sub = df_sub[df_sub["Nama Material"].str.contains(q_nama, case=False, na=False)]
            if f_lis != "Semua":
                df_sub = df_sub[df_sub["Sifat Listrik"] == f_lis]

            st.dataframe(df_sub, use_container_width=True, height=400, hide_index=True)

            d1, d2, d3 = st.columns(3)
            with d1:
                st.download_button("Unduh CSV", df_sub.to_csv(index=False).encode("utf-8"), "data-klasifikasi-material.csv", "text/csv", use_container_width=True)
            with d2:
                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                    df_sub.to_excel(writer, index=False, sheet_name="Material")
                st.download_button("Unduh Template Excel (.xlsx)", buf.getvalue(), "template-material-200.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
            with d3:
                if st.button("Reset ke 200 Data Bawaan", use_container_width=True):
                    st.session_state.df_mat = generate_200_materials()
                    st.rerun()

        with t_unggah:
            st.markdown('<div class="info-banner">Unggah file <b>.csv</b> atau <b>.xlsx</b> dengan kolom minimal: <b>Nama Material</b>, <b>Golongan</b>, <b>Densitas (g/cm³)</b>, <b>Konduktivitas Termal (W/m·K)</b>, <b>Modulus Young (GPa)</b>, dan <b>Titik Leleh (°C)</b>.</div>', unsafe_allow_html=True)
            file_up = st.file_uploader("Pilih file Excel atau CSV Anda", type=["csv", "xlsx"])
            if file_up is not None:
                try:
                    new_df = pd.read_csv(file_up) if file_up.name.endswith(".csv") else pd.read_excel(file_up)
                    defaults = {
                        "Kode Sampel": [f"USR-{i+1:03d}" for i in range(len(new_df))],
                        "Konduktivitas Listrik (MS/m)": 1e-10,
                        "Kekerasan (HV)": 120,
                        "Indeks Kilap": 0.35,
                        "Transparansi": 0.1,
                        "Sifat Listrik": "Isolator",
                        "Tampilan Visual": "Buram / Doff",
                        "Estimasi Harga (USD/kg)": 5.0,
                        "Jejak Karbon (kg CO2/kg)": 3.0,
                    }
                    for k_col, v_def in defaults.items():
                        if k_col not in new_df.columns:
                            new_df[k_col] = v_def
                    st.dataframe(new_df.head(), use_container_width=True, hide_index=True)

                    st.markdown("**Pilihan Impor Data:**")
                    b_imp1, b_imp2 = st.columns(2)
                    with b_imp1:
                        if st.button("Gabungkan dengan dataset aktif", key="btn_imp_gabung", type="primary" if st.session_state.mode_impor == "Gabungkan dengan dataset aktif" else "secondary", use_container_width=True):
                            st.session_state.mode_impor = "Gabungkan dengan dataset aktif"
                            st.rerun()
                    with b_imp2:
                        if st.button("Ganti seluruh dataset dengan file ini", key="btn_imp_ganti", type="primary" if st.session_state.mode_impor == "Ganti seluruh dataset dengan file ini" else "secondary", use_container_width=True):
                            st.session_state.mode_impor = "Ganti seluruh dataset dengan file ini"
                            st.rerun()

                    if st.button("Terapkan Dataset Sekarang", type="primary"):
                        st.session_state.df_mat = pd.concat([df, new_df], ignore_index=True) if st.session_state.mode_impor.startswith("Gabungkan") else new_df
                        st.success(f"Berhasil! Dataset aktif kini berjumlah {len(st.session_state.df_mat)} sampel.")
                        st.rerun()
                except Exception as err:
                    st.error(f"Terjadi kesalahan saat membaca file: {err}")

        with t_tambah:
            with st.form("tambah_satu"):
                c1, c2 = st.columns(2)
                with c1:
                    m_nama = st.text_input("Nama Material", "Perunggu Timah")
                    m_gol = st.selectbox("Golongan", list(CATEGORY_INFO.keys()))
                    m_dens = st.number_input("Densitas (g/cm³)", 0.1, 25.0, 8.7)
                    m_term = st.number_input("Konduktivitas Termal (W/m·K)", 0.05, 500.0, 65.0)
                with c2:
                    m_mod = st.number_input("Modulus Young (GPa)", 0.01, 600.0, 112.0)
                    m_leleh = st.number_input("Titik Leleh (°C)", 50, 4000, 960)
                    m_keras = st.number_input("Kekerasan (HV)", 1, 3000, 135)
                    m_kilap = st.slider("Indeks Kilap (0 - 1)", 0.0, 1.0, 0.88)
                if st.form_submit_button("Simpan Material Baru"):
                    row_baru = pd.DataFrame([{
                        "Kode Sampel": f"MAT-{len(df)+1:03d}",
                        "Nama Material": m_nama,
                        "Golongan": m_gol,
                        "Densitas (g/cm³)": m_dens,
                        "Konduktivitas Listrik (MS/m)": 12.0 if m_gol == "Logam" else 1e-12,
                        "Konduktivitas Termal (W/m·K)": m_term,
                        "Modulus Young (GPa)": m_mod,
                        "Titik Leleh (°C)": m_leleh,
                        "Kekerasan (HV)": m_keras,
                        "Indeks Kilap": m_kilap,
                        "Transparansi": 0.0,
                        "Sifat Listrik": "Konduktor Baik" if m_gol == "Logam" else "Isolator",
                        "Tampilan Visual": "Kilap Logam" if m_kilap > 0.6 else "Buram / Doff",
                        "Estimasi Harga (USD/kg)": 8.0,
                        "Jejak Karbon (kg CO2/kg)": 4.5,
                    }])
                    st.session_state.df_mat = pd.concat([df, row_baru], ignore_index=True)
                    st.success(f"Material {m_nama} berhasil ditambahkan!")
                    st.rerun()

# ==============================================================================
# HALAMAN 3: KLASIFIKASI
# ==============================================================================
elif menu == "Klasifikasi":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Klasifikasi Otomatis Berdasarkan Pengukuran Sifat Fisis</div>
        <div class="section-box-sub">Atur parameter pengukuran fisis untuk mengidentifikasi golongan material beserta spesimen paling mirip.</div>
    </div>
    """, unsafe_allow_html=True)

    fitur = ["Densitas (g/cm³)", "Konduktivitas Termal (W/m·K)", "Modulus Young (GPa)", "Titik Leleh (°C)", "Kekerasan (HV)", "Indeks Kilap"]
    X = df[fitur].fillna(0)
    y = df["Golongan"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    col_kiri, col_kanan = st.columns([1.05, 1])
    with col_kiri:
        with st.container(border=True):
            model_pilihan = st.selectbox("Metode Klasifikasi:", ["Random Forest (Akurasi Tinggi)", "K-Nearest Neighbors (Kemiripan Tetangga)"])
            clf = RandomForestClassifier(n_estimators=120, random_state=42) if model_pilihan.startswith("Random") else KNeighborsClassifier(n_neighbors=5)
            clf.fit(X_train, y_train)
            akurasi = accuracy_score(y_test, clf.predict(X_test)) * 100

            st.markdown("**Parameter Sifat Fisis Benda:**")
            v_dens = st.slider("Densitas / Massa Jenis (g/cm³)", 0.5, 20.0, 2.7, 0.05)
            v_term = st.slider("Konduktivitas Termal (W/m·K)", 0.1, 400.0, 165.0, 1.0)
            v_mod = st.slider("Modulus Young / Kekakuan (GPa)", 0.02, 450.0, 70.0, 1.0)
            v_leleh = st.slider("Titik Leleh (°C)", 100, 3500, 650, 10)
            v_keras = st.slider("Kekerasan (HV)", 2, 2500, 95, 5)
            v_kilap = st.slider("Kilap Permukaan (0 = Doff, 1 = Mengilap)", 0.0, 1.0, 0.88, 0.02)

    with col_kanan:
        sampel_uji = pd.DataFrame([[v_dens, v_term, v_mod, v_leleh, v_keras, v_kilap]], columns=fitur)
        hasil_gol = clf.predict(sampel_uji)[0]
        proba = clf.predict_proba(sampel_uji)[0]

        st.markdown(f"""
        <div class="hero-wrapper" style="padding:1.75rem;text-align:left;margin-bottom:1rem;">
            <div class="hero-pill" style="margin-bottom:0.5rem;">Akurasi Model Uji: {akurasi:.1f}%</div>
            <div style="font-size:0.95rem;color:#DBEAFE;">Golongan Material Terdeteksi:</div>
            <div style="font-size:2.2rem;font-weight:800;color:#FFFFFF;margin:0.2rem 0;">{hasil_gol}</div>
            <div style="font-size:0.92rem;color:#EFF6FF;">Keyakinan Prediksi: <b>{max(proba)*100:.1f}%</b></div>
        </div>
        """, unsafe_allow_html=True)

        with st.container(border=True):
            if hasil_gol in CATEGORY_INFO:
                st.info(f"**Penjelasan:** {CATEGORY_INFO[hasil_gol]['ciri']}")
            dists = np.linalg.norm((X - sampel_uji.values) / (X.std().replace(0, 1)), axis=1)
            top3 = df.iloc[np.argsort(dists)[:3]][["Nama Material", "Golongan", "Densitas (g/cm³)", "Titik Leleh (°C)"]]
            st.markdown("**3 Spesimen Paling Mirip di Database:**")
            st.dataframe(top3, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Rekomendasi Material Berdasarkan Kebutuhan Proyek</div>
        <div class="section-box-sub">Pilih kriteria desain yang diinginkan untuk menyaring kandidat material terbaik secara otomatis.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        kebutuhan = st.selectbox("Pilih Kebutuhan Desain:", [
            "Ringan, kuat, dan tidak mudah berkarat (Rangka sepeda / drone)",
            "Tahan panas sangat tinggi di atas 2000 °C (Tungku / nosel)",
            "Transparan, ringan, dan tidak mudah pecah (Pelindung wajah / lensa)",
            "Penghantar listrik terbaik untuk kabel dan komponen elektronik"
        ])
        if kebutuhan.startswith("Ringan"):
            rek = df[(df["Densitas (g/cm³)"] < 3.0) & (df["Modulus Young (GPa)"] > 25)].head(5)
        elif kebutuhan.startswith("Tahan panas"):
            rek = df[df["Titik Leleh (°C)"] > 2000].head(5)
        elif kebutuhan.startswith("Transparan"):
            rek = df[(df["Transparansi"] > 0.7) & (df["Densitas (g/cm³)"] < 2.5)].head(5)
        else:
            rek = df.sort_values("Konduktivitas Listrik (MS/m)", ascending=False).head(5)
        st.dataframe(rek[["Nama Material", "Golongan", "Densitas (g/cm³)", "Modulus Young (GPa)", "Titik Leleh (°C)"]], use_container_width=True, hide_index=True)

# ==============================================================================
# HALAMAN 4: VISUAL & KAMERA
# ==============================================================================
elif menu == "Visual & Kamera":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Klasifikasi Visual Menggunakan Kamera & Peta Sebaran Sifat Fisis</div>
        <div class="section-box-sub">Analisis kilap pantulan permukaan melalui kamera atau amati pemetaan antarparameter fisis.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        tab_cam, tab_map = st.tabs(["Uji Kamera & Foto Sampel", "Peta Sebaran 2D"])

        with tab_cam:
            st.markdown('<div class="info-banner">Gunakan kamera langsung atau unggah foto permukaan benda untuk mengecek tingkat kecerahan, pantulan kilap, dan komposisi warna RGB guna memperkirakan golongan material.</div>', unsafe_allow_html=True)

            st.markdown("**Pilih Sumber Gambar:**")
            c_s1, c_s2 = st.columns(2)
            with c_s1:
                if st.button("Kamera Webcam Langsung", key="btn_cam_live", type="primary" if st.session_state.sumber_kamera == "Kamera Webcam Langsung" else "secondary", use_container_width=True):
                    st.session_state.sumber_kamera = "Kamera Webcam Langsung"
                    st.rerun()
            with c_s2:
                if st.button("Unggah Foto Sampel", key="btn_cam_upload", type="primary" if st.session_state.sumber_kamera == "Unggah Foto Sampel" else "secondary", use_container_width=True):
                    st.session_state.sumber_kamera = "Unggah Foto Sampel"
                    st.rerun()

            berkas_img = st.camera_input("Arahkan sampel material ke kamera") if st.session_state.sumber_kamera.startswith("Kamera") else st.file_uploader("Pilih file gambar (.jpg / .png)", type=["jpg", "jpeg", "png"])

            if berkas_img is not None:
                img = Image.open(berkas_img).convert("RGB")
                arr = np.array(img, dtype=np.float32) / 255.0
                r_mean, g_mean, b_mean = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
                brightness = (r_mean + g_mean + b_mean) / 3.0
                specular = float(np.clip(arr.std() * 2.2, 0.0, 1.0))

                c_img, c_res = st.columns([1, 1.2])
                with c_img:
                    st.image(img, caption="Citra Sampel Uji", use_container_width=True)
                with c_res:
                    m1, m2 = st.columns(2)
                    m1.metric("Kecerahan Permukaan", f"{brightness*100:.1f}%")
                    m2.metric("Indeks Kilap Pantulan", f"{specular:.2f}")

                    if specular > 0.55 and brightness > 0.45:
                        est_gol = "Logam atau Material Magnetik"
                        ket = "Pantulan cahaya tinggi khas permukaan berikatan logam."
                    elif brightness > 0.72 and specular <= 0.55:
                        est_gol = "Keramik Putih, Kaca, atau Polimer Terang"
                        ket = "Permukaan cerah dengan hamburan cahaya merata."
                    else:
                        est_gol = "Polimer Gelap, Komposit Karbon, atau Elastomer"
                        ket = "Penyerapan cahaya dominan dengan pantulan difus rendah."

                    st.success(f"**Estimasi Golongan Visual:** {est_gol}")
                    st.write(ket)

                    rgb_df = pd.DataFrame({
                        "Kanal Warna": ["Merah (R)", "Hijau (G)", "Biru (B)"],
                        "Intensitas (%)": [round(r_mean * 100, 1), round(g_mean * 100, 1), round(b_mean * 100, 1)]
                    })
                    fig_rgb = px.bar(rgb_df, x="Kanal Warna", y="Intensitas (%)", color="Kanal Warna",
                                     color_discrete_sequence=["#1E3A8A", "#2563EB", "#60A5FA"])
                    fig_rgb.update_layout(height=230, showlegend=False, plot_bgcolor="white", paper_bgcolor="white", font=dict(family="DM Sans"))
                    st.plotly_chart(fig_rgb, use_container_width=True)

        with tab_map:
            kolom_num = ["Densitas (g/cm³)", "Konduktivitas Termal (W/m·K)", "Modulus Young (GPa)", "Titik Leleh (°C)", "Kekerasan (HV)"]
            sx, sy = st.columns(2)
            with sx:
                x_col = st.selectbox("Sumbu Horizontal (X):", kolom_num, index=0)
            with sy:
                y_col = st.selectbox("Sumbu Vertikal (Y):", kolom_num, index=2)

            fig_sc = px.scatter(
                df, x=x_col, y=y_col, color="Golongan", hover_name="Nama Material",
                log_x=True, log_y=True,
                color_discrete_sequence=px.colors.sequential.Blues_r,
                title=f"Peta Sebaran {x_col} terhadap {y_col}"
            )
            fig_sc.update_layout(height=480, plot_bgcolor="white", paper_bgcolor="white", font=dict(family="DM Sans"))
            st.plotly_chart(fig_sc, use_container_width=True)

# ==============================================================================
# HALAMAN 5: SIMULASI & GRAFIK (DENGAN VISUALISASI BEJANA ARCHIMEDES)
# ==============================================================================
elif menu == "Simulasi & Grafik":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Simulasi Fisika Material & Perbandingan Spesimen</div>
        <div class="section-box-sub">Simulasi visual daya apung Archimedes dalam bejana cairan, konduksi panas Fourier, dan perbandingan radar.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        t_apung, t_adu, t_panas = st.tabs(["Uji Daya Apung (Archimedes)", "Perbandingan Lengkap & Radar", "Konduksi Panas & Kekakuan"])

        with t_apung:
            col_ctrl, col_vis = st.columns([1, 1.15])
            with col_ctrl:
                mat_pilih = st.selectbox("Pilih Material Uji:", df["Nama Material"].tolist(), index=3)
                baris = df[df["Nama Material"] == mat_pilih].iloc[0]
                fluida = st.selectbox("Pilih Cairan Uji:", [
                    "Air Murni (1.00 g/cm³)",
                    "Air Laut (1.03 g/cm³)",
                    "Minyak Kelapa (0.85 g/cm³)",
                    "Gliserin (1.26 g/cm³)",
                    "Air Raksa / Merkuri (13.60 g/cm³)"
                ])
                vol_cm3 = st.slider("Volume Benda Uji (cm³):", 10, 500, 100, 10)

                rho_f = (
                    1.00 if "Air Murni" in fluida else
                    1.03 if "Air Laut" in fluida else
                    0.85 if "Minyak" in fluida else
                    1.26 if "Gliserin" in fluida else 13.60
                )
                rho_b = float(baris["Densitas (g/cm³)"])
                g = 9.8  # m/s^2
                massa_gram = rho_b * vol_cm3
                berat_n = (massa_gram / 1000.0) * g

                if rho_b < rho_f:
                    rasio_celup = rho_b / rho_f
                    status_apung = "TERAPUNG"
                    gaya_apung_n = berat_n
                    st.success(f"**STATUS: {status_apung}** — Densitas {mat_pilih} (**{rho_b} g/cm³**) lebih kecil dari cairan (**{rho_f} g/cm³**). Volume tercelup: **{rasio_celup*100:.1f}%**.")
                elif abs(rho_b - rho_f) < 0.02:
                    rasio_celup = 1.0
                    status_apung = "MELAYANG"
                    gaya_apung_n = berat_n
                    st.info(f"**STATUS: {status_apung}** — Densitas benda setara dengan cairan (**{rho_f} g/cm³**).")
                else:
                    rasio_celup = 1.0
                    status_apung = "TENGGELAM"
                    gaya_apung_n = ((rho_f * vol_cm3) / 1000.0) * g
                    st.warning(f"**STATUS: {status_apung}** — Densitas {mat_pilih} (**{rho_b} g/cm³**) lebih besar dari cairan (**{rho_f} g/cm³**).")

                m_f1, m_f2, m_f3 = st.columns(3)
                m_f1.metric("Massa Benda", f"{massa_gram:.1f} g")
                m_f2.metric("Berat Benda (W)", f"{berat_n:.2f} N")
                m_f3.metric("Gaya Apung (Fa)", f"{gaya_apung_n:.2f} N")

            with col_vis:
                # VISUALISASI BEJANA GELAS UKUR ARCHIMEDES INTERAKTIF
                permukaan_air = 6.5
                tinggi_balok = 2.2
                lebar_balok = 2.4
                x_kiri = 5.0 - (lebar_balok / 2.0)
                x_kanan = 5.0 + (lebar_balok / 2.0)

                if status_apung == "TERAPUNG":
                    y_bawah = permukaan_air - (rasio_celup * tinggi_balok)
                elif status_apung == "MELAYANG":
                    y_bawah = 3.2
                else:
                    y_bawah = 1.05  # Menyentuh dasar gelas ukur

                y_atas = y_bawah + tinggi_balok
                y_tengah = (y_bawah + y_atas) / 2.0

                warna_cairan = (
                    "rgba(186, 230, 253, 0.65)" if rho_f < 2.0
                    else "rgba(148, 163, 184, 0.75)"  # Merkuri perak kebiruan
                )

                fig_bejana = go.Figure()

                # Isi cairan di dalam bejana
                fig_bejana.add_shape(
                    type="rect", x0=2.0, y0=1.0, x1=8.0, y1=permukaan_air,
                    fillcolor=warna_cairan, line=dict(width=0)
                )
                # Garis gelombang permukaan cairan
                fig_bejana.add_shape(
                    type="line", x0=2.0, y0=permukaan_air, x1=8.0, y1=permukaan_air,
                    line=dict(color="#0284C7", width=3, dash="solid")
                )
                # Dinding bejana kaca (kiri, bawah, kanan)
                fig_bejana.add_shape(type="line", x0=2.0, y0=9.2, x1=2.0, y1=1.0, line=dict(color="#1E3A8A", width=4))
                fig_bejana.add_shape(type="line", x0=2.0, y0=1.0, x1=8.0, y1=1.0, line=dict(color="#1E3A8A", width=4))
                fig_bejana.add_shape(type="line", x0=8.0, y0=1.0, x1=8.0, y1=9.2, line=dict(color="#1E3A8A", width=4))

                # Balok spesimen material
                fig_bejana.add_shape(
                    type="rect", x0=x_kiri, y0=y_bawah, x1=x_kanan, y1=y_atas,
                    fillcolor="#1D4ED8", line=dict(color="#0F172A", width=2)
                )

                # Panah Vektor Gaya Apung (Fa ke atas) & Berat (W ke bawah)
                fig_bejana.add_annotation(
                    x=5.0, y=y_atas + 1.1, ax=5.0, ay=y_atas,
                    xref="x", yref="y", axref="x", ayref="y",
                    showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2.5, arrowcolor="#059669"
                )
                fig_bejana.add_annotation(
                    x=5.0, y=y_atas + 1.35, text=f"Fa = {gaya_apung_n:.2f} N",
                    showarrow=False, font=dict(color="#059669", size=12, family="DM Sans")
                )

                fig_bejana.add_annotation(
                    x=5.0, y=max(0.25, y_bawah - 0.85), ax=5.0, ay=y_bawah,
                    xref="x", yref="y", axref="x", ayref="y",
                    showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2.5, arrowcolor="#1E3A8A"
                )
                fig_bejana.add_annotation(
                    x=5.0, y=max(0.1, y_bawah - 1.05), text=f"W = {berat_n:.2f} N",
                    showarrow=False, font=dict(color="#1E3A8A", size=12, family="DM Sans")
                )

                # Label teks di atas balok & cairan
                fig_bejana.add_annotation(
                    x=5.0, y=y_tengah,
                    text=f"<b>{baris['Golongan']}</b><br>{rho_b} g/cm³",
                    showarrow=False, font=dict(color="#FFFFFF", size=12, family="DM Sans")
                )
                fig_bejana.add_annotation(
                    x=7.85, y=permukaan_air + 0.35, xanchor="right",
                    text=f"Permukaan Cairan ({rho_f} g/cm³)",
                    showarrow=False, font=dict(color="#0369A1", size=11, family="DM Sans")
                )

                fig_bejana.update_xaxes(range=[1.0, 9.0], visible=False)
                fig_bejana.update_yaxes(range=[0.0, 10.0], visible=False)
                fig_bejana.update_layout(
                    title=f"Visualisasi Bejana Archimedes — Status: {status_apung}",
                    height=410,
                    margin=dict(l=10, r=10, t=45, b=10),
                    plot_bgcolor="#F8FAFC",
                    paper_bgcolor="white",
                    font=dict(family="DM Sans", size=13)
                )
                st.plotly_chart(fig_bejana, use_container_width=True)

        with t_adu:
            pilihan = st.multiselect(
                "Pilih 2 sampai 4 material untuk dibandingkan:",
                df["Nama Material"].tolist(),
                default=[df["Nama Material"].iloc[0], df["Nama Material"].iloc[1], df["Nama Material"].iloc[5], df["Nama Material"].iloc[3]]
            )
            if len(pilihan) >= 2:
                sub_adu = df[df["Nama Material"].isin(pilihan)].copy()

                g_radar, g_bar = st.columns(2)
                param_radar = ["Densitas (g/cm³)", "Konduktivitas Termal (W/m·K)", "Modulus Young (GPa)", "Titik Leleh (°C)", "Kekerasan (HV)"]

                with g_radar:
                    fig_rad = go.Figure()
                    palet_biru = ["#1E3A8A", "#2563EB", "#60A5FA", "#0284C7"]
                    for idx_r, (_, r_item) in enumerate(sub_adu.iterrows()):
                        vals_norm = [
                            round((r_item[col] / max(df[col].max(), 1e-6)) * 100, 1)
                            for col in param_radar
                        ]
                        fig_rad.add_trace(go.Scatterpolar(
                            r=vals_norm + [vals_norm[0]],
                            theta=param_radar + [param_radar[0]],
                            fill="toself",
                            name=r_item["Nama Material"],
                            line=dict(color=palet_biru[idx_r % len(palet_biru)], width=2.5)
                        ))
                    fig_rad.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                        title="Profil Perbandingan Sifat Fisis (Skala Relatif %)",
                        height=380,
                        paper_bgcolor="white",
                        font=dict(family="DM Sans", size=12)
                    )
                    st.plotly_chart(fig_rad, use_container_width=True)

                with g_bar:
                    param_pilih = st.selectbox("Pilih Parameter Grafik Batang:", param_radar, index=2)
                    fig_cmp_bar = px.bar(
                        sub_adu,
                        x="Nama Material",
                        y=param_pilih,
                        color="Golongan",
                        text=param_pilih,
                        color_discrete_sequence=["#1E3A8A", "#2563EB", "#3B82F6", "#60A5FA"],
                        title=f"Komparasi {param_pilih}"
                    )
                    fig_cmp_bar.update_traces(textposition="outside")
                    fig_cmp_bar.update_layout(
                        height=330,
                        plot_bgcolor="white",
                        paper_bgcolor="white",
                        font=dict(family="DM Sans", size=12)
                    )
                    st.plotly_chart(fig_cmp_bar, use_container_width=True)

                st.markdown("**Tabel Matriks Perbandingan Detail:**")
                st.dataframe(sub_adu.set_index("Nama Material").T, use_container_width=True)
            else:
                st.warning("Silakan pilih minimal 2 material untuk menampilkan perbandingan.")

        with t_panas:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Simulasi Aliran Panas Batang (Hukum Fourier)**")
                m_p = st.selectbox("Spesimen Batang:", df["Nama Material"].tolist(), key="batang_panas")
                r_p = df[df["Nama Material"] == m_p].iloc[0]
                dt = st.slider("Beda Suhu Ujung Batang (°C):", 10, 500, 100)
                panjang = st.slider("Panjang Batang (meter):", 0.1, 2.0, 0.5)
                laju_q = r_p["Konduktivitas Termal (W/m·K)"] * 0.001 * (dt / panjang)
                st.metric("Laju Perpindahan Panas", f"{laju_q:.2f} Watt")
            with c2:
                st.markdown("**Top 8 Material Paling Kaku & Ringan (Rasio E / ρ)**")
                df_kaku = df.copy()
                df_kaku["Rasio Kekakuan Jenis"] = df_kaku["Modulus Young (GPa)"] / df_kaku["Densitas (g/cm³)"]
                top_kaku = df_kaku.sort_values("Rasio Kekakuan Jenis", ascending=False).head(8)
                fig_k = px.bar(top_kaku, x="Rasio Kekakuan Jenis", y="Nama Material", orientation="h", color_discrete_sequence=["#1D4ED8"])
                fig_k.update_layout(height=300, yaxis=dict(autorange="reversed"), plot_bgcolor="white", paper_bgcolor="white", font=dict(family="DM Sans"))
                st.plotly_chart(fig_k, use_container_width=True)

# ==============================================================================
# HALAMAN 6: PANDUAN & ABOUT US
# ==============================================================================
elif menu == "Panduan & About Us":
    st.markdown("""
    <div class="section-box">
        <div class="section-box-title">Panduan Pengguna, Kamus Fisika, Lisensi & Asisten ATH-Bot</div>
        <div class="section-box-sub">Pusat bantuan pembelajaran, glosarium sifat fisis, kuis interaktif, dan asisten tanya jawab.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        tab_about, tab_kamus, tab_kuis, tab_ai = st.tabs(["Tentang & Lisensi", "Kamus Sifat Fisis", "Kuis Interaktif", "Tanya ATH-Bot"])

        with tab_about:
            st.markdown("""
            <div class="blue-card">
                <div class="cat-title">Tentang Proyek Klasifikasi Material — Fisika B</div>
                <div class="cat-body">
                    Aplikasi ini dikembangkan oleh <b>Azkia, Thalita, dan Hytalita (Fisika B)</b> untuk membantu mahasiswa dan pelajar
                    memahami pengelompokan material berdasarkan sifat fisis yang terukur secara objektif.<br><br>
                    <b>Lisensi & Atribusi Sumber Data (CC BY 4.0):</b><br>
                    Seluruh kode dan dataset edukasi ini dibagikan di bawah lisensi terbuka <b>Creative Commons Attribution 4.0 International (CC BY 4.0)</b>.
                    Parameter fisis referensi dikurasi dari sumber terbuka dan literatur standar ilmu material:
                    <ul>
                        <li><b>Materials Project</b> (Lawrence Berkeley National Laboratory — Lisensi CC BY 4.0)</li>
                        <li><b>NIST Materials Data Repository</b> (National Institute of Standards and Technology — Public Domain)</li>
                        <li><b>MatWeb Material Property Data</b> & <b>ASM Handbook</b> (Referensi pendidikan rekayasa material)</li>
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with tab_kamus:
            st.markdown("""
            - **Densitas (Massa Jenis):** Perbandingan massa benda terhadap volumenya. Air memiliki densitas `1.0 g/cm³`.
            - **Konduktivitas Termal:** Kemampuan suatu bahan menghantarkan energi panas dari suhu tinggi ke suhu rendah.
            - **Modulus Young:** Ukuran tingkat kekakuan suatu bahan saat ditarik atau ditekan secara elastis.
            - **Titik Leleh:** Suhu ketika padatan berubah wujud menjadi cair pada tekanan atmosfer standar.
            - **Kekerasan (HV):** Ketahanan permukaan material terhadap goresan atau lekukan permanen.
            """)

        with tab_kuis:
            s1 = st.selectbox("1. Benda ringan (densitas sekitar 0.95 g/cm³), isolator listrik, dan meleleh pada suhu rendah termasuk golongan...", ["Logam", "Polimer", "Refraktori"])
            s2 = st.selectbox("2. Golongan material yang mampu bertahan pada suhu ekstrem di atas 2500 °C adalah...", ["Elastomer", "Polimer", "Refraktori"])
            s3 = st.selectbox("3. Bahan yang struktur atomnya tidak beraturan (amorf) dan sangat transparan adalah...", ["Kaca & Amorf", "Material Magnetik", "Logam"])
            if st.button("Periksa Jawaban", type="primary"):
                nilai = (1 if s1 == "Polimer" else 0) + (1 if s2 == "Refraktori" else 0) + (1 if s3 == "Kaca & Amorf" else 0)
                st.success(f"Skor Anda: {nilai} dari 3 soal benar.")

        with tab_ai:
            pertanyaan = st.text_input("Tanyakan sesuatu pada ATH-Bot:", placeholder="Contoh: Material apa yang paling ringan? atau Apa perbedaan keramik dan logam?")
            if pertanyaan:
                tanya = pertanyaan.lower()
                if "ringan" in tanya or "densitas" in tanya:
                    r_min = df.loc[df["Densitas (g/cm³)"].idxmin()]
                    st.info(f"**ATH-Bot:** Material paling ringan di database adalah **{r_min['Nama Material']}** ({r_min['Golongan']}) dengan densitas **{r_min['Densitas (g/cm³)']} g/cm³**.")
                elif "berat" in tanya:
                    r_max = df.loc[df["Densitas (g/cm³)"].idxmax()]
                    st.info(f"**ATH-Bot:** Material paling padat/berat di database adalah **{r_max['Nama Material']}** ({r_max['Golongan']}) dengan densitas **{r_max['Densitas (g/cm³)']} g/cm³**.")
                elif "leleh" in tanya or "panas" in tanya:
                    r_hot = df.loc[df["Titik Leleh (°C)"].idxmax()]
                    st.info(f"**ATH-Bot:** Material paling tahan panas di database adalah **{r_hot['Nama Material']}** dengan titik leleh **{r_hot['Titik Leleh (°C)']} °C**.")
                elif "keramik" in tanya and "logam" in tanya:
                    st.info("**ATH-Bot:** Logam bersifat ulet dan menghantarkan listrik serta panas dengan sangat baik, sedangkan keramik adalah isolator listrik yang sangat keras dan tahan suhu tinggi tetapi getas.")
                else:
                    st.info(f"**ATH-Bot:** Database saat ini memuat **{len(df)} data** dalam **10 golongan material**. Coba tanyakan tentang *material paling ringan*, *material paling tahan panas*, atau *perbedaan keramik dan logam*.")