"""Aplikasi Prediksi Diabetes (BPNN) - Proyek Data Sains.
Jalankan:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Prediksi Diabetes · BPNN", page_icon="🩺", layout="wide")

BASE = Path(__file__).parent
SEED = 42
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
C_NEG, C_POS, C_PRIM = "#2563EB", "#F97316", "#0F766E"

# label, satuan, min, max, default, step, bantuan
FIELDS = {
    "Pregnancies": ("Jumlah kehamilan", "kali", 0, 17, 1, 1, "Berapa kali pasien pernah hamil."),
    "Glucose": ("Glukosa plasma 2 jam (OGTT)", "mg/dL", 40, 250, 120, 1, "≥ 200 mg/dL memenuhi kriteria diagnosis diabetes (ADA, 2024)."),
    "BloodPressure": ("Tekanan darah diastolik", "mm Hg", 20, 130, 70, 1, "Angka bawah pada hasil tensi."),
    "SkinThickness": ("Ketebalan lipatan kulit trisep", "mm", 5, 100, 20, 1, "Indikator lemak subkutan."),
    "Insulin": ("Insulin serum 2 jam", "µU/mL", 10, 900, 80, 1, "Kadar insulin 2 jam setelah beban glukosa."),
    "BMI": ("Indeks massa tubuh (BMI)", "kg/m²", 15.0, 70.0, 30.0, 0.1, "Berat (kg) dibagi tinggi (m) kuadrat."),
    "DiabetesPedigreeFunction": ("Diabetes Pedigree Function", "skor", 0.05, 2.5, 0.45, 0.01, "Skor riwayat diabetes keluarga; makin tinggi, makin kuat riwayatnya."),
    "Age": ("Usia", "tahun", 21, 90, 33, 1, "Dataset hanya memuat pasien berusia ≥ 21 tahun."),
}
REFS = {  # fitur -> (alasan, referensi)  (sinkron dengan Tabel 2.1 laporan)
    "Pregnancies": ("Riwayat diabetes gestasional meningkatkan risiko diabetes tipe 2 (risiko kumulatif ± 19,7% pada 10 tahun dan 39% pada 30 tahun). Jumlah kehamilan dipakai sebagai proksi paparan ini.", "Li et al. (2020)"),
    "Glucose": ("Glukosa plasma 2 jam pada TTGO ≥ 200 mg/dL adalah kriteria diagnosis diabetes; 140–199 mg/dL menandakan prediabetes.", "American Diabetes Association (2024)"),
    "BloodPressure": ("Pada pasien hipertensi, tekanan diastolik puncak ≥ 110 mm Hg berkaitan dengan peluang diabetes ± 1,76 kali dibanding 90–99 mm Hg.", "Chen et al. (2022)"),
    "SkinThickness": ("Indikator lemak subkutan; lipatan kulit berkaitan dengan kejadian diabetes tipe 2. Dukungan untuk lipatan trisep spesifik terbatas (tidak signifikan setelah penyesuaian).", "Ruiz-Alejos et al. (2020); Wang et al. (2022)"),
    "Insulin": ("Hiperinsulinemia dan resistensi insulin berperan sentral dalam perkembangan diabetes tipe 2 hingga kelelahan sel beta.", "Janssen (2021)"),
    "BMI": ("Risiko diabetes naik ± 1,72 kali untuk setiap kenaikan 5 unit BMI (meta-analisis 216 studi kohort).", "Jayedi et al. (2022)"),
    "DiabetesPedigreeFunction": ("Mengukur riwayat diabetes keluarga; dua atau lebih kerabat tingkat pertama dengan diabetes meningkatkan risiko ± 3 kali (RR 3,31).", "Smith et al. (2024)"),
    "Age": ("Prevalensi diabetes meningkat seiring usia, mencapai ± 24% pada usia 75–79 tahun.", "Sun et al. (2022)"),
}
PUSTAKA = [
    "American Diabetes Association Professional Practice Committee. (2024). 2. Diagnosis and classification of diabetes: Standards of Care in Diabetes—2024. Diabetes Care, 47(Suppl. 1), S20–S42. https://doi.org/10.2337/dc24-S002",
    "Chen, Y., Ma, J., Lu, D., & Fang, Y. (2022). The risk factors of type 2 diabetes in hypertensive subjects. Frontiers in Endocrinology, 13, 901614. https://doi.org/10.3389/fendo.2022.901614",
    "Janssen, J. A. M. J. L. (2021). Hyperinsulinemia and its pivotal role in aging, obesity, type 2 diabetes, cardiovascular disease and cancer. International Journal of Molecular Sciences, 22(15), 7797. https://doi.org/10.3390/ijms22157797",
    "Jayedi, A., et al. (2022). Anthropometric and adiposity indicators and risk of type 2 diabetes: Systematic review and dose-response meta-analysis of cohort studies. BMJ, 376, e067516. https://doi.org/10.1136/bmj-2021-067516",
    "Li, Z., et al. (2020). Incidence rate of type 2 diabetes mellitus after gestational diabetes mellitus: A systematic review and meta-analysis of 170,139 women. Journal of Diabetes Research, 2020, 3076463. https://doi.org/10.1155/2020/3076463",
    "Ruiz-Alejos, A., et al. (2020). Skinfold thickness and the incidence of type 2 diabetes mellitus and hypertension: An analysis of the PERU MIGRANT study. Public Health Nutrition, 23(1), 63–71. https://doi.org/10.1017/S1368980019001307",
    "Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proceedings of the Symposium on Computer Applications and Medical Care (pp. 261–265). (Sumber dataset: NIDDK)",
    "Smith, K. R., et al. (2024). Family history of type 2 diabetes and the risk of type 2 diabetes among young and middle-aged adults. Chronic Diseases and Translational Medicine, 11(1), 46–56. https://doi.org/10.1002/cdt3.147",
    "Sun, H., et al. (2022). IDF Diabetes Atlas: Global, regional and country-level diabetes prevalence estimates for 2021 and projections for 2045. Diabetes Research and Clinical Practice, 183, 109119. https://doi.org/10.1016/j.diabres.2021.109119",
    "Wang, J., et al. (2022). Large mid-upper arm circumference is associated with reduced insulin resistance independent of BMI and waist circumference. Frontiers in Endocrinology, 13, 1054671. https://doi.org/10.3389/fendo.2022.1054671",
]

# ------------------------------------------------------------------ gaya
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px;}
.hero {background: linear-gradient(135deg,#0F766E 0%,#1D4ED8 100%); color:#fff; padding: 28px 32px;
       border-radius: 18px; margin-bottom: 18px;}
.hero h1 {color:#fff; font-size: 2.0rem; margin: 0 0 6px 0; line-height:1.25; padding:0;}
.hero p {color:#E0F2FE; margin:0; font-size:1.0rem;}
.chip {display:inline-block; background:rgba(255,255,255,.18); color:#fff; border-radius:999px;
       padding:3px 12px; font-size:.8rem; margin:12px 6px 0 0;}
.card {background:#fff; border:1px solid #DCE5EE; border-radius:14px; padding:16px 18px; height:100%;}
.card h4 {margin:0 0 4px 0; font-size:.85rem; color:#475569; font-weight:600;}
.card .big {font-size:1.7rem; font-weight:700; color:#0F172A; line-height:1.2;}
.card .sub {font-size:.8rem; color:#64748B;}
.step {background:#fff; border:1px solid #DCE5EE; border-left:5px solid #0F766E; border-radius:10px;
       padding:10px 14px; margin-bottom:8px;}
.step b {color:#0F766E;}
.res {border-radius:16px; padding:20px 24px; margin: 8px 0 14px 0;}
.res.pos {background:#FFF7ED; border:2px solid #F97316;}
.res.neg {background:#ECFDF5; border:2px solid #10B981;}
.res .t {font-size:1.5rem; font-weight:800;}
.res.pos .t {color:#C2410C;} .res.neg .t {color:#047857;}
.res .p {font-size:.95rem; color:#334155; margin-top:2px;}
.bar {background:#E2E8F0; border-radius:999px; height:14px; margin-top:10px; overflow:hidden;}
.bar > div {height:14px; border-radius:999px;}
.small {font-size:.82rem; color:#64748B;}
.stTabs [data-baseweb="tab-list"] {gap: 4px;}
.stTabs [data-baseweb="tab"] {border-radius: 10px 10px 0 0; padding: 8px 16px;}
</style>
""", unsafe_allow_html=True)


def card(title, big, sub=""):
    return f'<div class="card"><h4>{title}</h4><div class="big">{big}</div><div class="sub">{sub}</div></div>'


def fmt(x, d=3):
    return f"{float(x):.{d}f}".replace(".", ",")


def style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ data & model
@st.cache_data(show_spinner=False)
def load_data():
    raw = pd.read_csv(BASE / "data/diabetes.csv")
    nan = raw.copy()
    nan[ZERO_AS_MISSING] = nan[ZERO_AS_MISSING].replace(0, np.nan)
    return raw, nan


@st.cache_data(show_spinner=False)
def load_results():
    r = BASE / "results"
    out = {}
    for k in ["eksperimen_bpnn", "perbandingan_model", "stabilitas_10_split"]:
        p = r / f"{k}.csv"
        out[k] = pd.read_csv(p) if p.exists() else None
    return out


@st.cache_resource(show_spinner="Menyiapkan model…")
def load_models():
    bpnn = joblib.load(BASE / "models/bpnn_best.joblib")
    meta = json.load(open(BASE / "models/meta.json"))
    _, nan = load_data()
    X, y = nan[FEATURES], nan["Outcome"]
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    lr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                   ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]).fit(Xtr, ytr)
    rf = Pipeline([("imp", SimpleImputer(strategy="median")),
                   ("clf", RandomForestClassifier(n_estimators=300, random_state=SEED))]).fit(Xtr, ytr)
    return {"BPNN": bpnn, "Logistic Regression": lr, "Random Forest": rf}, meta


raw, nan_df = load_data()
RES = load_results()
MODELS, META = load_models()
BEST = META["best"]
CFG = META["config"]
TM = META["test_metrics"]

# ------------------------------------------------------------------ state & preset
for f, s in FIELDS.items():
    st.session_state.setdefault(f"in_{f}", s[4])
    st.session_state.setdefault(f"na_{f}", False)

PRESETS = {"✍️ Isi manual": None}
for i, lab in [(0, "diabetes"), (1, "tidak diabetes"), (3, "tidak diabetes"), (4, "diabetes")]:
    PRESETS[f"Contoh baris #{i + 1} dataset (label asli: {lab})"] = raw.iloc[i]


def apply_preset():
    row = PRESETS.get(st.session_state["preset"])
    if row is None:
        return
    for f, s in FIELDS.items():
        v = row[f]
        missing = f in ZERO_AS_MISSING and v == 0
        st.session_state[f"na_{f}"] = bool(missing)
        st.session_state[f"in_{f}"] = s[4] if missing else (float(v) if isinstance(s[4], float) else int(v))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 🩺 Prediksi Diabetes")
    st.caption("Backpropagation Neural Network (MLP + Adam)")
    st.markdown(f"**Model aktif:** {BEST}")
    st.markdown("**Dataset:** Pima Indians Diabetes (NIDDK)")
    st.markdown(f"**Data uji:** {META['n_test']} pasien")
    st.metric("Accuracy uji", fmt(TM["Accuracy"]))
    st.metric("AUC uji", fmt(TM["AUC"]))
    st.info("Alat bantu skrining untuk pembelajaran. Bukan diagnosis medis.")

# ------------------------------------------------------------------ hero
st.markdown(f"""
<div class="hero">
  <h1>Prediksi Diabetes dengan Backpropagation Neural Network</h1>
  <p>Estimasi indikasi diabetes dari 8 data pemeriksaan klinis · Dataset Pima Indians Diabetes (NIDDK)</p>
  <span class="chip">MLP + Adam</span><span class="chip">8 fitur → 1 output</span>
  <span class="chip">Pembanding: Logistic Regression &amp; Random Forest</span>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["🏠 Beranda", "🔍 Prediksi", "📊 Eksplorasi Data", "🧠 Model & Eksperimen",
                "📈 Evaluasi", "📚 Referensi"])

# ================================================================== BERANDA
with tabs[0]:
    c = st.columns(4)
    c[0].markdown(card("Jumlah data", "768", "500 non-diabetes · 268 diabetes"), unsafe_allow_html=True)
    c[1].markdown(card("Fitur input", "8", "semua berbasis referensi penelitian"), unsafe_allow_html=True)
    c[2].markdown(card("Konfigurasi BPNN", "5", f"terbaik: {BEST}"), unsafe_allow_html=True)
    c[3].markdown(card("Data uji", str(META["n_test"]), "split 80:20, stratified"), unsafe_allow_html=True)
    st.write("")
    a, b = st.columns([1.1, 1])
    with a:
        st.subheader("Tentang proyek")
        st.write("Diabetes sering tidak bergejala di tahap awal sehingga banyak kasus terlambat terdeteksi. "
                 "Aplikasi ini mengklasifikasikan seorang pasien sebagai **terindikasi diabetes** atau "
                 "**tidak terindikasi** berdasarkan delapan data pemeriksaan klinis, memakai model "
                 "Backpropagation Neural Network yang dilatih pada dataset Pima Indians Diabetes.")
        st.markdown("**Siapa yang terbantu?** Tenaga kesehatan di layanan primer, kader kesehatan, dan "
                    "masyarakat yang ingin mengenali risiko sebelum pemeriksaan lanjutan.")
        st.subheader("Alur proyek")
        for n, (t, d) in enumerate([
            ("Data", "768 pasien, 8 fitur, target Outcome"),
            ("Preprocessing", "nilai 0 tak valid → missing → median, standardisasi, split 80:20"),
            ("Pemodelan", "5 konfigurasi BPNN + Logistic Regression + Random Forest"),
            ("Evaluasi", "accuracy, precision, recall, F1, AUC, confusion matrix"),
            ("Aplikasi", "prediksi dari input pengguna dengan model terbaik")], 1):
            st.markdown(f'<div class="step"><b>{n}. {t}</b> — {d}</div>', unsafe_allow_html=True)
    with b:
        st.subheader("Cara memakai")
        st.markdown("1. Buka tab **🔍 Prediksi**.\n2. Isi 8 data pasien (atau pilih contoh dari dataset). "
                    "Centang *Data tidak tersedia* bila suatu nilai tidak ada.\n3. Klik **Prediksi sekarang** "
                    "dan baca hasilnya.\n4. Lihat tab lain untuk memahami data, model, dan kinerjanya.")
        st.subheader("Temuan utama")
        stab = RES["stabilitas_10_split"]
        if stab is not None:
            top = stab.sort_values("Accuracy_mean", ascending=False).iloc[0]
            bp = stab[stab["Model"].str.startswith("BPNN")].iloc[0]
            st.markdown(f"- Pada 10 pembagian acak, accuracy tertinggi: **{top['Model']}** "
                        f"({fmt(top['Accuracy_mean'])}); BPNN {fmt(bp['Accuracy_mean'])}.")
        st.markdown("- Fitur paling berpengaruh: **Glucose**, lalu BMI, DiabetesPedigreeFunction, dan Age.\n"
                    "- BPNN cenderung **overfitting** pada data sekecil ini; hasilnya perlu dibaca hati-hati.")
        st.warning("**Bukan alat diagnosis.** Hasil adalah indikasi dari model statistik. "
                   "Konfirmasi selalu memerlukan pemeriksaan laboratorium dan tenaga medis.")

# ================================================================== PREDIKSI
with tabs[1]:
    st.subheader("Masukkan data pasien")
    st.selectbox("Mulai dari contoh", list(PRESETS.keys()), key="preset", on_change=apply_preset,
                 help="Contoh diambil dari baris nyata dataset agar mudah dicoba.")
    left, right = st.columns(2)
    values = {}
    for idx, (f, s) in enumerate(FIELDS.items()):
        label, unit, lo, hi, dflt, step, hlp = s
        col = left if idx < 4 else right
        with col:
            na = bool(st.session_state.get(f"na_{f}", False)) if f in ZERO_AS_MISSING else False
            v = st.slider(f"{label} ({unit})", lo, hi, step=step, key=f"in_{f}", help=hlp, disabled=na)
            if f in ZERO_AS_MISSING:
                na = st.checkbox("Data tidak tersedia", key=f"na_{f}")
            values[f] = np.nan if na else v
    run = st.button("🔍 Prediksi sekarang", type="primary", use_container_width=True)

    if run:
        x = pd.DataFrame([values])[FEATURES]
        probs = {n: float(m.predict_proba(x)[0, 1]) for n, m in MODELS.items()}
        st.session_state["last"] = {"values": values, "probs": probs}

    last = st.session_state.get("last")
    if last:
        probs, vals = last["probs"], last["values"]
        p = probs["BPNN"]
        pos = p >= 0.5
        st.markdown(f"""
        <div class="res {'pos' if pos else 'neg'}">
          <div class="small">HASIL MODEL UTAMA · BPNN ({BEST})</div>
          <div class="t">{'⚠️ Terindikasi diabetes' if pos else '✅ Tidak terindikasi diabetes'}</div>
          <div class="p">Probabilitas diabetes menurut model: <b>{p:.1%}</b> (ambang keputusan 50%)</div>
          <div class="bar"><div style="width:{max(2, p * 100):.1f}%; background:{C_POS if pos else C_NEG};"></div></div>
        </div>""", unsafe_allow_html=True)
        if vals["Glucose"] == vals["Glucose"] and vals["Glucose"] >= 200:
            st.info("Glukosa plasma 2 jam ≥ 200 mg/dL memenuhi salah satu kriteria diagnosis diabetes "
                    "(ADA, 2024), terlepas dari hasil model. Segera konsultasikan ke tenaga kesehatan.")
        n_na = sum(1 for k in ZERO_AS_MISSING if vals[k] != vals[k])
        if n_na:
            st.caption(f"{n_na} nilai tidak tersedia diisi otomatis dengan median data latih, "
                       "sama seperti saat pelatihan model.")

        st.markdown("##### Perbandingan dengan model pembanding")
        cc = st.columns(3)
        for col, (name, pr) in zip(cc, probs.items()):
            col.markdown(card(name, f"{pr:.1%}", "terindikasi diabetes" if pr >= .5 else "tidak terindikasi"),
                         unsafe_allow_html=True)
        agree = len({pr >= .5 for pr in probs.values()}) == 1
        st.caption("Ketiga model sepakat." if agree else "Model tidak sepakat; hasil berada dekat batas keputusan, "
                   "tafsirkan dengan lebih hati-hati.")
        st.caption("Probabilitas BPNN cenderung ekstrem (mendekati 0 atau 1) akibat overfitting. "
                   "Bacalah sebagai indikasi, bukan peluang klinis yang terkalibrasi.")

        st.markdown("##### Profil pasien dibanding rata-rata dataset")
        med = META["train_medians"]
        eff = {f: (med[f] if vals[f] != vals[f] else vals[f]) for f in FEATURES}
        cm = nan_df.groupby("Outcome")[FEATURES].mean()
        prof = pd.DataFrame({"Pasien": pd.Series(eff), "Rata-rata non-diabetes": cm.loc[0],
                             "Rata-rata diabetes": cm.loc[1]}).round(2)
        z = pd.Series({f: (eff[f] - nan_df[f].mean()) / nan_df[f].std() for f in FEATURES})
        g1, g2 = st.columns([1.1, 1])
        with g1:
            st.dataframe(prof)
        with g2:
            fig, ax = plt.subplots(figsize=(4.6, 3.2))
            ax.barh(z.index[::-1], z.values[::-1], color=[C_POS if v > 0 else C_NEG for v in z.values[::-1]])
            ax.axvline(0, color="#64748B", lw=.8)
            ax.set_xlabel("Selisih dari rata-rata dataset (simpangan baku)")
            ax.tick_params(labelsize=8)
            style_ax(ax)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        out = pd.DataFrame([{**{k: (None if v != v else v) for k, v in vals.items()},
                             **{f"Prob_{k}": round(v, 4) for k, v in probs.items()}}])
        st.download_button("⬇️ Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_prediksi.csv", mime="text/csv")
    else:
        st.info("Isi data di atas lalu klik **Prediksi sekarang** untuk melihat hasil.")

# ================================================================== EKSPLORASI
with tabs[2]:
    st.subheader("Memahami data")
    st.write("Dataset berisi 768 pasien perempuan (≥ 21 tahun) dari suku Pima. Nilai 0 yang mustahil secara "
             "medis pada lima kolom diperlakukan sebagai data tidak tercatat.")
    m1, m2 = st.columns(2)
    with m1:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        vc = raw["Outcome"].value_counts().sort_index()
        bars = ax.bar(["Non-diabetes", "Diabetes"], vc.values, color=[C_NEG, C_POS])
        for b_, v_ in zip(bars, vc.values):
            ax.text(b_.get_x() + b_.get_width() / 2, v_ + 6, str(v_), ha="center", fontsize=10)
        ax.set_title("Distribusi kelas", fontsize=11)
        style_ax(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with m2:
        miss = nan_df[ZERO_AS_MISSING].isna().sum().sort_values()
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.barh(miss.index, miss.values, color=C_PRIM)
        for i, v_ in enumerate(miss.values):
            ax.text(v_ + 5, i, f"{v_} ({v_ / 768:.1%})".replace(".", ","), va="center", fontsize=8)
        ax.set_title("Nilai tidak tercatat (0 → missing)", fontsize=11)
        ax.set_xlim(0, miss.max() * 1.3)
        style_ax(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("##### Distribusi fitur menurut kelas")
    feat = st.selectbox("Pilih fitur", FEATURES, index=1)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for k, col, lab in [(0, C_NEG, "Non-diabetes"), (1, C_POS, "Diabetes")]:
        ax.hist(nan_df.loc[nan_df["Outcome"] == k, feat].dropna(), bins=22, alpha=.6, color=col, label=lab, density=True)
    ax.set_xlabel(f"{FIELDS[feat][0]} ({FIELDS[feat][1]})")
    ax.set_ylabel("Kepadatan")
    ax.legend(frameon=False)
    style_ax(ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    h1, h2 = st.columns([1.2, 1])
    with h1:
        st.markdown("##### Korelasi antar variabel")
        cor = nan_df.corr()
        fig, ax = plt.subplots(figsize=(6, 4.8))
        im = ax.imshow(cor.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cor)), [c_[:8] for c_ in cor.columns], rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(cor)), [c_[:8] for c_ in cor.columns], fontsize=8)
        for i in range(len(cor)):
            for j in range(len(cor)):
                ax.text(j, i, f"{cor.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
        fig.colorbar(im, ax=ax, fraction=.046)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with h2:
        st.markdown("##### Korelasi dengan Outcome")
        co = cor["Outcome"].drop("Outcome").sort_values()
        fig, ax = plt.subplots(figsize=(4.4, 4.2))
        ax.barh(co.index, co.values, color=C_PRIM)
        ax.tick_params(labelsize=8)
        style_ax(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with st.expander("Lihat data mentah dan statistik deskriptif"):
        st.dataframe(raw.head(50))
        st.dataframe(raw[FEATURES].describe().T.round(2))

# ================================================================== MODEL
with tabs[3]:
    st.subheader("Arsitektur BPNN terbaik")
    hidden = CFG["hidden"]
    layers = [("Input", "8 fitur", "#DBEAFE")] + \
             [(f"Hidden {i + 1}", f"{n} neuron\nReLU", "#CCFBF1") for i, n in enumerate(hidden)] + \
             [("Output", "1 neuron\nSigmoid", "#FFEDD5")]
    fig, ax = plt.subplots(figsize=(9, 2.4))
    ax.set_xlim(0, len(layers) * 2)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, (t, d, colr) in enumerate(layers):
        x0 = i * 2 + .2
        ax.add_patch(FancyBboxPatch((x0, .35), 1.4, 1.3, boxstyle="round,pad=0.03", fc=colr, ec="#475569"))
        ax.text(x0 + .7, 1.35, t, ha="center", fontsize=10, fontweight="bold")
        ax.text(x0 + .7, .85, d, ha="center", va="center", fontsize=9)
        if i < len(layers) - 1:
            ax.annotate("", xy=(x0 + 2, 1), xytext=(x0 + 1.45, 1), arrowprops=dict(arrowstyle="->", color="#475569"))
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    pa, pb = st.columns(2)
    with pa:
        st.markdown("##### Parameter model")
        arch = "8 → " + " → ".join(map(str, hidden)) + " → 1"
        st.table(pd.DataFrame({"Parameter": ["Metode", "Arsitektur", "Aktivasi hidden", "Aktivasi output", "Loss",
                                             "Optimizer", "Learning rate", "Epoch", "Batch size", "Regularisasi L2",
                                             "Threshold"],
                               "Nilai": ["Backpropagation NN (MLPClassifier)", arch, "ReLU", "Sigmoid",
                                         "Binary cross-entropy", "Adam", CFG["lr"], CFG["epoch"], CFG["bs"],
                                         "0,0001", "0,5"]}).astype(str))
    with pb:
        st.markdown("##### Preprocessing")
        st.markdown("- Nilai 0 pada Glucose, BloodPressure, SkinThickness, Insulin, BMI → **missing**\n"
                    "- Imputasi **median** (hanya dari data latih)\n- **Standardisasi** z-score\n"
                    f"- Split stratified **80:20** ({META['n_train']} latih / {META['n_test']} uji)\n"
                    "- Pemilihan model: **5-fold CV** pada data latih\n- Pencilan dipertahankan (masih masuk akal klinis)")
        with st.expander("Bagaimana backpropagation bekerja?"):
            st.write("1. **Propagasi maju:** 8 fitur dihitung melewati lapisan hingga menghasilkan probabilitas.\n"
                     "2. **Hitung loss:** selisih probabilitas dengan label asli (binary cross-entropy).\n"
                     "3. **Propagasi balik:** gradien loss terhadap tiap bobot dihitung dengan aturan rantai.\n"
                     "4. **Perbarui bobot:** optimizer Adam memperbaiki bobot; diulang tiap mini-batch dan epoch.")

    st.markdown("##### Hasil lima konfigurasi eksperimen")
    ex = RES["eksperimen_bpnn"]
    if ex is not None:
        show = pd.DataFrame({"Model": [m + (" ⭐" if t else "") for m, t in zip(ex["Model"], ex["Terbaik"])],
                             "Hidden layer": ex["HiddenLayer"], "LR": ex["LearningRate"], "Epoch": ex["Epoch"],
                             "Batch": ex["BatchSize"], "CV F1": ex["CV_F1"], "Uji Accuracy": ex["Test_Accuracy"],
                             "Uji F1": ex["Test_F1"], "Uji AUC": ex["Test_AUC"]})
        st.dataframe(show, hide_index=True)
        st.caption("⭐ = terbaik berdasarkan rata-rata F1 pada 5-fold CV (data latih). "
                   "Data uji tidak dipakai untuk memilih model.")
    lc = BASE / "figures/loss_curve.png"
    if lc.exists():
        st.image(str(lc), caption="Kurva loss pelatihan lima konfigurasi BPNN")

# ================================================================== EVALUASI
with tabs[4]:
    st.subheader(f"Kinerja {BEST} pada data uji")
    mc = st.columns(5)
    for col, k in zip(mc, ["Accuracy", "Precision", "Recall", "F1", "AUC"]):
        col.metric(k, fmt(TM[k]))
    st.caption("Dihitung pada data uji yang tidak pernah dipakai selama pelatihan dan pemilihan model.")

    cmp_ = RES["perbandingan_model"]
    stab = RES["stabilitas_10_split"]
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("##### Perbandingan tiga model (satu pembagian)")
        if cmp_ is not None:
            st.dataframe(cmp_.round(3), hide_index=True)
    with e2:
        st.markdown("##### Rata-rata ± SD pada 10 pembagian acak")
        if stab is not None:
            t = pd.DataFrame({"Model": stab["Model"]})
            for k in ["Accuracy", "Recall", "F1", "AUC"]:
                t[k] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(stab[f"{k}_mean"], stab[f"{k}_std"])]
            st.dataframe(t, hide_index=True)
    if stab is not None:
        fig, ax = plt.subplots(figsize=(9, 3.2))
        mets = ["Accuracy", "Recall", "F1", "AUC"]
        w = .26
        for i, (_, r) in enumerate(stab.iterrows()):
            ax.bar(np.arange(4) + (i - 1) * w, [r[f"{k}_mean"] for k in mets], w,
                   yerr=[r[f"{k}_std"] for k in mets], label=r["Model"], capsize=3,
                   color=[C_NEG, C_PRIM, C_POS][i])
        ax.set_xticks(range(4), mets)
        ax.set_ylim(0.4, 0.95)
        ax.legend(frameon=False, fontsize=8, ncol=3)
        ax.set_title("Perbandingan model (rata-rata 10 split, batang galat = SD)", fontsize=11)
        style_ax(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    i1, i2 = st.columns(2)
    for col, fn, cap in [(i1, "confusion_matrix.png", "Confusion matrix"), (i2, "roc.png", "Kurva ROC")]:
        p_ = BASE / "figures" / fn
        if p_.exists():
            col.image(str(p_), caption=cap)
    st.markdown("##### Kesimpulan")
    if stab is not None:
        best_acc = stab.sort_values("Accuracy_mean", ascending=False).iloc[0]["Model"]
        if best_acc.startswith("BPNN"):
            st.success("BPNN memberikan accuracy rata-rata tertinggi di antara tiga model.")
        else:
            st.warning(f"**{best_acc}** memberi accuracy rata-rata tertinggi; BPNN tidak mengungguli model "
                       "pembanding pada dataset ini. Penyebab yang paling mungkin: data kecil (768 baris), "
                       "hubungan fitur yang sebagian besar linear, dan overfitting BPNN.")
        st.write("Recall sekitar 54–59% menunjukkan sebagian kasus diabetes belum terdeteksi pada ambang 0,5. "
                 "Untuk skrining nyata, ambang keputusan dan kalibrasi probabilitas perlu dioptimalkan.")

# ================================================================== REFERENSI
with tabs[5]:
    st.subheader("Fitur dan referensi pendukung")
    st.write("Setiap fitur memiliki alasan penggunaan dan referensi penelitian (2020–2024).")
    st.dataframe(pd.DataFrame({"Fitur": FEATURES,
                               "Alasan penggunaan": [REFS[f][0] for f in FEATURES],
                               "Referensi": [REFS[f][1] for f in FEATURES]}), hide_index=True)
    st.info("**Catatan keterbatasan bukti:** SkinThickness paling lemah dukungannya (lipatan trisep tidak "
            "signifikan setelah penyesuaian). Dukungan untuk Pregnancies dan BloodPressure bersifat tidak langsung.")
    st.subheader("Sumber data")
    st.write("**Pima Indians Diabetes Database** — pemilik asli: National Institute of Diabetes and Digestive and "
             "Kidney Diseases (NIDDK); donor: Vincent Sigillito (Johns Hopkins University). 768 pasien perempuan "
             "berusia ≥ 21 tahun dari suku Pima (Phoenix, Arizona). Label mengikuti kriteria WHO (Smith et al., 1988).")
    with st.expander("Daftar pustaka"):
        for ref in PUSTAKA:
            st.markdown(f"- {ref}")
    st.subheader("Tentang")
    st.write("Proyek 3 · Mata Kuliah Data Sains · **Kelompok Belum IMO**.")
    st.caption("Dibangun dengan Python, scikit-learn, dan Streamlit.")
