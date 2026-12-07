"""
FS Lab — dashboard eksperimen seleksi fitur GA · SA · Hybrid GA–SA dengan evaluator KNN.

Jalankan:  streamlit run app.py
Struktur folder yang dibaca (sama dengan keluaran notebook):
    app.py
    results/experiment_summary.csv            (wajib)
    results/<DATASET>/<ALGO>/<EXPERIMENT_ID>/ (metadata.json, best.csv, population.csv, ...)
    results/preprocessing/<DATASET>/          (X_train.csv, X_test.csv, y_train.csv, y_test.csv, MICC_CLUSTER/)
    results/knn_tuning/<DATASET>_tuning.csv
    results/evaluation/<EXPERIMENT_ID>_confusion_matrix.csv
    datasets/                                 (opsional, untuk EDA data mentah)
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

def _page_icon():
    """Ikon tab: kotak gelap dengan barcode genom mini (fallback ke emoji bila Pillow tak tersedia)."""
    try:
        from PIL import Image, ImageDraw
        im = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0, 0, 95, 95), radius=22, fill="#10151C")
        for i, kind in enumerate([1, 0, 1, 1, 2, 0, 1, 0]):
            x = 10 + i * 10
            d.rounded_rectangle((x, 24, x + 5, 72), radius=2, fill={0: "#3A424F", 1: "#FFFFFF", 2: "#B9540F"}[kind])
        return im
    except Exception:
        return "🧬"


st.set_page_config(page_title="FS Lab · Seleksi fitur GA, SA, dan Hybrid", page_icon=_page_icon(), layout="wide",
                   initial_sidebar_state="collapsed")

# ═════════════════════════════════════════════════════════════════════════════
# 1. KONSTANTA
# ═════════════════════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DATA_DIRS = [ROOT / "datasets", ROOT]
SUMMARY = RESULTS / "experiment_summary.csv"

ALPHA, BETA = 0.8, 0.2           # bobot fitness (error, rasio fitur)
TF = 0.01                         # suhu akhir SA
DELTA_SCALE = 100.0               # Δ fitness dikali 100 pada kriteria Metropolis SA (lihat notebook: SA_DELTA_SCALE)
ADAPT_PC_END, ADAPT_PM_END = 0.60, 0.10
CLUSTER_FACTOR, ETA1, ETA2, EPS = 4, 0.70, 0.30, 0.001
MICC_W1, MICC_W2 = 0.90, 0.10
MICC_KEEP = {"WDBC": 20, "SPECTF": 30, "Leukemia": 500}
K_DASHBOARD = [1, 3, 5, 7, 9, 11, 15]

ALG_KEYS = ["GA", "SA", "Hybrid_GA_SA"]
ALG_NAME = {"GA": "Genetic Algorithm", "SA": "Simulated Annealing", "Hybrid_GA_SA": "Hybrid GA–SA"}
ALG_SHORT = {"GA": "GA", "SA": "SA", "Hybrid_GA_SA": "Hybrid"}
GA_C, SA_C, HY_C = "#2A5CAA", "#B9540F", "#7B3FA0"
ALG_COLOR = {"GA": GA_C, "SA": SA_C, "Hybrid_GA_SA": HY_C}
SCEN_NAME = {"direct": "Direct (tanpa MICC)", "MICC_CLUSTER": "MICC + Clustering"}
PALETTE = ["#2A5CAA", "#B9540F", "#7B3FA0", "#1E8E5A", "#C0407E", "#B7791F", "#1B8A7A", "#677282",
           "#8A63D2", "#C8393F"]
INK, MUTED, LINE = "#10151C", "#677282", "#E3E6EB"
DATASET_ORDER = ["WDBC", "SPECTF", "Leukemia"]

CRITERIA = {
    "Fitness validasi (↓ lebih kecil lebih baik)": ("fitness_validation", True),
    "F1-Macro test (↑)": ("f1_macro", False),
    "Akurasi test (↑)": ("accuracy", False),
}
METRIC_LABEL = {
    "fitness_validation": "Fitness validasi", "accuracy": "Akurasi", "precision_macro": "Presisi (macro)",
    "recall_macro": "Recall (macro)", "f1_macro": "F1-Macro", "n_selected": "Jumlah fitur terpilih",
    "feature_reduction_pct": "Reduksi fitur (%)", "runtime_seconds": "Waktu (detik)",
}

# ── Grid parameter (sama dengan notebook, bagian 07) ─────────────────────────
_GA = [(20, 30, .7, .01), (20, 30, .9, .05), (20, 50, .7, .05), (20, 50, .9, .01),
       (30, 30, .7, .05), (30, 30, .9, .01), (30, 50, .7, .01), (30, 50, .9, .05)]
_SA = [(100, .90, 100), (100, .95, 300), (100, .99, 100), (100, .99, 300),
       (500, .90, 300), (500, .95, 100), (500, .95, 300), (500, .99, 300)]
_HGA = [(20, 30, .7, .01, 100, .90, 50), (20, 30, .9, .05, 500, .95, 100), (20, 50, .7, .05, 100, .99, 50),
        (20, 50, .9, .01, 500, .99, 100), (30, 30, .7, .05, 500, .90, 100), (30, 30, .9, .01, 100, .95, 50),
        (30, 50, .7, .01, 500, .95, 100), (30, 50, .9, .05, 100, .99, 100)]


def _build_params() -> pd.DataFrame:
    rows = []
    for i, (pop, gens, pc, pm) in enumerate(_GA, 1):
        for mode in ["fixed", "adaptive"]:
            rows.append(dict(algorithm="GA", config_id=f"GA-{i:02d}-{mode.upper()}", base_id=f"GA-{i:02d}",
                             p_pop=pop, p_gens=gens, p_pc=pc, p_pm=pm, p_mode=mode))
    for i, (T0, c, it) in enumerate(_SA, 1):
        rows.append(dict(algorithm="SA", config_id=f"SA-{i:02d}-TF", base_id=f"SA-{i:02d}",
                         p_T0=T0, p_cooling=c, p_iters=it, p_Tf=TF))
    for i, (pop, gens, pc, pm, T0, c, it) in enumerate(_HGA, 1):
        for mode in ["fixed", "adaptive"]:
            rows.append(dict(algorithm="Hybrid_GA_SA", config_id=f"HGA-{i:02d}-{mode.upper()}", base_id=f"HGA-{i:02d}",
                             p_pop=pop, p_gens=gens, p_pc=pc, p_pm=pm, p_mode=mode,
                             p_T0=T0, p_cooling=c, p_iters=it, p_Tf=TF))
    return pd.DataFrame(rows)


PARAMS = _build_params()
_GA_SPEC = [("p_pop", "Populasi"), ("p_gens", "Generasi maks."), ("p_pc", "pc · crossover"),
            ("p_pm", "pm · mutasi"), ("p_mode", "Mode pc/pm")]
PARAM_SPEC = {
    "GA": _GA_SPEC,
    "SA": [("p_T0", "T₀ · suhu awal"), ("p_cooling", "α · cooling"), ("p_iters", "Iterasi maks.")],
    "Hybrid_GA_SA": _GA_SPEC + [("p_T0", "T₀ · SA lokal"), ("p_cooling", "α · SA lokal"),
                                ("p_iters", "Iterasi SA lokal")],
}

# ── Deskripsi dataset ────────────────────────────────────────────────────────
_WD = ["radius", "texture", "perimeter", "area", "smoothness", "compactness", "concavity",
       "concave points", "symmetry", "fractal dimension"]
_WD_KIND = ["mean", "SE", "worst"]
DATASET_INFO = {
    "WDBC": dict(
        title="Breast Cancer Wisconsin (Diagnostic)", domain="Kesehatan · diagnosis kanker payudara",
        task="Klasifikasi biner: tumor jinak (B) vs ganas (M).",
        desc=("Fitur dihitung dari citra digital hasil fine-needle aspirate (FNA) massa payudara. Setiap inti sel "
              "dideskripsikan oleh 10 ukuran (radius, tekstur, perimeter, luas, kehalusan, kekompakan, konkavitas, "
              "titik konkaf, simetri, dimensi fraktal), masing-masing dalam tiga bentuk — rata-rata, standard error, "
              "dan nilai terburuk (worst) — sehingga menjadi 30 fitur."),
        classes={"B": "Benign (B)", "M": "Malignant (M)"},
        alias={f"feature_{i + 1}": f"{_WD[i % 10]} ({_WD_KIND[i // 10]})" for i in range(30)}),
    "SPECTF": dict(
        title="SPECTF Heart", domain="Kesehatan · citra kardiologi nuklir",
        task="Klasifikasi biner diagnosis jantung: normal vs abnormal.",
        desc=("Ringkasan citra SPECT (single photon emission computed tomography) jantung pasien. Tiap pasien "
              "diwakili 44 fitur kontinu: intensitas pada 22 region of interest (ROI), diukur saat istirahat (rest) "
              "dan saat stres (stress). File train dan test bawaan digabung lalu dibagi ulang secara stratified."),
        classes={},
        alias={f"feature_{j}": f"ROI {(j + 1) // 2} · {'rest' if j % 2 else 'stress'}" for j in range(1, 45)}),
    "Leukemia": dict(
        title="Leukemia · ekspresi gen", domain="Bioinformatika · microarray",
        task="Klasifikasi tipe leukemia dari profil ekspresi gen.",
        desc=("Data microarray dengan ribuan gen sebagai fitur tetapi hanya puluhan sampel (p ≫ n). Kondisi ini "
              "rawan overfitting dan 'curse of dimensionality' — alasan utama seleksi fitur dibutuhkan, dan alasan "
              "skenario MICC memangkas fitur sebelum optimasi."),
        classes={}, alias={}),
}


# ═════════════════════════════════════════════════════════════════════════════
# 2. UTILITAS UMUM
# ═════════════════════════════════════════════════════════════════════════════
def _kw(fn) -> dict:
    """Pilih argumen lebar yang sesuai versi Streamlit (width='stretch' vs use_container_width)."""
    doc = getattr(fn, "__doc__", "") or ""
    return {"width": "stretch"} if "stretch" in doc else {"use_container_width": True}


KW_PLOT, KW_DF = _kw(st.plotly_chart), _kw(st.dataframe)


PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}


_CHART_N = itertools.count()


def plot(fig, key=None):
    """Grafik dalam kartu: judul dirender sebagai teks HTML di atas grafik (rapi di semua lebar layar)."""
    title = fig.layout.meta if isinstance(fig.layout.meta, str) else None
    with st.container(key=f"chartcard{next(_CHART_N)}"):
        if title:
            st.markdown(f'<div class="ct">{title}</div>', unsafe_allow_html=True)
        st.plotly_chart(fig, key=key, config=PLOT_CONFIG, **KW_PLOT)


def table(df, height=None, key=None, **kw):
    """Tabel interaktif. Argumen height/key hanya diteruskan bila diisi (Streamlit baru menolak height=None)."""
    args = dict(hide_index=True, **KW_DF)
    if height:
        args["height"] = height
    if key:
        args["key"] = key
    st.dataframe(df, **args, **kw)


def fmt(v, nd=4):
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "—"
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def pfmt(v):
    """Format nilai parameter untuk label."""
    if isinstance(v, str):
        return v
    try:
        f = float(v)
        return f"{int(f)}" if f.is_integer() else f"{f:g}"
    except (TypeError, ValueError):
        return str(v)


def short_bits(s, n=72):
    s = str(s)
    return s if len(s) <= n else f"{s[:n]}… ({len(s)} bit)"


def load_json_list(s):
    try:
        v = json.loads(s) if isinstance(s, str) else list(s)
        return [int(x) for x in v]
    except Exception:
        return []


# ── Pembaca file ber-cache ───────────────────────────────────────────────────
# Kolom berisi string bit / daftar posisi harus dibaca sebagai teks (jika tidak, "0011…" dibaca sebagai angka
# dan nol di depan hilang).
STR_COLS = {"chromosome", "best_chromosome", "parent1", "parent2", "child1_pre_mutation", "child2_pre_mutation",
            "chromosome_before", "chromosome_after", "current_solution_before", "neighbor_solution",
            "current_solution_after", "best_solution_so_far", "sa_start_solution", "sa_best_solution",
            "tournament1", "tournament2", "points", "mutation_positions", "experiment_id", "individual_id",
            "pair_id", "parent1_id", "parent2_id", "offspring_id"}


@st.cache_data(show_spinner=False)
def _csv(path, mtime, cols=None):
    try:
        dt = {c: str for c in STR_COLS}
        if cols:
            return pd.read_csv(path, usecols=lambda c: c in cols, dtype=dt)
        return pd.read_csv(path, dtype=dt)
    except Exception:
        return pd.DataFrame()


def rd(path, cols=None) -> pd.DataFrame:
    """Baca CSV; bila tidak ada, coba versi terkompresi (.csv.xz / .csv.gz) yang dipakai agar repository kecil."""
    p = Path(path)
    if not p.exists():
        for ext in (".xz", ".gz"):
            alt = Path(str(p) + ext)
            if alt.exists():
                p = alt
                break
        else:
            return pd.DataFrame()
    return _csv(str(p), p.stat().st_mtime, tuple(cols) if cols else None)


@st.cache_data(show_spinner=False)
def _json(path, mtime):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def rj(path) -> dict:
    p = Path(path)
    return _json(str(p), p.stat().st_mtime) if p.exists() else {}


# Seed yang log prosesnya lengkap (ditulis notebook ke results/log_policy.json). Kosong = semua seed lengkap.
FULL_SEEDS = [int(x) for x in rj(RESULTS / "log_policy.json").get("full_log_seeds", [])]


# ═════════════════════════════════════════════════════════════════════════════
# 3. RINGKASAN EKSPERIMEN & LOGIKA "TERBAIK"
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_summary(path, mtime) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "failed" in df.columns:
        df = df[df["failed"].isna() | (df["failed"] == False)]  # noqa: E712
    df["algorithm"] = df["algorithm"].astype(str).replace({"HGA": "Hybrid_GA_SA"})
    if "scenario" not in df:
        df["scenario"] = "direct"
    df["scenario"] = df["scenario"].fillna("direct").astype(str)
    for c in ["k", "seed", "fitness_validation", "accuracy", "precision_macro", "recall_macro", "f1_macro",
              "n_selected", "feature_reduction_pct", "runtime_seconds", "pc_base", "pm_base"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["k", "seed"]).copy()
    df["k"], df["seed"] = df["k"].astype(int), df["seed"].astype(int)
    return df


def make_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Rata-rata antar seed untuk tiap kombinasi (dataset, skenario, algoritma, konfigurasi, k)."""
    keys = ["dataset", "scenario", "algorithm", "config_id", "k"]
    cols = [c for c in METRIC_LABEL if c in df]
    agg = {c: (c, "mean") for c in cols}
    agg["f1_std"] = ("f1_macro", "std")
    agg["fit_std"] = ("fitness_validation", "std")
    agg["n_seeds"] = ("seed", "nunique")
    g = df.groupby(keys, as_index=False).agg(**agg)
    g[["f1_std", "fit_std"]] = g[["f1_std", "fit_std"]].fillna(0.0)
    return g.merge(PARAMS.drop(columns=["base_id"]), on=["algorithm", "config_id"], how="left")


def order_best(df: pd.DataFrame, crit: str, asc: bool) -> pd.DataFrame:
    """Urutkan dari terbaik. Seri → F1 lebih tinggi → fitur lebih sedikit."""
    by, ascending = [crit], [asc]
    for c, a in [("f1_macro", False), ("n_selected", True)]:
        if c in df and c != crit:
            by.append(c)
            ascending.append(a)
    return df.sort_values(by, ascending=ascending, kind="mergesort")


def best_row(df, crit, asc):
    return order_best(df, crit, asc).iloc[0]


def pick(container, label, options, best, key, fmt_fn=str):
    """Selectbox dengan default = opsi terbaik (ditandai ★)."""
    options = list(options)
    idx = options.index(best) if best in options else 0

    def show(v):
        return fmt_fn(v) + ("  ★" if v == options[idx] else "")

    return container.selectbox(label, options, index=idx, format_func=show, key=key)


def run_dir(row) -> Path:
    return RESULTS / str(row["dataset"]) / str(row["algorithm"]) / str(row["experiment_id"])


def cfg_label(cid: str) -> str:
    """Label ringkas konfigurasi, mis. 'GA-01-FIXED · pop 20 · gen 30 · pc 0.7 · pm 0.01'."""
    r = PARAMS[PARAMS.config_id == cid]
    if r.empty:
        return cid
    r = r.iloc[0]
    if r.algorithm == "SA":
        return f"{cid} · T₀ {pfmt(r.p_T0)} · α {pfmt(r.p_cooling)} · iter {pfmt(r.p_iters)}"
    s = f"{cid} · pop {pfmt(r.p_pop)} · gen {pfmt(r.p_gens)} · pc {pfmt(r.p_pc)} · pm {pfmt(r.p_pm)}"
    if r.algorithm == "Hybrid_GA_SA":
        s += f" · SA(T₀ {pfmt(r.p_T0)}, α {pfmt(r.p_cooling)}, {pfmt(r.p_iters)} it)"
    return s


# ── Estimasi biaya evaluasi fitness (agar GA/SA/Hybrid dapat dibandingkan adil) ──
def sa_length(T0, cooling, iters, tf=TF) -> int:
    if cooling >= 1 or T0 <= tf:
        return int(iters)
    return int(min(iters, math.ceil(math.log(T0 / tf) / math.log(1.0 / cooling))))


def init_evals(scenario, pop, algorithm) -> int:
    if scenario != "MICC_CLUSTER":
        return 1 if algorithm == "SA" else 0
    base = (CLUSTER_FACTOR + 1) * pop
    return base + (1 if algorithm == "SA" else 0)


def evals_for_steps(algorithm, scenario, cfg_id, steps: np.ndarray) -> np.ndarray:
    """≈ jumlah evaluasi fitness KNN sampai langkah ke-`steps` (generasi untuk GA/Hybrid, iterasi untuk SA)."""
    steps = np.asarray(steps, dtype=float)
    r = PARAMS[PARAMS.config_id == cfg_id]
    if r.empty:
        return steps
    r = r.iloc[0]
    if algorithm == "SA":
        return init_evals(scenario, 1, "SA") + steps
    pop = int(r.p_pop)
    base = init_evals(scenario, pop, algorithm) + (steps + 1) * pop
    if algorithm == "GA":
        return base
    n_sa = sa_length(r.p_T0, r.p_cooling, r.p_iters)
    return base + steps * ((pop - 2) + 2 * (1 + n_sa))


def trajectory(row) -> pd.DataFrame:
    """Best-so-far fitness per langkah untuk semua algoritma → kolom: step, fitness, error, n_selected, evals."""
    d = run_dir(row)
    alg = row["algorithm"]
    if alg == "SA":
        t = rd(d / "sa_steps.csv", cols=["iteration", "best_fitness_so_far", "best_error_so_far", "best_n_selected"])
        if t.empty:
            return pd.DataFrame()
        t = t.rename(columns={"iteration": "step", "best_fitness_so_far": "fitness", "best_error_so_far": "error",
                              "best_n_selected": "n_selected"})
    else:
        t = rd(d / "best.csv", cols=["generation", "fitness", "error", "n_selected"])
        if t.empty:
            return pd.DataFrame()
        t = t.rename(columns={"generation": "step"})
    t = t.sort_values("step").reset_index(drop=True)
    t["evals"] = evals_for_steps(alg, row["scenario"], row["config_id"], t["step"].to_numpy())
    return t


def stepwise(x, y, grid):
    """Nilai best-so-far (fungsi tangga) pada grid."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = np.clip(np.searchsorted(x, grid, side="right") - 1, 0, len(y) - 1)
    return y[idx]

# ═════════════════════════════════════════════════════════════════════════════
# 4. TAMPILAN (sistem desain: token, CSS, komponen)
# ═════════════════════════════════════════════════════════════════════════════
# Arah desain: laporan riset editorial. Panel ber-hairline tanpa bayangan dan UI yang tenang (prinsip Stripe & Linear:
# warna hanya untuk makna), judul serif dan grafik bergaya publikasi (prinsip Our World in Data & FT).
# Satu elemen khas: "barcode genom" — subset fitur yang dipilih digambar besar dengan warna algoritmanya.
# Dua radius saja: 10 px (panel) dan 6 px (kontrol, label). Tidak ada bayangan.
FONT_UI = "'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');
:root{
  --paper:#F6F7F9; --surface:#FFFFFF; --ink:#10151C; --text2:#3F4854; --muted:#677282; --faint:#99A2AF;
  --line:#E3E6EB; --line2:#EEF0F3; --cell:#E1E5EA;
  --ga:#2A5CAA; --sa:#B9540F; --hy:#7B3FA0; --ok:#1E8E5A; --bad:#C8393F; --warn:#B7791F;
  --ui:'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',sans-serif;
  --serif:'Source Serif 4',Georgia,'Times New Roman',serif;
  --mono:'IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,monospace;
  --r:10px; --r-sm:6px;
}

/* ── dasar ─────────────────────────────────────────────────────────────── */
.stApp{background:var(--paper);color:var(--ink)}
.stApp,.stApp p,.stApp li,.stApp label,.stApp input,.stApp textarea,.stApp td,.stApp th,.stApp button,
.stApp [data-baseweb]{font-family:var(--ui)}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:var(--serif);color:var(--ink);font-weight:600;letter-spacing:-.012em;padding:0}
.stApp h3{font-size:2rem;line-height:1.15;margin:1.6rem 0 .4rem}
.stApp h4{font-size:1.35rem;line-height:1.25;margin:2.8rem 0 .55rem}
.stApp h5{font-family:var(--ui);font-size:.98rem;font-weight:600;color:var(--ink);margin:1.7rem 0 .45rem;padding:0}
.stApp [data-testid="stHeaderActionElements"]{display:none}
.stMarkdown p{font-size:.95rem;line-height:1.65;color:var(--text2)}
[data-testid="stCaptionContainer"],.stApp .stCaption{font-size:.84rem;line-height:1.55;color:var(--muted)!important;opacity:1!important}
.stApp code{font-family:var(--mono);font-size:.8em;background:var(--line2);color:var(--ink);padding:.08rem .35rem;border-radius:4px}
.stApp ::selection{background:#D6E2F5}
.stApp :focus-visible{outline:2px solid var(--ga);outline-offset:2px}
.block-container{max-width:1160px;padding-top:3.75rem;padding-bottom:4rem}
/* chrome Streamlit yang tidak perlu untuk tampilan publik */
[data-testid="stToolbar"],[data-testid="stDecoration"],#MainMenu,footer{display:none!important}
header[data-testid="stHeader"]{background:transparent;pointer-events:none}
header[data-testid="stHeader"] *{pointer-events:auto}
[data-testid="stAlert"]{border-radius:var(--r)}

/* ── bilah atas: tab bergaris bawah ────────────────────────────────────── */
.st-key-appbar{position:sticky;top:0;z-index:90;background:rgba(246,247,249,.94);
  -webkit-backdrop-filter:blur(10px);backdrop-filter:blur(10px);border-bottom:1px solid var(--line);margin:0 0 2.2rem}
.st-key-appbar [data-testid="stHorizontalBlock"]{align-items:center;gap:1rem}
.brand{display:flex;align-items:center;gap:.7rem;white-space:nowrap}
.brand b{font-family:var(--serif);font-size:1.22rem;font-weight:600;letter-spacing:-.01em}
.mark{display:inline-flex;gap:2px;align-items:center}
.mark i{display:block;width:3px;height:20px;border-radius:1px;background:var(--cell)}
.mark i.on{background:var(--ink)}.mark i.hi{background:var(--sa)}
.st-key-nav{width:100%!important;min-width:0;max-width:100%}
.st-key-appbar [data-testid="stColumn"],.st-key-appbar [data-testid="column"]{min-width:0}
.st-key-nav [role="radiogroup"]{gap:.1rem;flex-wrap:nowrap;overflow-x:auto;scrollbar-width:none;justify-content:flex-end}
.st-key-nav [role="radiogroup"]::-webkit-scrollbar{display:none}
.st-key-nav label[data-baseweb="radio"],.st-key-nav label[data-testid="stRadioOption"]{padding:.85rem .9rem .8rem;margin:0;border-radius:0;
  cursor:pointer;white-space:nowrap;background:linear-gradient(var(--ink),var(--ink)) left bottom/0 2px no-repeat;
  transition:background-size .2s ease}
.st-key-nav label[data-baseweb="radio"]>div:first-child,.st-key-nav label[data-testid="stRadioOption"]>div>div:first-child{display:none}
.st-key-nav label[data-baseweb="radio"] p,.st-key-nav label[data-testid="stRadioOption"] p{font-size:.93rem;font-weight:500;color:var(--muted);margin:0;transition:color .15s}
.st-key-nav label[data-baseweb="radio"]:hover p,.st-key-nav label[data-testid="stRadioOption"]:hover p{color:var(--ink)}
.st-key-nav label[data-baseweb="radio"]:has(input:checked),.st-key-nav label[data-testid="stRadioOption"][data-selected="true"]{background-size:100% 2px}
.st-key-nav label[data-baseweb="radio"]:has(input:checked) p,.st-key-nav label[data-testid="stRadioOption"][data-selected="true"] p{color:var(--ink)}

/* ── panel samping "Atur eksperimen" ───────────────────────────────────── */
section[data-testid="stSidebar"]{background:var(--surface);border-right:1px solid var(--line)}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]{padding-bottom:0}
section[data-testid="stSidebar"] .block-container,section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:1rem}
.side-brand{font-family:var(--serif);font-size:1.25rem;font-weight:600;letter-spacing:-.01em;margin-bottom:.2rem}
.side-h{font-size:.82rem;font-weight:600;color:var(--ink);margin:1.2rem 0 .3rem;padding-top:.95rem;border-top:1px solid var(--line2)}
.side-note{font-size:.8rem;color:var(--muted);line-height:1.5}
section[data-testid="stSidebar"] label p{font-size:.82rem;color:var(--text2)}

/* ── kontrol input ─────────────────────────────────────────────────────── */
[data-baseweb="select"]>div{border-radius:var(--r-sm);border-color:var(--line);background:var(--surface);min-height:2.4rem}
[data-baseweb="select"]>div:hover{border-color:#C3C9D2}
.stButton>button,.stDownloadButton>button{border-radius:var(--r-sm);border:1px solid var(--line);background:var(--surface);color:var(--ink);
  font-weight:500;font-size:.88rem;padding:.4rem .9rem;transition:border-color .15s}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--ink);background:var(--surface);color:var(--ink)}
/* radio horizontal di dalam halaman = kontrol segmen */
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] [role="radiogroup"]{gap:.3rem;flex-wrap:wrap}
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-baseweb="radio"],.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-testid="stRadioOption"]{
  padding:.3rem .8rem;margin:0;border:1px solid var(--line);border-radius:var(--r-sm);background:var(--surface);cursor:pointer;transition:border-color .15s}
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-baseweb="radio"]:hover,.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-testid="stRadioOption"]:hover{border-color:#B5BCC7}
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-baseweb="radio"]>div:first-child,
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-testid="stRadioOption"]>div>div:first-child{display:none}
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label p{font-size:.86rem;margin:0;color:var(--text2)}
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked),
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"]{background:var(--ink);border-color:var(--ink)}
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p,
.stElementContainer:not(.st-key-nav) [data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] p{color:#fff}
/* tab bergaris bawah */
.stTabs [data-baseweb="tab-list"]{gap:.4rem;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{padding:.6rem .35rem;margin-right:1rem;background:transparent;height:auto}
.stTabs [data-baseweb="tab"] p{font-size:.93rem;font-weight:500;color:var(--muted);margin:0}
.stTabs [aria-selected="true"] p{color:var(--ink)}
.stTabs [data-baseweb="tab-highlight"]{background:var(--ink);height:2px}
.stTabs [data-baseweb="tab-border"]{display:none}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:var(--r);background:var(--surface)}
[data-testid="stExpander"] summary p{font-size:.93rem;font-weight:500;color:var(--ink)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:var(--r);overflow:hidden;background:var(--surface)}
[data-testid="stSlider"] [role="slider"]{background:var(--ink)}
[class*="st-key-chartcard"]{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:1rem 1.1rem .5rem;gap:.15rem}
.ct{font-family:var(--serif);font-size:1.02rem;font-weight:600;letter-spacing:-.005em;color:var(--ink);line-height:1.35}

/* ── kepala halaman & judul bagian ─────────────────────────────────────── */
.pagehead{max-width:68ch;margin:.2rem 0 1.8rem}
.stApp .pagehead h1{font-family:var(--serif);font-size:clamp(2rem,3.6vw,2.7rem);font-weight:600;letter-spacing:-.022em;line-height:1.12;margin:0 0 .6rem}
.pagehead p{font-size:1.04rem;line-height:1.6;color:var(--muted);margin:0}
.sec{margin:3.6rem 0 1.3rem;padding-top:1.5rem;border-top:1px solid var(--line)}
.stApp .sec h2{font-family:var(--serif);font-size:1.7rem;font-weight:600;letter-spacing:-.016em;line-height:1.2;margin:0;padding:0}
.sec p{font-size:1rem;line-height:1.6;color:var(--muted);margin:.5rem 0 0;max-width:68ch}

/* ── hero ──────────────────────────────────────────────────────────────── */
.hero{display:grid;grid-template-columns:minmax(0,7fr) minmax(0,5fr);gap:1.2rem 3.5rem;align-items:end;margin:.6rem 0 2rem}
.stApp .hero h1{font-family:var(--serif);font-size:clamp(2.3rem,4.6vw,3.6rem);line-height:1.05;font-weight:600;letter-spacing:-.025em;
  margin:0;max-width:16ch;color:var(--ink)}
.stApp .hero .lead{font-size:1.05rem;line-height:1.65;color:var(--text2);margin:0;max-width:46ch}
.fig{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);margin:0 0 .5rem;overflow:hidden}
.fig-head{display:flex;flex-wrap:wrap;gap:.3rem 1.5rem;justify-content:space-between;align-items:baseline;padding:1.1rem 1.4rem .8rem}
.fig-title{display:flex;align-items:center;gap:.6rem;font-family:var(--serif);font-size:1.12rem;font-weight:600;color:var(--ink)}
.fig-title .sub{font-family:var(--ui);font-size:.9rem;font-weight:400;color:var(--muted)}
.fig-meta{font-size:.88rem;color:var(--muted)}.fig-meta b{color:var(--ink);font-weight:600}
.fig-body{padding:0 1.4rem 1rem}
.fig .gene i{height:68px}
.fig .gene.digits i{height:56px}
.gene-axis{display:flex;flex-wrap:wrap;justify-content:space-between;gap:.3rem 1rem;margin-top:.55rem;font-size:.78rem;color:var(--muted)}
.gene-axis .lg{display:inline-flex;align-items:center;gap:.4rem;margin-right:1rem}
.gene-axis .lg i{display:inline-block;width:.75rem;height:.75rem;border-radius:2px;background:var(--cell)}
.gene-axis .lg i.on{background:var(--c,var(--ink))}
.stats,.kpis{display:flex;flex-wrap:wrap;background:var(--surface);overflow:hidden}
.stats{border-top:1px solid var(--line)}
.stats>div,.kpi{box-sizing:border-box}
.stats>div{flex:1 1 140px;padding:.9rem 1.4rem;border-right:1px solid var(--line);border-bottom:1px solid var(--line);margin:0 -1px -1px 0}
.stats .l{font-size:.8rem;color:var(--muted)}
.stats .v{font-size:1.55rem;font-weight:500;letter-spacing:-.02em;line-height:1.25;font-variant-numeric:tabular-nums}
.pills{display:flex;flex-wrap:wrap;gap:.4rem;padding:.8rem 1.4rem;border-top:1px solid var(--line);background:var(--paper)}
.pill{display:inline-flex;gap:.45rem;align-items:baseline;border:1px solid var(--line);background:var(--surface);border-radius:var(--r-sm);
  padding:.16rem .6rem;font-size:.8rem;color:var(--ink);white-space:nowrap}
.pill em{font-style:normal;color:var(--muted)}
.pill.alg{border-color:transparent;color:#fff;font-weight:500}
.run-title{display:flex;align-items:center;gap:.55rem;font-weight:600;font-size:.98rem}
.run-title span.sub{font-weight:400;color:var(--muted)}
.swatch{display:inline-block;width:.7rem;height:.7rem;border-radius:2px;background:var(--c,var(--ink))}
/* ringkasan run di halaman selain Ringkasan */
.runbar{display:grid;grid-template-columns:auto minmax(120px,1fr) auto;gap:1.2rem;align-items:center;background:var(--surface);
  border:1px solid var(--line);border-radius:var(--r);padding:.75rem 1.1rem;margin:0 0 1.8rem}
.runbar .gene i{height:14px}
.runbar .rb-meta{font-size:.84rem;color:var(--muted);white-space:nowrap}.runbar .rb-meta b{color:var(--ink);font-weight:600}

/* ── barcode genom (solusi biner) ──────────────────────────────────────── */
.gene{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr));gap:2px}
.gene i{display:block;height:56px;background:var(--cell);border-radius:1px}
.gene i.on{background:var(--on,var(--ink))}
.gene.digits i{display:flex;align-items:center;justify-content:center;font-family:var(--mono);font-size:.76rem;font-style:normal;color:var(--muted)}
.gene.digits i.on{color:#fff}
.gene.reveal i{animation:geneIn .6s ease-out both;animation-delay:calc(var(--i)*3ms)}
@keyframes geneIn{from{transform:scaleY(.15);opacity:0}to{transform:scaleY(1);opacity:1}}
@media (prefers-reduced-motion:reduce){.gene.reveal i{animation:none}.st-key-nav label[data-baseweb="radio"]{transition:none}}

/* ── angka ringkas ─────────────────────────────────────────────────────── */
.kpis{border:1px solid var(--line);border-radius:var(--r);margin:0 0 .4rem}
.kpi{flex:1 1 170px;padding:.95rem 1.2rem;border-right:1px solid var(--line);border-bottom:1px solid var(--line);margin:0 -1px -1px 0}
.kpi .l{font-size:.8rem;color:var(--muted)}
.kpi .v{font-size:1.7rem;font-weight:500;letter-spacing:-.02em;line-height:1.25;margin-top:.1rem;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.kpi .s{font-size:.78rem;color:var(--muted);margin-top:.15rem;line-height:1.4}

/* ── kartu algoritma ───────────────────────────────────────────────────── */
.algos{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem;margin:.4rem 0 1rem}
.algo{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:1.25rem 1.35rem 1.1rem}
.algo.win{border-color:var(--c);box-shadow:0 0 0 1px var(--c)}
.algo-head{display:flex;align-items:center;gap:.55rem;font-weight:600;font-size:1rem}
.badge{margin-left:auto;font-size:.76rem;font-weight:500;padding:.14rem .6rem;border-radius:var(--r-sm);background:var(--c);color:#fff}
.algo-main{display:flex;align-items:baseline;gap:.6rem;margin:1.1rem 0 .7rem}
.algo-main .big{font-size:2.6rem;font-weight:500;letter-spacing:-.035em;line-height:1;font-variant-numeric:tabular-nums}
.algo-main .unit{font-size:.85rem;color:var(--muted)}
.meter{height:4px;background:var(--line2);border-radius:99px;overflow:hidden}
.meter i{display:block;height:100%;background:var(--c);border-radius:99px}
.algo dl{display:grid;grid-template-columns:auto 1fr;margin:1.1rem 0 0;font-size:.86rem}
.algo dt,.algo dd{margin:0;padding:.5rem 0;border-top:1px solid var(--line2)}
.algo dt{color:var(--muted);padding-right:1rem}.algo dd{text-align:right;color:var(--ink);font-variant-numeric:tabular-nums}

/* ── komponen isi ──────────────────────────────────────────────────────── */
.note{border:1px solid var(--line);border-left:3px solid var(--c,var(--ga));background:var(--surface);padding:.8rem 1.15rem;
  border-radius:var(--r);margin:.7rem 0 1.1rem;font-size:.93rem;line-height:1.6;color:var(--text2)}
.note b.t{display:block;margin-bottom:.15rem;color:var(--ink);font-weight:600}
.card{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:1.05rem 1.25rem;margin:.4rem 0 1rem;font-size:.93rem;line-height:1.6;color:var(--text2)}
.stApp .card h4{font-family:var(--ui);font-size:1rem;font-weight:600;margin:0 0 .35rem}
.flow{display:flex;flex-wrap:wrap;gap:.6rem;margin:.7rem 0 1.2rem;counter-reset:s}
.step{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:.7rem .9rem .75rem;flex:1 1 150px;min-width:140px;counter-increment:s}
.step::before{content:counter(s);display:inline-block;width:1.35rem;height:1.35rem;line-height:1.35rem;text-align:center;font-size:.74rem;
  font-weight:600;border-radius:50%;background:var(--line2);color:var(--text2);margin-right:.45rem}
.step b{font-size:.92rem;color:var(--ink);font-weight:600}
.step span{display:block;font-size:.82rem;color:var(--muted);margin-top:.3rem;line-height:1.45}
.step.hl{border-color:var(--c);box-shadow:inset 3px 0 0 var(--c)}
.step.hl::before{background:var(--c);color:#fff}
.tag{display:inline-block;padding:.18rem .6rem;border-radius:var(--r-sm);font-weight:600;font-size:.82rem}
.tag.acc{background:#DDF1E6;color:#0F5E38}.tag.rej{background:#F9E1E2;color:#8C2328}
.bitwrap{display:grid;grid-template-columns:150px minmax(0,1fr);gap:.6rem;margin:.5rem 0 .4rem;align-items:start}
.bit-labels .bl{height:30px;display:flex;align-items:center;font-size:.82rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bit-labels .bl.rl{height:18px;font-size:.7rem;color:var(--faint)}
.bit-scroll{overflow-x:auto;padding-bottom:.45rem}
.bit-grid{display:grid;grid-template-columns:repeat(var(--n),minmax(24px,1fr));min-width:calc(var(--n)*24px);height:30px;gap:2px;align-items:center}
.bit-grid i{display:flex;align-items:center;justify-content:center;font-style:normal;font-family:var(--mono);font-size:.76rem;height:26px;border-radius:3px;
  background:var(--cell);color:var(--muted)}
.bit-grid i.on{background:var(--ink);color:#fff}
.bit-grid i.f{outline:2px solid var(--warn);outline-offset:-2px}
.bit-grid i.s{outline:2px solid var(--hy);outline-offset:-2px}
.bit-grid.ruler{height:18px}
.bit-grid.ruler i{background:none;height:auto;font-size:.62rem;color:var(--faint)}
.legend{font-size:.8rem;color:var(--muted);display:flex;gap:1.1rem;flex-wrap:wrap;margin:.2rem 0 .7rem}
.legend i{display:inline-block;width:.8rem;height:.8rem;border-radius:2px;vertical-align:-.1rem;margin-right:.35rem;background:var(--cell)}
.legend i.on{background:var(--ink)}.legend i.f{outline:2px solid var(--warn);outline-offset:1px}.legend i.s{outline:2px solid var(--hy);outline-offset:1px}
.pros{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
.guide{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:1.4rem 2.2rem;margin:.4rem 0 0}
.guide>div{border-top:2px solid var(--ink);padding-top:.85rem}
.guide b{display:block;font-family:var(--serif);font-size:1.12rem;font-weight:600;margin-bottom:.3rem;color:var(--ink)}
.guide span{display:block;font-size:.9rem;line-height:1.55;color:var(--muted)}
.foot{margin:3.5rem 0 .5rem;padding-top:1.1rem;border-top:1px solid var(--line);display:flex;justify-content:space-between;gap:1rem;
  flex-wrap:wrap;font-size:.82rem;color:var(--muted)}
.foot code{font-size:.78rem}

/* ── halaman Metode ────────────────────────────────────────────────────── */
.st-key-method_view,.st-key-method_view>div{width:100%!important}
.intro{display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:2.6rem;background:var(--surface);border:1px solid var(--line);border-radius:var(--r);
  padding:1.9rem 2.1rem;margin:1.4rem 0 1rem}
.kick{display:flex;align-items:center;gap:.55rem;font-size:.88rem;color:var(--muted);margin-bottom:.7rem}
.stApp .intro h2{font-family:var(--serif);font-size:1.8rem;font-weight:600;line-height:1.2;letter-spacing:-.016em;margin:0 0 .7rem}
.intro p{font-size:.98rem;line-height:1.65;color:var(--text2);max-width:62ch}
.analogy{border-left:3px solid var(--c);padding:.15rem 0 .15rem 1rem;margin-top:1.1rem;font-size:.94rem;line-height:1.65;color:var(--text2);max-width:62ch}
.analogy b{color:var(--ink)}
.facts{display:flex;flex-direction:column;justify-content:center;gap:1.1rem;border-left:1px solid var(--line);padding-left:2rem}
.facts span{display:block;font-size:.8rem;color:var(--muted)}.facts b{font-size:1.12rem;font-weight:600;color:var(--ink);overflow-wrap:anywhere}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem;margin-bottom:1rem}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:1.25rem 1.4rem;font-size:.92rem;line-height:1.62;color:var(--text2)}
.tile::before{content:"";display:block;width:28px;height:3px;border-radius:2px;background:var(--c);margin-bottom:.9rem}
.stApp .tile h4{font-family:var(--serif);margin:0 0 .35rem;padding:0;font-size:1.12rem}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:1.3rem 1.5rem}
.gloss{display:flex;flex-wrap:wrap;gap:.5rem;margin:.2rem 0 .4rem}
.gloss span{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-sm);padding:.3rem .75rem;font-size:.84rem;color:var(--muted)}
.gloss b{color:var(--ink);margin-right:.35rem}

/* linimasa langkah */
.tl{margin:.7rem 0 1.4rem}
.tl-item{display:grid;grid-template-columns:34px minmax(0,1fr);gap:1.1rem;position:relative;padding-bottom:1rem}
.tl-item:not(:last-child)::before{content:"";position:absolute;left:16.5px;top:38px;bottom:2px;width:1px;background:var(--line)}
.tl-num{width:34px;height:34px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:600;font-size:.9rem;
  background:var(--surface);color:var(--c);border:1.5px solid var(--c)}
.tl-card{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:1.6rem;background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:1.2rem 1.4rem}
.tl-card.solo{grid-template-columns:1fr}
.stApp .tl-card h4{font-family:var(--serif);margin:0 0 .4rem;padding:0;font-size:1.12rem}
.tl-tags{display:flex;gap:.35rem;flex-wrap:wrap}.tl-tags:not(:empty){margin-bottom:.55rem}
.tl-tag{font-size:.76rem;font-weight:500;padding:.14rem .55rem;border-radius:var(--r-sm);color:var(--ink);background:color-mix(in srgb,var(--c) 10%,#fff)}
.tl-tag.loop{background:var(--line2);color:var(--muted)}
.tl-d{font-size:.93rem;line-height:1.65;color:var(--text2)}
.tl-why{margin-top:.75rem;padding-top:.75rem;border-top:1px solid var(--line2);font-size:.86rem;line-height:1.55;color:var(--muted)}
.tl-why b{color:var(--ink)}
.tl-ex{background:var(--paper);border-radius:var(--r-sm);padding:.9rem 1rem;align-self:start;min-width:0}
.tl-exh{font-size:.78rem;font-weight:600;color:var(--muted);margin-bottom:.5rem}
.calc{font-family:var(--mono);font-size:.78rem;line-height:1.8;color:var(--text2);overflow-wrap:anywhere}.calc b{color:var(--ink);font-weight:500}
.chr{display:flex;align-items:center;gap:.6rem;margin:.28rem 0;flex-wrap:wrap}
.chr-l{font-size:.78rem;font-weight:600;color:var(--muted);min-width:56px}
.chr-b{display:inline-flex;gap:3px}
.chr-b i{font-style:normal;font-family:var(--mono);font-size:.72rem;font-weight:500;width:21px;height:25px;border-radius:4px;display:flex;align-items:center;justify-content:center}
.chr-b i.on{background:var(--c,var(--ga));color:#fff}.chr-b i.off{background:var(--cell);color:var(--muted)}
.chr-b i.hl{outline:2px solid var(--warn);outline-offset:1px}
.chr-n{font-size:.78rem;color:var(--muted)}
.vs-wrap{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:.3rem 1.1rem}
.stApp table.vs{width:100%;border-collapse:collapse;font-size:.9rem;margin:0}
.vs th,.vs td{text-align:left;padding:.85rem .7rem;border:0!important;border-bottom:1px solid var(--line)!important;color:var(--text2);vertical-align:top}
.vs th{color:var(--ink);font-weight:600}.vs td:first-child{font-weight:500;color:var(--ink)}.vs tr:last-child td{border-bottom:0!important}
.dot{display:inline-block;width:.65rem;height:.65rem;border-radius:2px;margin-right:.45rem}
.next{margin:2rem 0 0;font-size:.9rem;color:var(--muted)}.next b{color:var(--ink)}

/* ── responsif ─────────────────────────────────────────────────────────── */
@media (max-width:900px){
  .block-container{padding-left:1rem;padding-right:1rem}
  .brand{margin-left:2.4rem}
  .hero{grid-template-columns:1fr}
  .stApp .hero h1{max-width:none}
  .runbar{grid-template-columns:1fr}
  .st-key-appbar [data-testid="stHorizontalBlock"]{flex-direction:column;align-items:stretch;gap:0}
  .st-key-nav [role="radiogroup"]{justify-content:flex-start}
  .intro{grid-template-columns:1fr;padding:1.4rem}
  .facts{border-left:0;border-top:1px solid var(--line);padding:1rem 0 0}
  .tl-card{grid-template-columns:1fr}
}
@media (max-width:760px){.pros{grid-template-columns:1fr}.bitwrap{grid-template-columns:84px minmax(0,1fr)}.bit-labels .bl{font-size:.72rem}.fig-head,.fig-body,.pills{padding-left:1rem;padding-right:1rem}
  .stats>div{padding-left:1rem;padding-right:1rem}}
@media (max-width:520px){.tl-item{grid-template-columns:28px minmax(0,1fr);gap:.6rem}
  .tl-num{width:28px;height:28px;font-size:.8rem}.tl-item:not(:last-child)::before{left:13.5px;top:32px}.tl-card{padding:1rem}
  .chr-b i{width:18px}}
/* tanpa sidebar: semua pilihan ada di halaman */
section[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"]{display:none!important}
.st-key-picker{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:1rem 1.2rem .6rem;margin:.4rem 0 1rem}
.pk-h{display:flex;align-items:baseline;gap:.6rem;flex-wrap:wrap;margin-bottom:.4rem}
.pk-h b{font-size:1.02rem;letter-spacing:-.01em}.pk-h span{font-size:.84rem;color:var(--muted)}
.st-key-dsbar{margin:.2rem 0 .3rem}
.dsl{font-size:.82rem;color:var(--muted);margin:0 0 .1rem}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(s: str):
    st.markdown(s, unsafe_allow_html=True)


def section(title: str, sub: str | None = None):
    """Judul bagian bergaya editorial: garis tipis, judul serif, satu kalimat penjelas."""
    html(f'<div class="sec"><h2>{title}</h2>' + (f"<p>{sub}</p>" if sub else "") + "</div>")


def pagehead(title: str, sub: str | None = None):
    """Kepala halaman: judul serif besar + satu kalimat penjelas, rata kiri. Dipakai sama di semua halaman."""
    html(f'<div class="pagehead"><h1>{title}</h1>' + (f"<p>{sub}</p>" if sub else "") + "</div>")


def guide(items):
    """items: [(judul, keterangan)] — penunjuk ke halaman lain, tanpa nomor karena bukan urutan wajib."""
    cells = "".join(f"<div><b>{t}</b><span>{d}</span></div>" for t, d in items)
    html(f'<div class="guide">{cells}</div>')


def kpis(items):
    """items: [(label, value, sub|None)]"""
    cells = "".join(f'<div class="kpi"><div class="l">{l}</div><div class="v">{v}</div>'
                    f'{f"<div class=s>{s}</div>" if s else ""}</div>' for l, v, s in items)
    html(f'<div class="kpis">{cells}</div>')


def note(text, color=GA_C, title=None):
    t = f'<b class="t">{title}</b>' if title else ""
    html(f'<div class="note" style="--c:{color}">{t}{text}</div>')


def flow(steps, hl=(), color=GA_C):
    """steps: [(judul, keterangan)]; hl: indeks langkah yang disorot."""
    cells = "".join(f'<div class="step{" hl" if i in hl else ""}"><b>{a}</b><span>{b}</span></div>'
                    for i, (a, b) in enumerate(steps))
    html(f'<div class="flow" style="--c:{color}">{cells}</div>')


def style_fig(fig, h=380, title=None, legend=True):
    """Tema Plotly seragam: IBM Plex Sans, grid horizontal tipis, tooltip putih. Judul dipindah ke kartu HTML (lihat plot())."""
    names = {t.name for t in fig.data if t.name and t.showlegend is not False}
    many = len(names) > 3
    fig.update_layout(template="plotly_white", height=h, meta=title,
                      margin=dict(l=8, r=8, t=14 if (many or not legend) else 38, b=8),
                      font=dict(family=FONT_UI, size=12.5, color=INK),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE,
                      hoverlabel=dict(bgcolor="#fff", bordercolor=LINE, font=dict(family=FONT_UI, size=12.5, color=INK)),
                      showlegend=legend)
    if many:   # banyak entri: legenda vertikal di kanan agar tidak menumpuk
        fig.update_layout(legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.01, font=dict(size=12)))
    else:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(size=12)))
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor="#D5D9E0", tickfont=dict(color=MUTED),
                     title_font=dict(color=MUTED, size=12))
    fig.update_yaxes(gridcolor="#EEF0F3", zerolinecolor="#D9DDE3", showline=False, tickfont=dict(color=MUTED),
                     title_font=dict(color=MUTED, size=12))
    return fig


def gene_strip(n_total, on_idx, max_cells=240, color=None, reveal=False, digits=False):
    """Barcode solusi biner: sel berwarna = fitur terpilih. digits=True menulis angka 1/0 di tiap sel (hanya bila tiap fitur
    mendapat selnya sendiri). Jika fitur sangat banyak, sel digabung per bin dan angka tidak dipakai."""
    on = set(int(i) for i in on_idx)
    if n_total <= 0:
        return ""
    exact = n_total <= max_cells
    if exact:
        n = n_total
        cells = [("on" if i in on else "", 1.0) for i in range(n_total)]
    else:
        n = max_cells
        edges = np.linspace(0, n_total, n + 1).astype(int)
        arr = np.zeros(n_total, dtype=bool)
        arr[list(on)] = True
        cells = []
        for a, b in zip(edges[:-1], edges[1:]):
            frac = float(arr[a:max(b, a + 1)].mean())
            cells.append(("on", 0.14 + 0.86 * frac) if frac > 0 else ("", 1.0))
    show = digits and exact
    parts = []
    for i, (cls, op) in enumerate(cells):
        st_ = f"--i:{i};" + (f"opacity:{op:.2f};" if cls and op < 1 else "")
        parts.append(f'<i class="{cls}" style="{st_}">{("1" if cls else "0") if show else ""}</i>')
    sty = f"--n:{n};" + (f"--on:{color};" if color else "")
    return f'<div class="gene{" reveal" if reveal else ""}{" digits" if show else ""}" style="{sty}">{"".join(parts)}</div>'


BIT_W = 500            # lebar jendela (jumlah bit) bila kromosom lebih panjang dari ini
_BIT_N = itertools.count()


def bit_rows(rows, flips_cls="f", max_cells=None, names=None):
    """rows: [(label, bitstring, posisi_disorot, kelas_sorot['f'|'s'])].
    Setiap bit digambar sebagai kotak berisi angka aslinya (0/1), jadi tetap terbaca walau berwarna.
    Semua baris berbagi satu bidang yang bisa digeser ke samping. Bila kromosom lebih dari 500 bit (mis. ribuan fitur),
    sebuah slider memilih jendela bit, otomatis diarahkan ke bit yang disorot; bit di dalam jendela tetap persis sama dengan log run, tidak pernah diringkas."""
    rows = [(l, str(b).strip(), set(int(x) for x in (h if h is not None else [])), c) for l, b, h, c in rows]
    rows = [r for r in rows if r[1]]
    if not rows:
        return
    n = max(len(r[1]) for r in rows)
    hls = sorted(set().union(*[r[2] for r in rows]))
    start, end = 0, n
    if n > BIT_W:
        first = hls[0] if hls else 0
        default = int(max(0, (first // 100) * 100 - 200))
        sig = hashlib.md5(str(hls).encode()).hexdigest()[:8]
        start = int(st.slider("Geser jendela: tampilkan bit mulai dari", 0, max(n - 1, 1), min(default, max(n - 1, 0)), step=100,
                              key=f"bitwin|{next(_BIT_N)}|{n}|{sig}"))
        end = min(n, start + BIT_W)
        st.caption(f"Menampilkan bit {start} sampai {end - 1} dari {n:,}. Geser slider untuk pindah jendela; "
                   "geser bidang di bawah untuk melihat bit di dalam jendela.")
    cols = end - start
    ruler = "".join(f"<i>{i}</i>" for i in range(start, end))
    labels = "".join(f'<div class="bl" title="{l}">{l}</div>' for l, _, _, _ in rows)

    def cells(bits, hl, cls):
        out = []
        for i in range(start, min(end, len(bits))):
            c = ("on" if bits[i] == "1" else "") + ((" " + cls) if i in hl else "")
            t = f' title="bit {i}: {str(names[i]).replace(chr(34), "")}"' if names and i < len(names) else ""
            out.append(f'<i class="{c.strip()}"{t}>{bits[i]}</i>')
        return "".join(out)

    grids = "".join(f'<div class="bit-grid" style="--n:{cols}">{cells(b, h, c)}</div>' for _, b, h, c in rows)
    html(f'<div class="bitwrap"><div class="bit-labels"><div class="bl rl">bit ke-</div>{labels}</div>'
         f'<div class="bit-scroll"><div class="bit-grid ruler" style="--n:{cols}">{ruler}</div>{grids}</div></div>')
    if hls:
        shown = ", ".join(str(p) for p in hls[:30]) + (f", … (+{len(hls) - 30})" if len(hls) > 30 else "")
        st.caption(f"Bit yang disorot (posisi mulai dari 0): {shown}.")


def bit_legend(extra=None):
    items = '<span><i class="on"></i>bit 1 = fitur dipilih</span><span><i></i>bit 0 = tidak dipilih</span>'
    if extra:
        items += extra
    html(f'<div class="legend">{items}</div>')


# ═════════════════════════════════════════════════════════════════════════════
# 5. MEMUAT HASIL & SIDEBAR PEMILIH
# ═════════════════════════════════════════════════════════════════════════════
if not SUMMARY.exists():
    st.error("`results/experiment_summary.csv` tidak ditemukan. Salin folder `results/` dari notebook ke "
             "folder yang sama dengan `app.py`.")
    st.stop()
SUMM = load_summary(str(SUMMARY), SUMMARY.stat().st_mtime)
if SUMM.empty:
    st.warning("`experiment_summary.csv` kosong. Jalankan eksperimen di notebook terlebih dahulu.")
    st.stop()
GROUPS = make_groups(SUMM)


CRIT, ASC = "fitness_validation", True          # satu-satunya kriteria "terbaik": fitness validasi (makin kecil makin baik)
CRIT_LABEL = "Fitness validasi (↓ lebih kecil lebih baik)"
SEL, ROW, RDIR, META, DS = {}, None, None, {}, None


class _Silent:
    """Pengganti container saat pemilih tidak ditampilkan: selectbox langsung mengembalikan pilihan terbaik."""
    def selectbox(self, label, options, index=0, **kw):
        return list(options)[index]

    def next(self):
        return self


class _Slots:
    """Menyebar widget ke deretan kolom (4 per baris) di dalam sebuah container."""
    def __init__(self, parent, n=4):
        self.parent, self.n, self.i, self.cols = parent, n, 0, []

    def next(self):
        if self.i % self.n == 0:
            self.cols = self.parent.columns(self.n)
        c = self.cols[self.i % self.n]
        self.i += 1
        return c


def experiment_picker(ds, full):
    """Pilih skenario, algoritma, parameter, dan k untuk dataset `ds`. Seed tidak dipilih: proses selalu dari run
    berlog lengkap (seed 42), sedangkan hasil akhir memakai rata-rata semua seed. full=False: pakai kombinasi terbaik."""
    G1 = GROUPS[GROUPS.dataset == ds]
    if "reset_n" not in st.session_state:
        st.session_state["reset_n"] = 0
    ctx = st.session_state["reset_n"]
    if full:
        box = st.container(key="picker")
        with box:
            h1, h2 = st.columns([4, 1.3], vertical_alignment="center")
            h1.markdown('<div class="pk-h"><b>Pilih eksperimen</b><span>Opsi bertanda ★ adalah kombinasi dengan fitness validasi terbaik.</span></div>',
                        unsafe_allow_html=True)
            if h2.button("↺ Kombinasi terbaik", key="btn_reset"):
                st.session_state["reset_n"] += 1
                st.rerun()
        slots = _Slots(box)
    else:
        box, slots = None, _Silent()

    scen_opts = sorted(G1["scenario"].unique(), key=lambda x: (x != "direct", x))
    scen = pick(slots.next(), "Skenario", scen_opts, best_row(G1, CRIT, ASC)["scenario"], f"sc|{ctx}|{ds}", lambda x: SCEN_NAME.get(x, x))
    G2 = G1[G1.scenario == scen]
    alg_opts = [a for a in ALG_KEYS if a in set(G2["algorithm"])] + sorted(set(G2["algorithm"]) - set(ALG_KEYS))
    alg = pick(slots.next(), "Algoritma", alg_opts, best_row(G2, CRIT, ASC)["algorithm"], f"al|{ctx}|{ds}|{scen}", lambda a: ALG_NAME.get(a, a))
    sub = G2[G2.algorithm == alg]

    fixed, chosen = [], []
    for col, label in PARAM_SPEC.get(alg, []):
        if col not in sub:
            continue
        vals = sorted(sub[col].dropna().unique().tolist(), key=lambda v: (isinstance(v, str), v))
        if not vals:
            continue
        if len(vals) == 1:
            fixed.append((label, vals[0]))
            sub = sub[sub[col] == vals[0]]
            continue
        v = pick(slots.next(), label, vals, best_row(sub, CRIT, ASC)[col],
                 f"{col}|{ctx}|{ds}|{scen}|{alg}|{'|'.join(map(str, chosen))}", pfmt)
        chosen.append(v)
        sub = sub[sub[col] == v]
    cfgs = sorted(sub["config_id"].unique())
    if len(cfgs) > 1:
        cfg = pick(slots.next(), "Konfigurasi", cfgs, best_row(sub, CRIT, ASC)["config_id"],
                   f"cf|{ctx}|{ds}|{scen}|{alg}|{'|'.join(map(str, chosen))}")
    else:
        cfg = cfgs[0]
    sub = sub[sub.config_id == cfg]
    k = pick(slots.next(), "Jumlah tetangga (k)", sorted(sub["k"].unique()), int(best_row(sub, CRIT, ASC)["k"]),
             f"k|{ctx}|{ds}|{scen}|{alg}|{cfg}", lambda v: f"k = {v}")
    if box is not None and fixed:
        box.caption("Terkunci oleh konfigurasi: " + " · ".join(f"{l} {pfmt(v)}" for l, v in fixed))

    R = SUMM[(SUMM.dataset == ds) & (SUMM.scenario == scen) & (SUMM.algorithm == alg) &
             (SUMM.config_id == cfg) & (SUMM.k == k)]
    seeds = set(R["seed"].unique())
    pref = [x for x in FULL_SEEDS if x in seeds] or ([42] if 42 in seeds else [])
    seed = pref[0] if pref else int(best_row(R, CRIT, ASC)["seed"])
    row = R[R.seed == seed].iloc[0]
    return dict(ds=ds, scen=scen, alg=alg, cfg=cfg, k=int(k), seed=int(seed), crit=CRIT, asc=ASC, crit_label=CRIT_LABEL,
                n_seeds=int(R["seed"].nunique())), row


def activate(ds, full):
    """Tetapkan run aktif (SEL, ROW, RDIR, META). full=True menampilkan pemilih di halaman."""
    global SEL, ROW, RDIR, META
    SEL, ROW = experiment_picker(ds, full)
    RDIR = run_dir(ROW)
    META = rj(RDIR / "metadata.json")


def prep_dir(ds=None) -> Path:
    return RESULTS / "preprocessing" / (ds or SEL["ds"])


@st.cache_data(show_spinner=False)
def _feature_names(path, mtime):
    try:
        return list(pd.read_csv(path, nrows=0).columns)
    except Exception:
        return []


def original_feature_names(ds) -> list:
    p = prep_dir(ds) / "X_train.csv"
    return _feature_names(str(p), p.stat().st_mtime) if p.exists() else []


def position_names(meta, ds) -> list:
    """Nama fitur untuk tiap posisi bit kromosom (memperhitungkan penyaringan MICC)."""
    orig = original_feature_names(ds)
    idx = meta.get("micc_selected_indices")
    n_bits = len(str(meta.get("best_mask", "")))
    if orig and idx and len(idx) == n_bits:
        return [orig[i] if i < len(orig) else f"F{i + 1}" for i in idx]
    if orig and len(orig) == n_bits:
        return orig
    return [f"F{i + 1}" for i in range(n_bits)]


def fdisp(ds, name) -> str:
    a = DATASET_INFO.get(ds, {}).get("alias", {}).get(str(name))
    return f"{name} · {a}" if a else str(name)


# ═════════════════════════════════════════════════════════════════════════════
# 6. BILAH APLIKASI, HERO, FOOTER
# ═════════════════════════════════════════════════════════════════════════════
BRAND_MARK = ('<span class="mark" aria-hidden="true"><i class="on"></i><i></i><i class="on"></i><i class="on"></i>'
              '<i class="hi"></i><i></i><i class="on"></i><i></i></span>')


def run_pills(with_alg=False):
    """Deretan label 'kunci nilai' untuk run terpilih. Dataset dan algoritma sudah ada di judul gambar, jadi tidak diulang."""
    alg_c = ALG_COLOR.get(SEL["alg"], INK)
    p = []
    if with_alg:
        p.append(f'<span class="pill alg" style="background:{alg_c}">{ALG_SHORT.get(SEL["alg"], SEL["alg"])}</span>')
    p += [f'<span class="pill"><em>Skenario</em>{SCEN_NAME.get(SEL["scen"], SEL["scen"])}</span>',
          f'<span class="pill"><em>Konfigurasi</em>{SEL["cfg"]}</span>', f'<span class="pill"><em>k</em>{SEL["k"]}</span>']
    return f'<div class="pills">{"".join(p)}</div>'


def render_appbar():
    """Bilah atas yang menempel saat di-scroll (merek dan halaman), lalu pilihan dataset yang berlaku di semua halaman."""
    with st.container(key="appbar"):
        c1, c2 = st.columns([1.1, 4.4], vertical_alignment="center")
        with c1:
            html(f'<div class="brand">{BRAND_MARK}<b>FS Lab</b></div>')
        with c2:
            page = st.radio("Halaman", list(PAGES), horizontal=True, key="nav", label_visibility="collapsed")
    present = list(GROUPS["dataset"].unique())
    ds_opts = [d for d in DATASET_ORDER if d in present] + sorted(d for d in present if d not in DATASET_ORDER)
    with st.container(key="dsbar"):
        html('<div class="dsl">Dataset</div>')
        ds = st.radio("Dataset", ds_opts, horizontal=True, key="ds_global", label_visibility="collapsed")
    return page, ds


def render_hero():
    """Hero halaman Ringkasan: pernyataan utama, lalu 'gambar' subset fitur dari run yang dipilih (elemen khas dashboard)."""
    alg_c = ALG_COLOR.get(SEL["alg"], INK)
    n_runs, n_ds = len(SUMM), SUMM["dataset"].nunique()
    n_orig = int(META.get("n_features_original") or 0)
    on_idx = META.get("selected_feature_indices") or []
    if n_orig and META:
        ns = len(on_idx)
        meta = (f'<span class="fig-meta"><b>{ns}</b> dari <b>{n_orig:,}</b> fitur dipakai, '
                f'reduksi <b>{100 * (1 - ns / n_orig):.1f}%</b></span>')
        body = (gene_strip(n_orig, on_idx, color=alg_c, reveal=True, digits=n_orig <= 60) +
                f'<div class="gene-axis"><span><span class="lg" style="--c:{alg_c}"><i class="on"></i>dipilih</span>'
                f'<span class="lg"><i></i>tidak dipilih</span></span><span>Fitur 1 sampai {n_orig:,}</span></div>')
    else:
        meta = ""
        body = '<div class="gene-axis"><span>Metadata run tidak ditemukan di folder results.</span></div>'
    gr = GROUPS[(GROUPS.dataset == SEL["ds"]) & (GROUPS.scenario == SEL["scen"]) & (GROUPS.algorithm == SEL["alg"]) &
                (GROUPS.config_id == SEL["cfg"]) & (GROUPS.k == SEL["k"])]
    gm = gr.iloc[0] if not gr.empty else ROW
    n_sd = int(gm.get("n_seeds", 1)) if "n_seeds" in gm else 1
    stats = "".join(f'<div><div class="l">{l}</div><div class="v">{v}</div></div>' for l, v in [
        ("F1-Macro test", fmt(gm.get("f1_macro"), 3)), ("Akurasi test", fmt(gm.get("accuracy"), 3)),
        ("Fitness validasi", fmt(gm.get("fitness_validation"), 4)), ("Waktu run", f'{fmt(gm.get("runtime_seconds"), 1)} s')])
    stats_note = f'<div class="gene-axis" style="padding:.7rem 1.2rem .2rem"><span>Angka di atas adalah rata-rata {n_sd} seed. Barcode memperlihatkan solusi dari satu run (seed {SEL["seed"]}).</span></div>' 
    html('<section class="hero"><h1>Memilih fitur yang paling berguna, bukan yang paling banyak.</h1>'
         f'<p class="lead">Perbandingan Genetic Algorithm, Simulated Annealing, dan Hybrid GA–SA dalam memilih subset fitur '
         f'untuk klasifikasi KNN: {n_runs:,} run pada {n_ds} dataset, masing-masing diulang dengan beberapa seed.</p></section>')
    html(f'<div class="fig"><div class="fig-head"><div class="fig-title"><span class="swatch" style="--c:{alg_c}"></span>'
         f'{ALG_NAME.get(SEL["alg"], SEL["alg"])}<span class="sub">pada {SEL["ds"]}</span></div>{meta}</div>'
         f'<div class="fig-body">{body}</div><div class="stats">{stats}</div>{stats_note}{run_pills()}</div>')
    if n_orig > 60 and META:
        with st.expander("Lihat kromosom lengkap (angka 0 dan 1 tiap fitur)"):
            on_set = set(int(i) for i in on_idx)
            bit_rows([("Solusi terbaik", "".join("1" if i in on_set else "0" for i in range(n_orig)), [], "f")],
                     names=original_feature_names(SEL["ds"]) or None)


def render_runbar():
    """Ringkasan satu baris untuk halaman selain Ringkasan, supaya konteks run selalu terlihat."""
    alg_c = ALG_COLOR.get(SEL["alg"], INK)
    n_orig = int(META.get("n_features_original") or 0)
    on_idx = META.get("selected_feature_indices") or []
    if not (n_orig and META):
        st.caption("Metadata run tidak ditemukan — periksa folder results/<dataset>/<algoritma>/<experiment_id>/.")
        return
    ns = len(on_idx)
    html(f'<div class="runbar"><div class="run-title"><span class="swatch" style="--c:{alg_c}"></span>'
         f'{ALG_SHORT.get(SEL["alg"], SEL["alg"])}<span class="sub">{SEL["ds"]} · k = {SEL["k"]}</span></div>'
         f'{gene_strip(n_orig, on_idx, color=alg_c)}'
         f'<div class="rb-meta"><b>{ns}</b>/{n_orig:,} fitur · F1 <b>{fmt(ROW.get("f1_macro"), 3)}</b> · '
         f'fitness <b>{fmt(ROW.get("fitness_validation"), 4)}</b></div></div>')


def render_footer():
    n_sd = SUMM["seed"].nunique()
    html('<div class="foot"><span>Test set tidak dipakai saat tuning k maupun optimasi fitur; ia hanya mengevaluasi hasil akhir.</span>'
         f'<span>Hasil akhir = rata-rata {n_sd} seed. Proses langkah demi langkah berasal dari run seed {SEL["seed"]}.</span></div>')


# ═════════════════════════════════════════════════════════════════════════════
# 7. HALAMAN: RINGKASAN
# ═════════════════════════════════════════════════════════════════════════════
def tidy_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "Algoritma": df["algorithm"].map(ALG_SHORT), "Skenario": df["scenario"].map(lambda s: SCEN_NAME.get(s, s)),
        "Konfigurasi": df["config_id"], "k": df["k"], "Fitness val.": df["fitness_validation"].round(4),
        "Akurasi": df["accuracy"].round(4), "F1-Macro": df["f1_macro"].round(4),
        "± F1 (SD seed)": df["f1_std"].round(4), "Fitur": df["n_selected"].round(1),
        "Reduksi %": df["feature_reduction_pct"].round(1), "Waktu (s)": df["runtime_seconds"].round(1),
        "Seed": df["n_seeds"]})
    return out


def pareto_mask(n_feat: np.ndarray, f1: np.ndarray) -> np.ndarray:
    """Titik non-dominated: tidak ada titik lain yang fiturnya ≤ dan F1-nya ≥ (dengan salah satu lebih baik)."""
    n_feat, f1 = np.asarray(n_feat, float), np.asarray(f1, float)
    keep = np.ones(len(n_feat), dtype=bool)
    for i in range(len(n_feat)):
        dom = (n_feat <= n_feat[i]) & (f1 >= f1[i]) & ((n_feat < n_feat[i]) | (f1 > f1[i]))
        keep[i] = not dom.any()
    return keep


def algo_card(a, b, is_win, crit):
    c = ALG_COLOR[a]
    f1 = float(b["f1_macro"])
    return (f'<div class="algo{" win" if is_win else ""}" style="--c:{c}">'
            f'<div class="algo-head"><span class="swatch"></span>{ALG_NAME[a]}'
            f'{"<span class=badge>Terbaik</span>" if is_win else ""}</div>'
            f'<div class="algo-main"><span class="big">{fmt(f1, 3)}</span><span class="unit">F1-Macro test</span></div>'
            f'<div class="meter" role="img" aria-label="F1-Macro {f1:.3f} dari 1"><i style="width:{max(0, min(1, f1)) * 100:.1f}%"></i></div>'
            f'<dl><dt>Fitur terpilih</dt><dd>{fmt(b["n_selected"], 1)} ({fmt(b["feature_reduction_pct"], 1)}% lebih sedikit)</dd>'
            f'<dt>Fitness validasi</dt><dd>{fmt(b["fitness_validation"])}</dd>'
            f'<dt>Akurasi test</dt><dd>{fmt(b["accuracy"], 3)}</dd>'
            f'<dt>Konfigurasi</dt><dd>{b["config_id"]}</dd>'
            f'<dt>Skenario</dt><dd>{SCEN_NAME.get(b["scenario"])}</dd>'
            f'<dt>k</dt><dd>{int(b["k"])}</dd>'
            f'<dt>Jumlah seed</dt><dd>{int(b["n_seeds"])}</dd></dl></div>')


def render_overview():
    ds, crit, asc = SEL["ds"], SEL["crit"], SEL["asc"]
    Gd, Sd = GROUPS[GROUPS.dataset == ds], SUMM[SUMM.dataset == ds]
    info = DATASET_INFO.get(ds, {})
    render_hero()

    kpis([("Run pada dataset ini", f"{len(Sd):,}", f"{Sd['config_id'].nunique()} konfigurasi"),
          ("Algoritma", Sd["algorithm"].nunique(), ", ".join(ALG_SHORT.get(a, a) for a in ALG_KEYS if a in set(Sd["algorithm"]))),
          ("Skenario", Sd["scenario"].nunique(), " dan ".join(SCEN_NAME.get(s, s) for s in sorted(Sd["scenario"].unique()))),
          ("Nilai k", Sd["k"].nunique(), ", ".join(map(str, sorted(Sd["k"].unique())))),
          ("Seed", Sd["seed"].nunique(), ", ".join(map(str, sorted(Sd["seed"].unique()))))])

    # ── 1. siapa yang terbaik ───────────────────────────────────────────────
    best = best_row(Gd, crit, asc)
    section(f"Siapa yang terbaik pada {ds}?",
            f"{info.get('title', ds)}: {info.get('task', '')} Peringkat memakai kriteria “{SEL['crit_label']}”, "
            "dihitung dari rata-rata semua seed.")
    cards, per_alg = [], {}
    for a in ALG_KEYS:
        sub = Gd[Gd.algorithm == a]
        if not sub.empty:
            per_alg[a] = best_row(sub, crit, asc)
    win = best["algorithm"]
    for a, b in sorted(per_alg.items(), key=lambda kv: kv[0] != win):
        cards.append(algo_card(a, b, a == win, crit))
    html(f'<div class="algos">{"".join(cards)}</div>' if cards else "")
    if not cards:
        st.caption("Belum ada hasil untuk dataset ini.")

    # ── 2. papan peringkat ──────────────────────────────────────────────────
    section("Peringkat kombinasi parameter",
            "Setiap baris adalah satu kombinasi algoritma, konfigurasi, skenario, dan k. Klik judul kolom untuk mengurutkan ulang.")
    top_n = st.slider("Tampilkan N teratas", 5, 40, 12, key="ov_topn")
    lb = order_best(Gd, crit, asc).head(top_n).reset_index(drop=True)
    t = tidy_groups(lb)
    t.insert(0, "#", np.arange(1, len(t) + 1))
    table(t, column_config={
        "#": st.column_config.NumberColumn(width="small"),
        "F1-Macro": st.column_config.ProgressColumn("F1-Macro", min_value=0.0, max_value=1.0, format="%.3f"),
        "Akurasi": st.column_config.NumberColumn(format="%.3f"),
        "Reduksi %": st.column_config.ProgressColumn("Reduksi %", min_value=0.0, max_value=100.0, format="%.1f"),
        "Fitness val.": st.column_config.NumberColumn(format="%.4f"),
    })
    st.download_button("Unduh papan peringkat (CSV)", data=t.to_csv(index=False).encode("utf-8"),
                       file_name=f"peringkat_{ds}.csv", mime="text/csv", key="ov_dl")

    # ── 3. trade-off ────────────────────────────────────────────────────────
    section("Akurasi atau ringkas: di mana titik temunya?",
            "Titik di batas Pareto tidak bisa diperbaiki pada satu sisi tanpa mengorbankan sisi lain. "
            "Kombinasi terbaik biasanya ada di sana.")
    c1, c2 = st.columns([1.35, 1])
    with c1:
        G2 = Gd.assign(Algoritma=Gd.algorithm.map(ALG_SHORT), Skenario=Gd.scenario.map(lambda s: SCEN_NAME.get(s, s)))
        pm = pareto_mask(G2["n_selected"].to_numpy(), G2["f1_macro"].to_numpy())
        fig = px.scatter(G2, x="n_selected", y="f1_macro", color="Algoritma", symbol="Skenario",
                         color_discrete_map={ALG_SHORT[a]: ALG_COLOR[a] for a in ALG_KEYS},
                         hover_data={"config_id": True, "k": True, "fitness_validation": ":.4f",
                                     "n_selected": ":.1f", "f1_macro": ":.3f"}, opacity=.78)
        fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
        P = G2[pm].sort_values(["n_selected", "f1_macro"], ascending=[True, False])
        if len(P) > 1:
            fig.add_trace(go.Scatter(x=P["n_selected"], y=P["f1_macro"], mode="lines", name="Batas Pareto",
                                     line=dict(color=INK, width=1.5, dash="dot", shape="hv"), hoverinfo="skip"))
        fig.update_xaxes(title="Rata-rata jumlah fitur terpilih (lebih sedikit lebih baik)")
        fig.update_yaxes(title="F1-Macro test (lebih tinggi lebih baik)")
        style_fig(fig, 400, "Tiap titik adalah satu kombinasi parameter")
        plot(fig)
    with c2:
        piv = Gd.assign(alg=Gd.algorithm.map(ALG_SHORT)).groupby(["alg", "scenario"])[crit].agg("min" if asc else "max").unstack()
        z = piv.to_numpy()
        fig = go.Figure(go.Heatmap(z=z, x=[SCEN_NAME.get(s, s) for s in piv.columns], y=list(piv.index),
                                   text=np.round(z, 4), texttemplate="%{text}",
                                   hovertemplate="%{y} · %{x}: %{z:.4f}<extra></extra>",
                                   colorscale=[[0, "#DCE6F5"], [1, "#2A5CAA"]] if not asc else [[0, "#2A5CAA"], [1, "#DCE6F5"]],
                                   showscale=False, xgap=3, ygap=3))
        style_fig(fig, 400, f"Nilai terbaik {METRIC_LABEL.get(crit, crit)} per algoritma dan skenario", legend=False)
        plot(fig)

    # ── 4. lintas dataset ───────────────────────────────────────────────────
    allbest = pd.DataFrame([best_row(GROUPS[(GROUPS.dataset == d) & (GROUPS.algorithm == a)], crit, asc)
                            for d in GROUPS.dataset.unique() for a in ALG_KEYS
                            if not GROUPS[(GROUPS.dataset == d) & (GROUPS.algorithm == a)].empty])
    if not allbest.empty:
        section("Apakah hasilnya konsisten di semua dataset?",
                "Kombinasi terbaik tiap algoritma pada setiap dataset, dinilai dengan F1-Macro pada test set.")
        fig = px.bar(allbest.assign(Algoritma=allbest.algorithm.map(ALG_SHORT)), x="dataset", y="f1_macro",
                     color="Algoritma", barmode="group", text_auto=".3f",
                     color_discrete_map={ALG_SHORT[a]: ALG_COLOR[a] for a in ALG_KEYS})
        fig.update_traces(textfont=dict(size=11), cliponaxis=False)
        fig.update_yaxes(title="F1-Macro test", range=[0, 1.08])
        fig.update_xaxes(title=None)
        style_fig(fig, 340)
        plot(fig)

    section("Jelajahi bagian lain", "Ringkasan ini dibuka dari run terbaik. Halaman lain menjawab pertanyaan yang berbeda.")
    guide([("Data", "Distribusi kelas, kualitas data, dan fitur yang membedakan kelas."),
           ("Metode", "Konsep, rumus, dan parameter GA, SA, dan Hybrid."),
           ("Proses", "Setiap generasi atau iterasi dari run nyata, sampai ke bit yang berubah."),
           ("Bandingkan", "Adu algoritma, skenario, konfigurasi, dan k secara adil.")])
    with st.expander("Cara membaca dashboard ini"):
        st.markdown(
            "**Pilih dataset** di bagian atas halaman. Semua angka hasil adalah rata-rata dari seluruh seed, dan “terbaik” selalu "
            "berarti fitness validasi paling kecil.  \n"
            "**Pahami** masalah dan caranya di halaman *Data*, *Metode*, dan *KNN*.  \n"
            "**Ikuti prosesnya** di halaman *Proses*: pilih skenario, algoritma, dan parameter, lalu lihat kromosom, crossover, mutasi, "
            "atau tetangga SA pada run nyata.  \n"
            "**Bandingkan** algoritma, skenario, konfigurasi, dan k di halaman *Bandingkan*.")


# ═════════════════════════════════════════════════════════════════════════════
# 8. HALAMAN: EDA
# ═════════════════════════════════════════════════════════════════════════════
CLASS_COLORS = ["#1B8A7A", "#C8393F", "#B7791F", "#5B63C9", "#17808F"]


def find_file(name):
    for d in DATA_DIRS:
        if (d / name).exists():
            return d / name
    return None


def raw_files(ds):
    return {"WDBC": ["wdbc.data"], "SPECTF": ["SPECTF.train", "SPECTF.test"],
            "Leukemia": ["leukaemiamattest.csv"]}.get(ds, [])


def data_signature(ds):
    sig = []
    for n in raw_files(ds):
        p = find_file(n)
        sig.append((n, p.stat().st_mtime if p else None))
    for n in ["X_train.csv", "X_test.csv"]:
        p = prep_dir(ds) / n
        sig.append((n, p.stat().st_mtime if p.exists() else None))
    return tuple(sig)


@st.cache_data(show_spinner="Memuat dataset…")
def load_eda_data(ds, sig):
    """Data mentah dari folder datasets/ (sama dengan load_dataset di notebook); cadangan: hasil preprocessing."""
    names = raw_files(ds)
    paths = [find_file(n) for n in names]
    X = y_raw = None
    source, standardized = "", False
    if names and all(paths):
        if ds == "WDBC":
            fr = pd.read_csv(paths[0], header=None)
            feats = [f"feature_{i}" for i in range(1, 31)]
            fr.columns = ["id", "diagnosis"] + feats
            X, y_raw = fr[feats], fr["diagnosis"]
        elif ds == "SPECTF":
            fr = pd.concat([pd.read_csv(paths[0], header=None), pd.read_csv(paths[1], header=None)], ignore_index=True)
            fr.columns = ["target"] + [f"feature_{i}" for i in range(1, 45)]
            X, y_raw = fr.drop(columns=["target"]), fr["target"]
        elif ds == "Leukemia":
            fr = pd.read_csv(paths[0])
            if "class" in fr.columns:
                X, y_raw = fr.drop(columns=["class"]), fr["class"]
        if X is not None:
            source = "data mentah (folder datasets/)"
    if X is None:
        p = prep_dir(ds)
        xtr, xte = rd(p / "X_train.csv"), rd(p / "X_test.csv")
        ytr, yte = rd(p / "y_train.csv"), rd(p / "y_test.csv")
        if xtr.empty or xte.empty or ytr.empty or yte.empty:
            return None
        X = pd.concat([xtr, xte], ignore_index=True)
        y_raw = pd.concat([ytr.iloc[:, 0], yte.iloc[:, 0]], ignore_index=True)
        source, standardized = "hasil preprocessing (sudah distandardisasi)", True
    X = X.apply(pd.to_numeric, errors="coerce")
    y_str = y_raw.astype(str)
    labels = sorted(y_str.unique())
    mapping = DATASET_INFO.get(ds, {}).get("classes", {})
    names_c = [mapping.get(l, f"Kelas {l}") for l in labels]
    y = y_str.map({l: i for i, l in enumerate(labels)}).to_numpy()
    return dict(X=X.reset_index(drop=True), y=y, class_names=names_c, source=source, standardized=standardized)


@st.cache_data(show_spinner="Menghitung statistik EDA…")
def eda_compute(ds, sig):
    d = load_eda_data(ds, sig)
    if d is None:
        return None
    X, y = d["X"], d["y"]
    n, p = X.shape
    desc = X.describe().T
    desc["missing"] = X.isna().sum()
    desc["skew"] = X.skew()
    Xi = X.fillna(X.median())
    var = Xi.var()
    q1, q3 = Xi.quantile(.25), Xi.quantile(.75)
    iqr = q3 - q1
    outlier_pct = ((Xi.lt(q1 - 1.5 * iqr)) | (Xi.gt(q3 + 1.5 * iqr))).mean() * 100
    keep = var[var > 0].index
    Xz = Xi[keep]
    fvals, _ = f_classif(Xz, y)
    fscore = pd.Series(np.nan_to_num(fvals), index=keep).sort_values(ascending=False)
    Z = ((Xz - Xz.mean()) / Xz.std(ddof=0).replace(0, 1)).to_numpy()
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(Z)
    cols_c = list(var.sort_values(ascending=False).index[:1000]) if p > 1000 else list(keep)
    C = np.abs(np.nan_to_num(np.corrcoef(Xi[cols_c].to_numpy(), rowvar=False)))
    np.fill_diagonal(C, 0)
    high = np.triu(C, 1) > 0.9
    top = list(fscore.index[:30])
    return dict(desc=desc, outlier_pct=outlier_pct, fscore=fscore, coords=coords, evr=pca.explained_variance_ratio_,
                corr_top=Xi[top].corr(), n_high_pairs=int(high.sum()),
                n_redundant=int((high.any(axis=0) | high.any(axis=1)).sum()), n_corr_cols=len(cols_c),
                n_const=int((var <= 0).sum()), n_dup=int(X.duplicated().sum()),
                n_missing=int(X.isna().sum().sum()), n_skewed=int((desc["skew"].abs() > 1).sum()))


def render_eda():
    ds = SEL["ds"]
    info = DATASET_INFO.get(ds, {})
    sig = data_signature(ds)
    d, e = load_eda_data(ds, sig), eda_compute(ds, sig)
    pagehead(f"Mengenal data {ds}", "Karakter data sebelum pemodelan: kelas, kualitas data, fitur yang membedakan kelas, dan struktur korelasi.")
    if d is None or e is None:
        st.warning("Data mentah tidak ditemukan di folder `datasets/` dan file preprocessing "
                   "(`results/preprocessing/<dataset>/X_train.csv` dst.) juga tidak ada, sehingga EDA tidak bisa ditampilkan.")
        return
    X, y, cn = d["X"], d["y"], d["class_names"]
    n, p = X.shape
    counts = np.bincount(y, minlength=len(cn))
    imb = counts.max() / max(counts.min(), 1)

    html(f'<div class="card"><h4>{info.get("title", ds)}</h4>'
         f'<div style="font-size:.84rem;color:{MUTED};margin-bottom:.4rem">{info.get("domain", "")} · {info.get("task", "")}</div>'
         f'<div style="line-height:1.55">{info.get("desc", "Dataset tabular dengan fitur numerik dan label kelas.")}</div></div>')
    st.caption(f"Sumber data EDA: {d['source']}. EDA bersifat deskriptif pada seluruh data; pipeline pemodelan "
               "tetap memakai split stratified 80:20 dan scaler yang di-fit hanya pada data latih.")
    kpis([("Sampel", f"{n:,}", None), ("Fitur", f"{p:,}", "numerik"), ("Kelas", len(cn), " / ".join(cn)),
          ("Rasio fitur : sampel", f"{p / n:.2f}", "p / n"), ("Rasio imbalance", f"{imb:.2f} : 1", "kelas mayoritas : minoritas"),
          ("Missing value", f"{e['n_missing']:,}", f"{100 * e['n_missing'] / (n * p):.2f}% sel")])
    if p > n:
        note(f"Jumlah fitur ({p:,}) lebih besar daripada jumlah sampel ({n:,}). KNN pada ruang berdimensi sangat tinggi "
             "mudah terkecoh fitur tak relevan karena jarak antar titik menjadi tidak informatif (curse of dimensionality). "
             "Inilah situasi di mana seleksi fitur memberi dampak terbesar.", "#C8393F", "p > n")
    elif p / n > 0.1:
        note("Fitur cukup banyak relatif terhadap sampel; fitur yang redundan atau tidak relevan dapat menurunkan "
             "akurasi KNN dan menambah beban komputasi.", "#B7791F", "Dimensi moderat")
    else:
        note("Sampel jauh lebih banyak daripada fitur. Seleksi fitur di sini lebih bertujuan menyederhanakan model, "
             "menghapus redundansi, dan menjaga akurasi dengan fitur lebih sedikit.", "#1B8A7A", "p ≪ n")

    # ── kelas & split ───────────────────────────────────────────────────────
    st.markdown("#### Distribusi kelas dan pembagian data")
    c1, c2 = st.columns([1, 1.25])
    with c1:
        fig = go.Figure(go.Bar(x=cn, y=counts, marker_color=CLASS_COLORS[:len(cn)],
                               text=[f"{c} ({100 * c / n:.1f}%)" for c in counts], textposition="outside"))
        fig.update_yaxes(title="Jumlah sampel", range=[0, counts.max() * 1.18])
        style_fig(fig, 310, "Keseimbangan kelas", legend=False)
        plot(fig)
    with c2:
        n_test = math.ceil(0.20 * n)
        n_tr = n - n_test
        n_val = math.ceil(0.25 * n_tr)
        parts = [("Inner-train (optimasi: fit KNN)", n_tr - n_val, "#5C6B80"), ("Validation (hitung fitness)", n_val, "#B7791F"),
                 ("Test (evaluasi akhir saja)", n_test, "#C8393F")]
        fig = go.Figure([go.Bar(y=[""], x=[v], orientation="h", name=f"{lab} · {v}", marker_color=c,
                                text=[str(v)], textposition="inside") for lab, v, c in parts])
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title="Jumlah sampel")
        style_fig(fig, 310, "Pembagian data (stratified, seed 42)")
        plot(fig)
    st.caption("Test set tidak pernah dipakai saat tuning k maupun optimasi fitur — hanya untuk evaluasi akhir.")

    # ── kualitas data ───────────────────────────────────────────────────────
    st.markdown("#### Kualitas data")
    kpis([("Baris duplikat", e["n_dup"], None), ("Fitur konstan", e["n_const"], "variansi = 0"),
          ("Fitur miring (|skew| > 1)", e["n_skewed"], f"{100 * e['n_skewed'] / p:.0f}% fitur"),
          ("Pasangan fitur |r| > 0,9", f"{e['n_high_pairs']:,}",
           f"{e['n_redundant']} fitur redundan" + ("" if e["n_corr_cols"] == p else f" (dari {e['n_corr_cols']} fitur ber-variansi tertinggi)"))])
    c1, c2 = st.columns(2)
    with c1:
        top_out = e["outlier_pct"].sort_values(ascending=False).head(15)
        fig = go.Figure(go.Bar(x=top_out.values, y=[str(i) for i in top_out.index], orientation="h", marker_color="#677282"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="% sampel di luar 1,5×IQR")
        style_fig(fig, 340, "Fitur dengan outlier terbanyak", legend=False)
        plot(fig)
    with c2:
        fig = px.histogram(e["desc"], x="skew", nbins=30, color_discrete_sequence=["#677282"])
        fig.update_xaxes(title="Skewness fitur")
        fig.update_yaxes(title="Jumlah fitur")
        style_fig(fig, 340, "Sebaran skewness semua fitur", legend=False)
        plot(fig)

    with st.expander("Statistik deskriptif seluruh fitur", expanded=False):
        t = e["desc"][["mean", "std", "min", "25%", "50%", "75%", "max", "skew", "missing"]].round(3).reset_index()
        t = t.rename(columns={"index": "fitur"})
        t["fitur"] = t["fitur"].map(lambda f: fdisp(ds, f))
        table(t, height=380)

    # ── fitur diskriminatif & penjelajah ────────────────────────────────────
    st.markdown("#### Fitur mana yang membedakan kelas?")
    selected = set(map(str, META.get("selected_feature_names", [])))
    fs = e["fscore"]
    top = fs.head(20)
    cmap = {True: INK, False: "#C8CDD5"}
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = go.Figure(go.Bar(x=top.values, y=[fdisp(ds, i) for i in top.index], orientation="h",
                               marker_color=[cmap[str(i) in selected] for i in top.index]))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="F-score ANOVA (makin besar makin diskriminatif)")
        style_fig(fig, 480, "20 fitur paling diskriminatif", legend=False)
        plot(fig)
        st.caption("Batang gelap = fitur yang dipilih oleh run di halaman Proses. Algoritma seleksi tidak selalu memilih "
                   "fitur dengan F-score tertinggi karena ia menilai kombinasi fitur, bukan satu per satu.")
    with c2:
        opts = list(fs.index)
        feat = st.selectbox("Telusuri satu fitur", opts, format_func=lambda f: fdisp(ds, f), key="eda_feat")
        dfp = pd.DataFrame({"nilai": X[feat], "kelas": [cn[i] for i in y]})
        fig = px.histogram(dfp, x="nilai", color="kelas", barmode="overlay", opacity=.65, nbins=30, marginal="box",
                           color_discrete_sequence=CLASS_COLORS)
        style_fig(fig, 380, f"Sebaran {feat} per kelas")
        plot(fig)
        stat = dfp.groupby("kelas")["nilai"].agg(["count", "mean", "std", "median"]).round(3).reset_index()
        table(stat.rename(columns={"count": "n", "mean": "rata-rata", "std": "SD", "median": "median"}))

    # ── korelasi & PCA ──────────────────────────────────────────────────────
    st.markdown("#### Korelasi dan struktur data")
    c1, c2 = st.columns(2)
    with c1:
        C = e["corr_top"]
        lab = [str(c) for c in C.columns]
        fig = go.Figure(go.Heatmap(z=C.to_numpy(), x=lab, y=lab, zmin=-1, zmax=1, colorscale="RdBu_r",
                                   hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        style_fig(fig, 460, f"Korelasi {len(lab)} fitur paling diskriminatif", legend=False)
        plot(fig)
        st.caption("Blok merah pekat = fitur yang saling redundan. MICC menghukum redundansi seperti ini lewat suku PCC.")
    with c2:
        co = e["coords"]
        fig = go.Figure()
        for i, name in enumerate(cn):
            m = y == i
            fig.add_trace(go.Scatter(x=co[m, 0], y=co[m, 1], mode="markers", name=name,
                                     marker=dict(size=7, opacity=.75, color=CLASS_COLORS[i % len(CLASS_COLORS)])))
        fig.update_xaxes(title=f"PC1 ({100 * e['evr'][0]:.1f}%)")
        fig.update_yaxes(title=f"PC2 ({100 * e['evr'][1]:.1f}%)")
        style_fig(fig, 460, f"Proyeksi PCA 2D · total {100 * e['evr'].sum():.1f}% variansi")
        plot(fig)
        st.caption("Kelas yang terpisah rapi di sini cenderung mudah bagi KNN; tumpang-tindih menandakan kelas sulit dipisahkan.")

# ═════════════════════════════════════════════════════════════════════════════
# 9. HALAMAN: METODE SELEKSI FITUR
# ═════════════════════════════════════════════════════════════════════════════
def param_table(alg):
    """Tabel grid parameter satu algoritma, menandai konfigurasi terpilih (▶), terbaik (★), dan yang sudah dijalankan."""
    P = PARAMS[PARAMS.algorithm == alg].copy()
    Gd = GROUPS[(GROUPS.dataset == SEL["ds"]) & (GROUPS.algorithm == alg)]
    best = best_row(Gd, SEL["crit"], SEL["asc"])["config_id"] if not Gd.empty else None
    done = set(Gd["config_id"])

    def status(c):
        s = ("▶ dipilih " if (alg == SEL["alg"] and c == SEL["cfg"]) else "") + ("★ terbaik" if c == best else "")
        return s.strip()

    P["Status"] = P["config_id"].map(status)
    P["Hasil"] = P["config_id"].map(lambda c: "ada" if c in done else "—")
    cols = {"config_id": "Konfigurasi"}
    if alg in ("GA", "Hybrid_GA_SA"):
        cols.update(p_pop="Populasi", p_gens="Generasi", p_pc="pc", p_pm="pm", p_mode="Mode")
    if alg in ("SA", "Hybrid_GA_SA"):
        cols.update(p_T0="T₀", p_cooling="α", p_iters="Iterasi SA" if alg == "Hybrid_GA_SA" else "Iterasi")
    out = P[list(cols)].rename(columns=cols)
    out["Status"], out["Hasil"] = P["Status"], P["Hasil"]
    return out


def pros_cons(pros, cons):
    li = lambda xs: "".join(f"<li>{x}</li>" for x in xs)
    html(f'<div class="pros"><div class="card"><h4>Kelebihan</h4><ul style="margin:0;padding-left:1.1rem">{li(pros)}</ul></div>'
         f'<div class="card"><h4>Keterbatasan</h4><ul style="margin:0;padding-left:1.1rem">{li(cons)}</ul></div></div>')


# ── Komponen penjelasan bertahap ─────────────────────────────────────────────
def dot(x):
    """Samakan pemisah desimal dengan angka lain di dashboard (titik)."""
    return re.sub(r"(?<=\d),(?=\d)", ".", x)


def chrom(bits, hl=(), label=None, note_=None):
    """Kromosom mini. hl memakai nomor fitur mulai dari 1."""
    cells = "".join(f'<i class="{"on" if ch == "1" else "off"}{" hl" if i in hl else ""}">{ch}</i>'
                    for i, ch in enumerate(bits, 1))
    return ('<div class="chr">' + (f'<span class="chr-l">{label}</span>' if label else "")
            + f'<span class="chr-b">{cells}</span>'
            + (f'<span class="chr-n">{dot(note_)}</span>' if note_ else "") + "</div>")


def ex_fit(bits, err):
    return ALPHA * err + BETA * bits.count("1") / len(bits)


def calc(*lines):
    return "".join(f'<div class="calc">{dot(x)}</div>' for x in lines)


def timeline(steps, color):
    """steps: dict(t=judul, d=apa yang dilakukan, ex=contoh HTML, why=alasan, tag=parameter, loop=bool)."""
    out = []
    for i, s in enumerate(steps, 1):
        tag = f'<span class="tl-tag">{s["tag"]}</span>' if s.get("tag") else ""
        loop = '<span class="tl-tag loop">↻ diulang</span>' if s.get("loop") else ""
        why = f'<div class="tl-why"><b>Kenapa perlu?</b> {s["why"]}</div>' if s.get("why") else ""
        ex = ""   # tanpa contoh mainan: proses nyata ada di halaman Proses
        out.append(f'<div class="tl-item"><div class="tl-num">{i}</div><div class="tl-card{"" if ex else " solo"}">'
                   f'<div class="tl-main"><div class="tl-tags">{tag}{loop}</div><h4>{s["t"]}</h4>'
                   f'<div class="tl-d">{s["d"]}</div>{why}</div>{ex}</div></div>')
    html(f'<div class="tl" style="--c:{color}">{"".join(out)}</div>')


def intro(kicker, title, text, analogy, color, facts):
    f = "".join(f"<div><span>{a}</span><b>{b}</b></div>" for a, b in facts)
    html(f'<div class="intro" style="--c:{color}"><div><div class="kick"><span class="swatch" style="--c:{color}"></span>{kicker}</div>'
         f'<h2>{title}</h2><p>{text}</p>'
         f'<div class="analogy"><b>Analogi sederhana.</b> {analogy}</div></div><div class="facts">{f}</div></div>')


def tiles(items, cls=""):
    """items: [(judul, isi, warna)]"""
    cells = "".join(f'<div class="tile" style="--c:{c}"><h4>{t}</h4><div>{d}</div></div>' for t, d, c in items)
    html(f'<div class="tiles {cls}">{cells}</div>')


def pseudo(code):
    with st.expander("Lihat pseudocode (ringkasan kode di notebook)"):
        st.code(code, language="text")


EX_NOTE = ("Penjelasan konsep dan aturan, sama dengan kode notebook. Proses nyata dengan data hasil run ada di halaman Proses.")


# ── 1. Gambaran besar ────────────────────────────────────────────────────────
def real_run(algs):
    """Run nyata terbaik (fitness validasi) dari salah satu algoritma pada dataset terpilih, memakai seed berlog lengkap."""
    Gd = GROUPS[(GROUPS.dataset == SEL["ds"]) & (GROUPS.algorithm.isin(algs))]
    if Gd.empty:
        return None
    b = best_row(Gd, CRIT, ASC)
    R = SUMM[(SUMM.dataset == SEL["ds"]) & (SUMM.scenario == b["scenario"]) & (SUMM.algorithm == b["algorithm"]) &
             (SUMM.config_id == b["config_id"]) & (SUMM.k == b["k"])]
    sd = [x for x in FULL_SEEDS if x in set(R.seed)] or ([42] if 42 in set(R.seed) else [])
    return R[R.seed == sd[0]].iloc[0] if sd else best_row(R, CRIT, ASC)


def method_overview():
    n = int(META.get("n_features_original") or 30)
    combos = f"{2 ** n - 1:,}".replace(",", ".") if n <= 40 else f"sekitar 10^{int(n * math.log10(2))}"
    intro("Mulai dari sini", "Apa itu metaheuristic feature selection?",
          "<em>Feature selection</em> berarti memilih sebagian kolom data yang paling berguna untuk model. "
          "<em>Metaheuristik</em> adalah strategi pencarian pintar: ia tidak mencoba semua kemungkinan, melainkan "
          "menebak, menilai, lalu memperbaiki tebakan berulang kali sampai menemukan solusi yang sangat baik.",
          "Seperti meracik resep dari banyak bahan. Kamu tidak mungkin mencicipi semua kombinasi, jadi kamu mencoba "
          "beberapa racikan, menyimpan yang enak, lalu memodifikasinya sedikit demi sedikit.", GA_C,
          [("Fitur pada dataset ini", f"{n:,}".replace(",", ".")), ("Kemungkinan subset", combos),
           ("Yang dicari", "error kecil, fitur sedikit")])
    section("Tiga cara memilih fitur", "Penelitian ini memakai wrapper yang digerakkan metaheuristik, dengan filter MICC sebagai skenario tambahan.")
    tiles([("Filter", "Memberi skor tiap fitur dengan statistik, tanpa melatih classifier berulang kali. <b>Cepat</b>, "
            "tetapi kurang memperhatikan kerja sama antar fitur. Contoh di sini: MICC.", "#1B8A7A"),
           ("Wrapper", "Menilai satu <em>kelompok</em> fitur dengan benar-benar menjalankan classifier (di sini KNN). "
            "<b>Lebih akurat</b>, tetapi mahal.", "#B7791F"),
           ("Metaheuristik", "Pengatur strategi: menentukan kelompok fitur mana yang dicoba berikutnya. "
            "Di sini: <b>GA</b>, <b>SA</b>, dan <b>Hybrid GA–SA</b>.", HY_C)])
    section("Bagaimana satu solusi ditulis?", "Setiap fitur diberi satu bit: 1 artinya dipakai, 0 artinya dibuang. Di bawah ini solusi terbaik dari run nyata pada dataset ini.")
    n_orig_m = int(META.get("n_features_original") or 0)
    if n_orig_m and META:
        html('<div class="panel">' + gene_strip(n_orig_m, META.get("selected_feature_indices") or [], color=ALG_COLOR.get(SEL["alg"], INK), digits=n_orig_m <= 60)
             + f'<p><b>{len(META.get("selected_feature_indices") or [])}</b> dari <b>{n_orig_m:,}</b> bit bernilai 1. Deretan bit ini disebut <b>kromosom</b> pada GA '
               'dan <b>solusi</b> atau <b>state</b> pada SA. Mencari fitur terbaik sama dengan mencari deretan bit terbaik.</p></div>')
    section("Alur penelitian dari data sampai hasil", "Enam langkah ini sama untuk GA, SA, dan Hybrid. Yang berbeda hanya langkah ke-4.")
    timeline([
        dict(t="Bagi data", tag="seed 42", d="80% menjadi <b>train</b> dan 20% menjadi <b>test</b>. Train dipecah lagi menjadi "
             "<b>inner-train</b> (75%) dan <b>validation</b> (25%). Semua pembagian stratified.",
             why="Test disimpan untuk ujian akhir sehingga hasilnya jujur."),
        dict(t="Siapkan data", tag="imputer median + standardisasi",
             d="Nilai kosong diisi median, lalu fitur disamakan skalanya. Parameter dipelajari dari inner-train saja.",
             why="KNN menghitung jarak, jadi fitur berskala besar akan mendominasi bila tidak disamakan."),
        dict(t="Tentukan skenario dan k", tag="Direct atau MICC + Clustering",
             d="<b>Direct</b> mencari di semua fitur mulai dari tebakan acak. <b>MICC + Clustering</b> menyaring fitur dulu "
               "dan memilih titik awal yang lebih baik. Nilai k KNN ikut ditetapkan."),
        dict(t="Optimasi dengan metaheuristik", tag="GA · SA · Hybrid", loop=True,
             d="Buat solusi, nilai dengan fitness, perbaiki, ulangi sampai kriteria berhenti terpenuhi."),
        dict(t="Ambil subset terbaik", d="Solusi dengan <b>fitness validasi paling kecil</b> selama pencarian dipilih."),
        dict(t="Uji sekali di test", tag="akurasi · presisi · recall · F1",
             d="KNN dilatih ulang pada seluruh train memakai fitur terpilih, lalu dinilai pada test."),
    ], GA_C)


# ── 2. Fitness ───────────────────────────────────────────────────────────────
def method_fitness():
    scen_d = MICC_KEEP.get(SEL["ds"]) if SEL["scen"] == "MICC_CLUSTER" else None
    n_feat = int(scen_d or META.get("n_features_original") or 30)
    intro("Rapor setiap solusi", "Fungsi fitness: makin kecil makin baik",
          "GA, SA, dan Hybrid memakai fungsi yang sama. Satu angka ini menggabungkan dua keinginan: "
          "prediksi yang jarang salah dan fitur yang sedikit.",
          "Nilai golf: skor rendah yang menang. Salah prediksi memberi poin besar, membawa banyak fitur memberi poin kecil.",
          GA_C, [("Bobot error", "0,8"), ("Bobot ukuran subset", "0,2"), ("Penilai", "KNN pada validation")])
    st.latex(r"\min\ Fitness(S)=0.8\,\gamma_S(D)+0.2\,\frac{|S|}{|F|}")
    timeline([
        dict(t="Ambil fitur yang bit-nya 1", d="Bila semua bit 0, satu fitur acak dinyalakan agar KNN tetap bisa berjalan.",
             ex=chrom("10110010") + calc("|S| = 4, |F| = 8")),
        dict(t="Latih KNN, prediksi validation", d="KNN dilatih pada inner-train dan hanya melihat fitur terpilih.",
             ex=calc("18 benar dari 20 sampel", "γ = 1 − 18/20 = <b>0,10</b>")),
        dict(t="Gabungkan menjadi fitness", d="γ adalah error. |S|/|F| adalah proporsi fitur yang dipakai di ruang pencarian.",
             ex=calc("0,8 × 0,10 + 0,2 × 4/8", f"= <b>{ex_fit('10110010', .10):.3f}</b>")),
    ], GA_C)
    note("|F| adalah jumlah fitur di <b>ruang pencarian</b>: seluruh fitur pada Direct, tetapi hanya <i>d</i> fitur hasil "
         "MICC pada MICC + Clustering. Karena penyebutnya berbeda, nilai fitness kedua skenario tidak setara untuk "
         "dibandingkan langsung. Gunakan F1-Macro atau akurasi test untuk membandingkan antar skenario.",
         "#B7791F", "Hati-hati membandingkan antar skenario")
    section("Fitness pada run nyata", "Angka di bawah dibaca dari hasil run terbaik pada dataset ini, lalu dihitung ulang dengan rumus di atas.")
    frow = real_run(["GA", "SA", "Hybrid_GA_SA"])
    if frow is None:
        st.info("Belum ada hasil run untuk dataset ini.")
    else:
        fm = rj(run_dir(frow) / "metadata.json")
        micc = fm.get("micc_selected_indices") or []
        F = len(micc) if (frow["scenario"] != "direct" and micc) else (MICC_KEEP.get(SEL["ds"]) if frow["scenario"] != "direct" else int(fm.get("n_features_original") or 0))
        S_n, err = int(fm.get("n_selected") or 0), float(fm.get("best_error") or 0)
        if F and S_n:
            fit = ALPHA * err + BETA * S_n / F
            html('<div class="panel">' + calc(f"Run: {frow['experiment_id']}", f"|S| = {S_n} fitur terpilih, |F| = {F} fitur di ruang pencarian",
                                              f"γ (error validasi) = {err:.5f}",
                                              f"0,8 × {err:.5f} + 0,2 × {S_n}/{F} = <b>{fit:.5f}</b>",
                                              f"Fitness yang tercatat di log: <b>{float(fm.get('best_fitness') or 0):.5f}</b>") + "</div>")
        else:
            st.info("Metadata run tidak lengkap untuk menghitung ulang fitness.")


# ── 3. MICC + clustering ─────────────────────────────────────────────────────
def method_micc():
    ds = SEL["ds"]
    d_keep = MICC_KEEP.get(ds)
    intro("Persiapan sebelum optimasi", "MICC + Clustering: persempit, lalu mulai dari posisi bagus",
          "Skenario kedua membantu metaheuristik dengan dua hal: membuang fitur yang kurang menjanjikan dan "
          "menyusun solusi awal yang beragam serta cukup baik.",
          "Sebelum mencari harta karun, kamu mencoret wilayah yang tidak menjanjikan, lalu menempatkan tim di beberapa "
          "titik berbeda yang paling potensial.", "#1B8A7A",
          [("Fitur dipertahankan (d)", d_keep or "top 20%"), ("Bobot MI / PCC", "0,9 / 0,1"), ("Kandidat awal", "4 × N")])
    sim = ETA1 / (2 + EPS) + ETA2 / (0.05 + EPS)
    timeline([
        dict(t="Hitung relevansi (MI)", d="Mutual Information mengukur seberapa banyak satu fitur memberi tahu tentang kelas. Makin besar makin berguna.",
             ex=calc("f_a: MI = 0,60", "f_b: MI = 0,55", "f_c: MI = 0,05")),
        dict(t="Hitung redundansi (PCC)", d="Rata-rata nilai mutlak korelasi sebuah fitur dengan semua fitur lain. Makin besar makin mirip isinya dengan fitur lain.",
             ex=calc("f_a: |PCC| = 0,80", "f_b: |PCC| = 0,20", "f_c: |PCC| = 0,10")),
        dict(t="Beri skor MICC dan ranking", tag="0,9 × MI − 0,1 × |PCC|",
             d="Hanya <i>d</i> fitur berskor tertinggi yang diteruskan.",
             ex=calc("f_b: 0,495 − 0,02 = <b>0,475</b> (peringkat 1)", "f_a: 0,540 − 0,08 = <b>0,460</b>",
                     "f_c: 0,045 − 0,01 = <b>0,035</b>"),
             why="f_a paling relevan, tetapi kalah dari f_b karena isinya banyak tumpang tindih."),
        dict(t="Bangkitkan kandidat dan pusat cluster", tag="N = ukuran populasi",
             d="Buat 4×N solusi acak sebagai kandidat dan N solusi acak sebagai pusat cluster. Semuanya dinilai dengan KNN.",
             ex=calc("N = 20 → 80 kandidat + 20 pusat", "= <b>100 evaluasi</b> awal")),
        dict(t="Kelompokkan berdasarkan kemiripan", tag="η₁ = 0,7 · η₂ = 0,3 · ε = 0,001",
             d="Kemiripan = η₁/(Hamming + ε) + η₂/(|selisih akurasi| + ε). Hamming adalah jumlah bit yang berbeda. "
               "Tiap kandidat masuk ke pusat yang paling mirip.",
             ex=calc("Hamming 2, selisih akurasi 0,05", f"0,7/2,001 + 0,3/0,051 = <b>{sim:.2f}</b>")),
        dict(t="Pilih satu wakil per cluster", d="Wakilnya adalah anggota dengan fitness terkecil. Cluster kosong diwakili pusatnya. "
             "N wakil menjadi populasi awal GA dan Hybrid; SA memakai N = 1.",
             why="Populasi awal tersebar di berbagai area, tidak menumpuk di satu tempat."),
    ], "#1B8A7A")
    ranking = rd(prep_dir(ds) / "MICC_CLUSTER" / "micc_ranking_seed42.csv")
    section(f"Hasil ranking MICC pada {ds}")
    if ranking.empty:
        st.info("Ranking MICC belum tersedia (butuh results/preprocessing/<dataset>/MICC_CLUSTER/micc_ranking_seed42.csv).")
    else:
        d = int(d_keep or max(1, math.ceil(0.2 * len(ranking))))
        ranking = ranking.reset_index(drop=True)
        ranking["kept"] = np.arange(len(ranking)) < d
        c1, c2 = st.columns(2)
        with c1:
            top = ranking.head(min(20, len(ranking)))
            fig = go.Figure()
            fig.add_trace(go.Bar(y=[fdisp(ds, f) for f in top.feature_name], x=MICC_W1 * top.mi_score, orientation="h",
                                 name="relevansi (w₁·MI)", marker_color="#44546A"))
            fig.add_trace(go.Bar(y=[fdisp(ds, f) for f in top.feature_name], x=-MICC_W2 * top.mean_abs_pcc, orientation="h",
                                 name="penalti redundansi", marker_color="#C8393F"))
            fig.update_layout(barmode="relative")
            fig.update_yaxes(autorange="reversed")
            style_fig(fig, 460, "Penyusun skor · 20 fitur teratas")
            plot(fig)
        with c2:
            fig = px.scatter(ranking.assign(Status=np.where(ranking.kept, f"Dipertahankan (top {d})", "Dibuang")),
                             x="mi_score", y="mean_abs_pcc", color="Status", hover_name="feature_name",
                             color_discrete_map={f"Dipertahankan (top {d})": INK, "Dibuang": "#C8CDD5"}, opacity=.85)
            fig.update_xaxes(title="Mutual information dengan kelas")
            fig.update_yaxes(title="Rata-rata |PCC|")
            style_fig(fig, 460, f"{len(ranking)} fitur → {d} lolos filter")
            plot(fig)
    note("MICC dihitung hanya dari inner-train, sehingga validation dan test tidak ikut menentukan fitur yang lolos. "
         "Nilai <i>d</i> adalah pilihan protokol eksperimen, bukan nilai baku dari paper.", "#1B8A7A", "Tanpa kebocoran data")


# ── 4. Genetic Algorithm ─────────────────────────────────────────────────────
def method_ga():
    c = ALG_COLOR["GA"]
    intro("Metaheuristik berbasis populasi", "Genetic Algorithm: banyak solusi yang berevolusi",
          "GA memelihara sekumpulan solusi sekaligus. Solusi yang bagus lebih berpeluang menjadi induk, lalu anaknya "
          "mewarisi gabungan fitur dari kedua induk dengan sedikit perubahan acak.",
          "Seperti memuliakan tanaman: pilih bibit unggul, silangkan, biarkan ada variasi kecil, ulangi tiap musim.",
          c, [("Populasi", "20 atau 30"), ("Generasi maks.", "30 atau 50"), ("Elitisme", "2 individu")])
    html('<div class="gloss"><span><b>Gen</b> satu bit atau satu fitur</span><span><b>Kromosom</b> satu solusi</span>'
         '<span><b>Populasi</b> kumpulan solusi</span><span><b>Generasi</b> satu putaran evolusi</span></div>')
    pop = [("A", "10110010", .10), ("B", "01101100", .20), ("C", "11111011", .10), ("D", "00010110", .15)]
    pop_html = "".join(chrom(b, label=n, note_=f"γ {e:.2f}") for n, b, e in pop)
    fit_html = calc(*[f"{n}: 0,8×{e:.2f} + 0,2×{b.count('1')}/8 = <b>{ex_fit(b, e):.3f}</b>" for n, b, e in pop])
    section("Langkah demi langkah", EX_NOTE)
    timeline([
        dict(t="Buat populasi awal", tag="pop",
             d="Setiap bit diisi 0 atau 1 secara acak (Direct), atau diambil dari wakil cluster (MICC + Clustering).",
             ex=pop_html, why="Banyak titik awal berarti banyak area ruang pencarian yang dijelajahi."),
        dict(t="Nilai semua individu", loop=True, d="Setiap kromosom dihitung fitness-nya dengan KNN. Yang terkecil dicatat sebagai terbaik sejauh ini.",
             ex=fit_html + calc("Terbaik: <b>A</b>")),
        dict(t="Cek kriteria berhenti", loop=True, tag="3 kondisi",
             d="Berhenti bila salah satu terjadi: <b>generasi maksimum</b> tercapai, <b>10 generasi berturut-turut</b> tanpa "
               "perbaikan, atau <b>fitness = 0</b>. Bila belum, lanjut ke langkah 4.",
             why="Menghindari komputasi yang tidak lagi memberi kemajuan."),
        dict(t="Elitisme", loop=True, d="Dua individu terbaik disalin utuh ke generasi berikutnya.",
             ex=chrom("10110010", label="A", note_="0,180") + chrom("00010110", label="D", note_="0,195"),
             why="Solusi terbaik tidak boleh hilang akibat crossover atau mutasi."),
        dict(t="Seleksi turnamen", loop=True, tag="ukuran 3",
             d="Ambil 3 individu acak; yang fitness-nya terkecil menjadi induk. Lakukan dua kali untuk mendapat dua induk.",
             ex=calc("Turnamen 1: B, C, D → <b>D</b> menang", "Turnamen 2: A, B, C → <b>A</b> menang"),
             why="Yang bagus lebih sering terpilih, tetapi yang biasa saja masih punya kesempatan."),
        dict(t="Uniform crossover", loop=True, tag="pc",
             d="Dengan peluang <b>pc</b>, tiap posisi gen ditukar antar induk dengan peluang 0,5. Bila tidak terjadi, anak sama dengan induk.",
             ex=chrom("00010110", (2, 3, 6), "Induk D") + chrom("10110010", (2, 3, 6), "Induk A")
                + chrom("00110010", (2, 3, 6), "Anak 1") + chrom("10010110", (2, 3, 6), "Anak 2")
                + calc("Posisi 2, 3, 6 ditukar"),
             why="Menggabungkan pilihan fitur yang bagus dari dua solusi."),
        dict(t="Mutasi bit-flip", loop=True, tag="pm",
             d="Tiap gen anak dibalik (0↔1) dengan peluang kecil <b>pm</b>. Anak tanpa fitur diperbaiki.",
             ex=chrom("00111010", (5,), "Anak 1", "f5 menyala") + chrom("10010100", (7,), "Anak 2", "f7 mati"),
             why="Memunculkan kemungkinan baru yang tidak ada pada induk."),
        dict(t="Bentuk generasi baru", loop=True,
             d="Ulangi langkah 5 sampai 7 hingga populasi penuh, gantikan populasi lama, lalu <b>kembali ke langkah 2</b>.",
             ex=calc("2 elit + 2 anak = populasi baru berisi 4")),
    ], c)
    pseudo("""populasi <- inisialisasi (acak atau clustering)
untuk gen = 0 .. gens:
    fitness <- evaluasi semua individu dengan KNN
    perbarui best dan hitungan stagnasi
    jika gen = gens, stagnasi >= 10, atau best = 0: berhenti
    baru <- 2 individu terbaik            # elitisme
    selama ukuran(baru) < pop:
        p1, p2 <- dua turnamen berukuran 3
        dengan peluang pc: a1, a2 <- uniform_crossover(p1, p2)
        selain itu:        a1, a2 <- salinan p1, p2
        mutasi tiap gen a1, a2 dengan peluang pm
        masukkan a1, a2 ke baru
    populasi <- baru
kembalikan best""")

    section("Peluang crossover dan mutasi pada run nyata", "Dibaca dari log crossover run GA terbaik pada dataset ini. Mode fixed memberi garis datar; adaptive menggeser pc menuju 0,60 dan pm menuju 0,10.")
    grow = real_run(["GA"])
    cr_log = rd(run_dir(grow) / "crossover.csv", cols=["generation", "pc_used", "pm_used"]) if grow is not None else pd.DataFrame()
    if cr_log.empty:
        st.info("Log crossover untuk run GA pada dataset ini tidak ditemukan.")
    else:
        gg = cr_log.groupby("generation", as_index=False).agg(pc=("pc_used", "mean"), pm=("pm_used", "mean"))
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Peluang crossover (pc)", "Peluang mutasi (pm)"))
        fig.add_trace(go.Scatter(x=gg["generation"], y=gg["pc"], line=dict(color=c, width=3), showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=gg["generation"], y=gg["pm"], line=dict(color=c, width=3), showlegend=False), row=1, col=2)
        fig.update_xaxes(title="Generasi")
        style_fig(fig, 300, legend=False)
        plot(fig)
        st.caption(f"Run {grow['experiment_id']} ({grow['config_id']}).")
    with st.expander("Grid parameter GA (8 konfigurasi dasar × fixed/adaptive)"):
        table(param_table("GA"))
    pros_cons(["Menjelajah banyak area sekaligus.", "Crossover menggabungkan fitur bagus.", "Elitisme menjaga solusi terbaik."],
              ["Banyak evaluasi KNN (populasi × generasi).", "Kurang halus menyempurnakan solusi di akhir.",
               "Bergantung pada parameter dan seed."])


# ── 5. Simulated Annealing ───────────────────────────────────────────────────
def method_sa():
    c = ALG_COLOR["SA"]
    intro("Metaheuristik satu lintasan", "Simulated Annealing: satu solusi yang berani lalu makin selektif",
          "SA hanya memegang satu solusi dan mengubahnya satu bit demi satu bit. Di awal ia mau menerima langkah yang "
          "lebih buruk agar tidak terjebak; makin dingin suhunya, makin ketat.",
          "Mencari lembah terendah dengan mata tertutup. Awalnya kamu berani mendaki sedikit untuk melihat lembah lain; "
          "lama-lama kamu hanya mau turun.", c, [("Suhu awal T₀", "100 atau 500"), ("Pendinginan α", "0,90 – 0,99"), ("Suhu akhir", "0,01")])
    html('<div class="gloss"><span><b>State</b> solusi saat ini</span><span><b>Neighbor</b> beda tepat satu bit</span>'
         '<span><b>Suhu T</b> tingkat keberanian</span><span><b>α</b> laju pendinginan</span></div>')
    cur, nb1, nb2 = "10110010", "10100010", "11100010"
    f0, f1_, f2_ = ex_fit(cur, .10), ex_fit(nb1, .10), ex_fit(nb2, .10)
    d_up = f2_ - f1_
    probs = [(T, math.exp(-DELTA_SCALE * d_up / T)) for T in (100, 10, 1, 0.1)]
    section("Langkah demi langkah", EX_NOTE)
    timeline([
        dict(t="Siapkan solusi awal", tag="T = T₀", d="Satu solusi acak (Direct) atau wakil cluster (MICC + Clustering). Solusi ini juga menjadi <b>best</b> sementara.",
             ex=chrom(cur, label="Saat ini", note_=f"{f0:.3f}")),
        dict(t="Cek suhu dan iterasi", loop=True, tag="T ≤ 0,01 atau iterasi habis",
             d="Bila suhu sudah mencapai suhu akhir atau iterasi maksimum tercapai, pencarian berhenti."),
        dict(t="Buat neighbor", loop=True, d="Pilih satu posisi secara acak, lalu balik bit-nya.",
             ex=chrom(cur, (4,), "Saat ini") + chrom(nb1, (4,), "Neighbor", "f4 mati"),
             why="Perubahan kecil memungkinkan pencarian yang teliti di sekitar solusi sekarang."),
        dict(t="Nilai dan hitung selisih Δ", loop=True, tag="Δ = fitness neighbor − fitness saat ini",
             d="Δ negatif berarti neighbor lebih baik. Δ positif berarti lebih buruk.",
             ex=calc(f"Δ = {f1_:.3f} − {f0:.3f} = <b>{f1_ - f0:+.3f}</b>", "Lebih baik → pasti diterima")),
        dict(t="Putuskan: terima atau tolak", loop=True, tag="kriteria Metropolis",
             d="Jika Δ ≤ 0, terima. Jika Δ > 0, hitung P = exp(−100·Δ / T), ambil angka acak 0–1, dan terima bila angkanya "
               "lebih kecil dari P. Faktor 100 membuat Δ sebanding dengan skala suhu.",
             ex=chrom(nb2, (2,), "Neighbor", f"{f2_:.3f}")
                + calc(f"Dari {f1_:.3f}: Δ = <b>{d_up:+.3f}</b> (lebih buruk)",
                       *[f"T = {pfmt(T)} → P = <b>{p:.3f}</b>" for T, p in probs]),
             why="Menerima langkah buruk sesekali membantu keluar dari optimum lokal."),
        dict(t="Perbarui best", loop=True, d="Bila solusi saat ini lebih baik daripada best, simpan sebagai best baru. Best tidak pernah memburuk.",
             ex=chrom(nb1, label="Best", note_=f"{f1_:.3f}")),
        dict(t="Dinginkan suhu", loop=True, tag="T ← α × T", d="Suhu dikalikan α, lalu <b>kembali ke langkah 2</b>. Hasil akhirnya adalah best, bukan solusi terakhir.",
             ex=calc("α = 0,90: 100 → 90 → 81 → 72,9", "mencapai 0,01 setelah ± 88 iterasi")),
    ], c)
    st.latex(r"P(\text{terima})=\begin{cases}1 & \Delta\le 0\\ e^{-100\,\Delta/T} & \Delta>0\end{cases}\qquad T_{t+1}=\alpha\,T_t")
    pseudo("""S <- solusi awal ; best <- S ; T <- T0
untuk i = 1 .. iterasi:
    jika T <= 0.01: berhenti
    N <- S dengan satu bit acak dibalik
    delta <- fitness(N) - fitness(S)
    jika delta <= 0 atau acak() < exp(-100*delta/T):
        S <- N
    jika fitness(S) < fitness(best): best <- S
    T <- alpha * T
kembalikan best""")

    section("Suhu dan peluang menerima pada run nyata", "Dibaca dari log langkah SA pada run SA terbaik di dataset ini.")
    srow = real_run(["SA"])
    sa_log = rd(run_dir(srow) / "sa_steps.csv", cols=["iteration", "temperature", "acceptance_probability", "delta_fitness", "accepted"]) if srow is not None else pd.DataFrame()
    if sa_log.empty:
        st.info("Log langkah SA untuk dataset ini tidak ditemukan.")
    else:
        sa_log = sa_log.sort_values("iteration")
        c1, c2 = st.columns(2)
        fig1 = go.Figure(go.Scatter(x=sa_log["iteration"], y=sa_log["temperature"], line=dict(color=c, width=3)))
        fig1.update_yaxes(type="log", title="Suhu T (skala log)")
        fig1.update_xaxes(title="Iterasi")
        up = sa_log[sa_log["delta_fitness"] > 0]
        fig2 = go.Figure(go.Scatter(x=up["iteration"], y=up["acceptance_probability"], mode="markers", marker=dict(color=c, size=6)))
        fig2.update_yaxes(title="P(terima) untuk langkah yang lebih buruk", range=[0, 1.02])
        fig2.update_xaxes(title="Iterasi")
        with c1:
            style_fig(fig1, 340, "Jadwal pendinginan", legend=False)
            plot(fig1)
        with c2:
            style_fig(fig2, 340, "Peluang menerima solusi lebih buruk", legend=False)
            plot(fig2)
        st.caption(f"Run {srow['experiment_id']} ({srow['config_id']}). Tiap titik adalah satu langkah yang tetangganya lebih buruk (Δ > 0).")
    with st.expander("Grid parameter SA (8 konfigurasi)"):
        table(param_table("SA"))
    pros_cons(["Sederhana dan hemat: 1 evaluasi KNN per iterasi.", "Bisa lolos dari optimum lokal."],
              ["Hanya satu lintasan pencarian.", "Sensitif pada T₀ dan α.", "Lambat bila fiturnya sangat banyak."])


# ── 6. Hybrid GA–SA ──────────────────────────────────────────────────────────
def method_hybrid():
    c = ALG_COLOR["Hybrid_GA_SA"]
    intro("Gabungan dua strategi", "Hybrid GA–SA: GA menjelajah, SA memoles",
          "Setiap generasi, GA menghasilkan anak seperti biasa. Dua anak terbaik lalu diperbaiki lebih teliti oleh SA.",
          "Tim pencari menyebar ke banyak daerah (GA), lalu dua lokasi paling menjanjikan digali lebih teliti (SA).",
          c, [("Kandidat local search", "2 anak terbaik"), ("Iterasi SA lokal", "50 atau 100"), ("Aturan integrasi", "ganti jika membaik")])
    section("Langkah demi langkah", EX_NOTE)
    before, after = "00111010", "00110010"
    fb, fa = ex_fit(before, .15), ex_fit(after, .10)
    timeline([
        dict(t="Buat dan nilai populasi", d="Sama seperti GA: inisialisasi, hitung fitness, catat best, cek kriteria berhenti.", loop=True),
        dict(t="Hasilkan anak (offspring)", loop=True, tag="pc · pm",
             d="Elitisme 2, turnamen berukuran 3, uniform crossover, dan mutasi bit-flip."),
        dict(t="Nilai semua anak", loop=True, d="Anak dihitung fitness-nya, lalu dua yang terkecil dipilih.",
             ex=chrom(before, label="Anak 1", note_=f"{fb:.3f}") + calc("terpilih sebagai kandidat")),
        dict(t="Jalankan SA lokal pada tiap kandidat", loop=True, tag="T₀ · α · iterasi SA",
             d="Anak menjadi solusi awal SA. SA membalik satu bit per iterasi dengan kriteria Metropolis, suhu dimulai lagi dari T₀.",
             ex=chrom(before, (5,), "Mulai") + chrom(after, (5,), "Best SA", f"{fa:.3f}"),
             why="GA jarang mencoba perubahan satu bit secara terarah; SA mengisinya."),
        dict(t="Aturan integrasi", loop=True, d="Hasil SA menggantikan anak <b>hanya jika fitness-nya benar-benar lebih kecil</b>. Bila tidak, anak lama dipertahankan.",
             ex=calc(f"{fa:.3f} &lt; {fb:.3f} → <b>diganti</b>"),
             why="SA lokal tidak pernah memperburuk populasi."),
        dict(t="Lanjut ke generasi berikutnya", loop=True, d="Populasi baru terbentuk, lalu <b>kembali ke langkah 1</b>."),
    ], c)
    pseudo("""populasi <- inisialisasi (acak atau clustering)
untuk gen = 0 .. gens:
    evaluasi populasi ; perbarui best ; cek berhenti
    baru <- 2 elit + anak (turnamen, crossover, mutasi)
    kandidat <- 2 anak dengan fitness terkecil
    untuk tiap x dalam kandidat:
        y <- SA(solusi_awal = x, T0, alpha, iterasi_sa)
        jika fitness(y) < fitness(x): ganti x dengan y
    populasi <- baru
kembalikan best""")
    section("Biaya komputasi", "Perkiraan jumlah evaluasi KNN, dibandingkan GA dengan populasi dan generasi yang sama.")
    rows = []
    for _, r in PARAMS[PARAMS.algorithm == "Hybrid_GA_SA"].iterrows():
        n_sa = sa_length(r.p_T0, r.p_cooling, r.p_iters)
        per_gen = int(r.p_pop) + (int(r.p_pop) - 2) + 2 * (1 + n_sa)
        hy = int(r.p_pop) + int(r.p_gens) * per_gen
        ga = (int(r.p_gens) + 1) * int(r.p_pop)
        rows.append({"Konfigurasi": r.config_id, "Populasi": int(r.p_pop), "Generasi": int(r.p_gens), "Iterasi SA lokal": n_sa,
                     "Evaluasi/generasi": per_gen, "Total Hybrid ≈": hy, "Total GA setara ≈": ga, "Rasio": round(hy / ga, 1)})
    cost = pd.DataFrame(rows)
    table(cost[cost["Konfigurasi"].str.endswith("FIXED")].reset_index(drop=True))
    st.caption("Angka ini batas atas bila tidak berhenti lebih awal. Bandingkan dengan adil memakai sumbu ‘evaluasi fitness’ di halaman Bandingkan.")

    section("Seberapa sering SA lokal membantu?", "Dihitung dari log run Hybrid.")
    Gh = GROUPS[(GROUPS.dataset == SEL["ds"]) & (GROUPS.algorithm == "Hybrid_GA_SA")]
    if SEL["alg"] == "Hybrid_GA_SA":
        hrow, why = ROW, "run yang dipilih di halaman Proses"
    elif Gh.empty:
        hrow, why = None, ""
    else:
        b = best_row(Gh, SEL["crit"], SEL["asc"])
        R = SUMM[(SUMM.dataset == SEL["ds"]) & (SUMM.scenario == b["scenario"]) & (SUMM.algorithm == "Hybrid_GA_SA") &
                 (SUMM.config_id == b["config_id"]) & (SUMM.k == b["k"])]
        hrow, why = best_row(R, SEL["crit"], SEL["asc"]), "run Hybrid terbaik pada dataset ini"
    if hrow is None:
        st.info("Belum ada run Hybrid untuk dataset ini.")
    else:
        ig = rd(run_dir(hrow) / "hybrid_integration.csv", cols=["generation_id", "individual_id", "fitness_before_sa", "fitness_after_sa", "integrated"])
        if ig.empty:
            st.info("hybrid_integration.csv tidak ditemukan untuk run ini.")
        else:
            ig["gain"] = ig["fitness_before_sa"] - ig["fitness_after_sa"]
            imp = ig[ig["integrated"].astype(str).str.lower() == "true"]
            kpis([("Pemanggilan SA lokal", len(ig), why), ("Menghasilkan perbaikan", f"{100 * len(imp) / len(ig):.0f}%", f"{len(imp)} dari {len(ig)}"),
                  ("Rata-rata perbaikan", f"{imp['gain'].mean():.4f}" if len(imp) else "—", "penurunan fitness saat terintegrasi")])
            fig = px.histogram(ig, x="gain", nbins=30, color_discrete_sequence=[c])
            fig.update_xaxes(title="Perbaikan fitness (sebelum − sesudah SA)")
            fig.update_yaxes(title="Jumlah pemanggilan")
            style_fig(fig, 280, f"Distribusi perbaikan · {hrow['config_id']} · seed {int(hrow['seed'])}", legend=False)
            plot(fig)
    with st.expander("Grid parameter Hybrid (8 konfigurasi dasar × fixed/adaptive)"):
        table(param_table("Hybrid_GA_SA"))
    pros_cons(["Eksplorasi global ditambah penyempurnaan lokal.", "SA tidak pernah memperburuk anak."],
              ["Evaluasi KNN jauh lebih banyak.", "Parameter lebih banyak.", "Belum tentu unggul bila dihitung per evaluasi."])


# ── 7. Perbandingan ──────────────────────────────────────────────────────────
def method_versus():
    section("GA, SA, dan Hybrid berdampingan", "Rangkuman perbedaan cara kerja. Hasil angkanya ada di halaman Ringkasan dan Bandingkan.")
    rows = [("Jumlah solusi yang dipegang", "20–30", "1", "20–30"),
            ("Cara membuat solusi baru", "Crossover + mutasi", "Balik 1 bit", "Crossover + mutasi, lalu balik 1 bit"),
            ("Menerima yang lebih buruk?", "Bisa muncul sebagai anak", "Ya, dengan peluang Metropolis", "Hanya di dalam lintasan SA lokal"),
            ("Menjaga yang terbaik", "Elitisme 2", "Catatan best", "Elitisme 2 + aturan integrasi"),
            ("Kekuatan utama", "Eksplorasi", "Hemat dan sederhana", "Eksplorasi + penyempurnaan"),
            ("Biaya evaluasi", "Sedang", "Rendah", "Tinggi")]
    head = "".join(f'<th><span class="dot" style="background:{ALG_COLOR[a]}"></span>{ALG_SHORT[a]}</th>' for a in ALG_KEYS)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    html(f'<div class="vs-wrap"><table class="vs"><thead><tr><th>Aspek</th>{head}</tr></thead><tbody>{body}</tbody></table></div>')
    section("Kapan memilih yang mana?")
    tiles([("Pilih SA", "Waktu komputasi terbatas dan ingin metode yang mudah dijelaskan.", SA_C),
           ("Pilih GA", "Ruang fitur luas dan ingin menjelajah banyak kombinasi.", GA_C),
           ("Pilih Hybrid", "Kualitas solusi diutamakan dan biaya evaluasi masih terjangkau.", HY_C)])
    st.caption("Ini panduan umum, bukan temuan eksperimen. Buktikan dengan hasil run pada dataset Anda.")


def render_methods():
    pagehead("Bagaimana mesin memilih fitur?",
             "Ikuti bab dari kiri ke kanan. Setiap bab menjelaskan konsep dan aturannya; proses nyata dengan data run ada di halaman Proses.")
    views = {"① Dasar": method_overview, "② Fitness": method_fitness, "③ MICC": method_micc,
             "④ GA": method_ga, "⑤ SA": method_sa, "⑥ Hybrid": method_hybrid, "⑦ Perbandingan": method_versus}
    v = st.radio("Bab", list(views), horizontal=True, key="method_view", label_visibility="collapsed")
    views[v]()
    render_footer_hint(list(views), v)


def render_footer_hint(names, current):
    i = names.index(current)
    if i + 1 < len(names):
        html(f'<div class="next">Bab berikutnya: <b>{names[i + 1]}</b>. Pilih di deretan bab di atas.</div>')

# ═════════════════════════════════════════════════════════════════════════════
# 10. HALAMAN: KNN
# ═════════════════════════════════════════════════════════════════════════════
def code_name(ds, c):
    if ds == "WDBC":
        return {0: "Benign (B)", 1: "Malignant (M)"}.get(int(c), f"Kelas {c}")
    return f"Kelas {c}"


@st.cache_data(show_spinner=False)
def toy_data(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal([-1.0, -0.6], 0.95, (55, 2))
    b = rng.normal([1.0, 0.7], 0.95, (55, 2))
    X = np.vstack([a, b])
    y = np.r_[np.zeros(55, int), np.ones(55, int)]
    flip = rng.choice(len(y), 7, replace=False)      # label ‘nakal’ agar efek k terlihat
    y[flip] = 1 - y[flip]
    return X, y


def knn_how():
    section("Cara KNN memutuskan kelas", "Tiga langkah yang sama untuk setiap sampel yang diuji.")
    timeline([
        dict(t="Hitung jarak", d="Jarak dari sampel uji ke setiap sampel latih, hanya pada fitur yang dipilih (bit bernilai 1)."),
        dict(t="Ambil k tetangga terdekat", tag="k", d="Sebanyak k sampel latih dengan jarak terkecil menjadi tetangga."),
        dict(t="Voting", d="Kelas yang paling banyak muncul di antara k tetangga menjadi prediksi."),
    ], GA_C)
    note("Contoh dengan data dan subset fitur nyata ada di tab ‘Data nyata’.", GA_C)


def knn_role():
    ds = SEL["ds"]
    st.markdown("#### Peran KNN dalam penelitian ini")
    st.markdown("KNN dipakai di **dua tempat** dengan data yang berbeda — itulah yang menjaga evaluasi tetap bersih:")
    flow([("Tuning k", "KNN dengan k ∈ {1,3,…,15} dilatih di inner-train, dinilai di validation. k* = F1-Macro tertinggi (seri → k lebih kecil)."),
          ("Fitness (dipanggil ribuan kali)", "Untuk tiap mask: KNN (k tetap) dilatih di inner-train pada fitur terpilih, error dihitung di validation."),
          ("Evaluasi akhir", "Mask terbaik: KNN dilatih ulang di seluruh train, diuji sekali di test → akurasi, presisi, recall, F1-Macro.")],
         hl=[1], color="#10151C")
    ks = sorted(SUMM[SUMM.dataset == ds]["k"].unique())
    rec = rj(RESULTS / "knn_tuning" / f"{ds}_recommended_k.json").get("k_star")
    kpis([("k* hasil tuning", rec if rec is not None else "—", "F1-Macro validation tertinggi"),
          ("k pada grid eksperimen", ", ".join(map(str, ks)), "k* + kandidat dashboard"),
          ("Metrik utama", "F1-Macro", "rata-rata F1 antar kelas")])
    note("Mengapa F1-Macro? Ia menilai tiap kelas setara sehingga tidak ‘tertipu’ ketika satu kelas jauh lebih banyak. "
         "Akurasi tetap dipakai di dalam fitness (error = 1 − akurasi) agar konsisten dengan rumusan penelitian.",
         "#10151C")


def knn_tuning():
    ds = SEL["ds"]
    st.markdown("#### Tuning nilai k")
    files = {p.name.replace("_tuning.csv", ""): p for p in sorted((RESULTS / "knn_tuning").glob("*_tuning.csv"))}
    if not files:
        st.info("Belum ada file `results/knn_tuning/<dataset>_tuning.csv`. Jalankan bagian 05 notebook.")
    else:
        c = st.columns([1.2, 1])
        cmp_all = c[0].checkbox("Bandingkan semua dataset", value=False, key="tune_all")
        metric = c[1].selectbox("Metrik", ["f1_macro", "accuracy", "precision_macro", "recall_macro", "error"],
                                format_func=lambda m: METRIC_LABEL.get(m, "Error validasi"), key="tune_metric")
        use = list(files) if cmp_all else [ds] if ds in files else list(files)[:1]
        fig = go.Figure()
        for i, name in enumerate(use):
            t = rd(files[name]).sort_values("k")
            if t.empty or metric not in t:
                continue
            kstar = int(t.sort_values(["f1_macro", "k"], ascending=[False, True]).iloc[0]["k"])
            fig.add_trace(go.Scatter(x=t["k"], y=t[metric], mode="lines+markers", name=name,
                                     line=dict(width=3, color=PALETTE[i % len(PALETTE)]), marker=dict(size=8)))
            kv = t[t["k"] == kstar][metric]
            fig.add_trace(go.Scatter(x=[kstar], y=kv, mode="markers", showlegend=False, hovertext=f"k* {name}",
                                     marker=dict(size=17, symbol="star", color=PALETTE[i % len(PALETTE)], line=dict(width=2, color="white"))))
        fig.update_xaxes(title="k", dtick=2)
        fig.update_yaxes(title=METRIC_LABEL.get(metric, "Error validasi"))
        style_fig(fig, 360, "Kinerja KNN di validation untuk tiap k (bintang = k* terpilih)")
        plot(fig)
        t = rd(files[ds]) if ds in files else pd.DataFrame()
        if not t.empty:
            table(t.sort_values("k").round(4))

    st.markdown("#### Dampak k pada hasil akhir eksperimen")
    S = SUMM[(SUMM.dataset == ds) & (SUMM.scenario == SEL["scen"])]
    m = st.selectbox("Metrik", ["f1_macro", "accuracy", "fitness_validation", "n_selected"],
                     format_func=lambda x: METRIC_LABEL[x], key="kimpact_metric")
    agg = S.groupby(["algorithm", "k"])[m].agg(["mean", "std", "count"]).reset_index().fillna({"std": 0})
    fig = go.Figure()
    for a in ALG_KEYS:
        s = agg[agg.algorithm == a]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(x=s["k"], y=s["mean"], mode="lines+markers", name=ALG_SHORT[a],
                                 line=dict(color=ALG_COLOR[a], width=3), marker=dict(size=8),
                                 error_y=dict(type="data", array=s["std"], visible=True, thickness=1.2)))
    fig.update_xaxes(title="k", dtick=2)
    fig.update_yaxes(title=METRIC_LABEL[m])
    style_fig(fig, 340, f"{METRIC_LABEL[m]} vs k · skenario {SCEN_NAME.get(SEL['scen'])} (rata-rata ± SD semua konfigurasi & seed)")
    plot(fig)


def _pca_view(Xtr, Xq, nb_idx, ytr, q_pred, q_true, ds, title):
    nc = min(2, Xtr.shape[1])
    pca = PCA(n_components=nc, random_state=42)
    T = pca.fit_transform(Xtr)
    Q = pca.transform(Xq)
    if nc == 1:
        T, Q = np.c_[T, np.zeros(len(T))], np.c_[Q, np.zeros(len(Q))]
    fig = go.Figure()
    for i, cl in enumerate(sorted(np.unique(ytr))):
        m = ytr == cl
        fig.add_trace(go.Scatter(x=T[m, 0], y=T[m, 1], mode="markers", name=code_name(ds, cl),
                                 marker=dict(size=7, opacity=.55, color=CLASS_COLORS[i % len(CLASS_COLORS)])))
    for j in nb_idx:
        fig.add_trace(go.Scatter(x=[Q[0, 0], T[j, 0]], y=[Q[0, 1], T[j, 1]], mode="lines", showlegend=False,
                                 line=dict(color="#99A2AF", width=1, dash="dot"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=T[nb_idx, 0], y=T[nb_idx, 1], mode="markers+text", name="Tetangga",
                             text=[f"N{i + 1}" for i in range(len(nb_idx))], textposition="top center",
                             marker=dict(size=14, symbol="circle-open", color=INK, line=dict(width=2))))
    fig.add_trace(go.Scatter(x=Q[:, 0], y=Q[:, 1], mode="markers", name=f"Query (benar {code_name(ds, q_true)}, prediksi {code_name(ds, q_pred)})",
                             marker=dict(size=18, symbol="star", color="#D9A21B", line=dict(width=2, color=INK))))
    ev = float(pca.explained_variance_ratio_.sum()) if nc > 0 else 0
    fig.update_xaxes(title="PC1")
    fig.update_yaxes(title="PC2" if nc > 1 else "")
    style_fig(fig, 430, f"{title} · PCA menjelaskan {100 * ev:.1f}%")
    return fig


def knn_real():
    ds = SEL["ds"]
    st.markdown("#### Tetangga pada data nyata: subset terpilih vs semua fitur")
    st.caption("Jarak Euclidean dihitung di seluruh dimensi fitur yang dipakai; PCA 2D hanya untuk menggambar. Panel kiri memakai "
               "semua fitur, panel kanan memakai subset fitur dari run yang dipilih di halaman Proses.")
    p = prep_dir(ds)
    xtr_df, xte_df = rd(p / "X_train.csv"), rd(p / "X_test.csv")
    ytr_df, yte_df = rd(p / "y_train.csv"), rd(p / "y_test.csv")
    feats = [str(f) for f in META.get("selected_feature_names", [])]
    if xtr_df.empty or xte_df.empty or ytr_df.empty or yte_df.empty or not feats:
        st.warning("Butuh `results/preprocessing/<dataset>/X_train.csv, X_test.csv, y_train.csv, y_test.csv` dan "
                   "`selected_feature_names` pada metadata run.")
        return
    common = [f for f in feats if f in xtr_df.columns and f in xte_df.columns]
    if not common:
        st.error("Nama fitur terpilih tidak cocok dengan kolom X_train.csv.")
        return
    ytr, yte = ytr_df.iloc[:, 0].to_numpy(), yte_df.iloc[:, 0].to_numpy()
    Xtr_a, Xte_a = xtr_df.to_numpy(float), xte_df.to_numpy(float)
    Xtr_s, Xte_s = xtr_df[common].to_numpy(float), xte_df[common].to_numpy(float)
    k = min(max(1, SEL["k"]), len(Xtr_a))
    knn_a = KNeighborsClassifier(n_neighbors=k).fit(Xtr_a, ytr)
    knn_s = KNeighborsClassifier(n_neighbors=k).fit(Xtr_s, ytr)
    pa, ps = knn_a.predict(Xte_a), knn_s.predict(Xte_s)
    rows = []
    for name, pr, nf in [("Semua fitur", pa, Xtr_a.shape[1]), (f"Subset terpilih", ps, len(common))]:
        rows.append({"Representasi": name, "Jumlah fitur": nf, "Akurasi test": round(accuracy_score(yte, pr), 4),
                     "F1-Macro test": round(f1_score(yte, pr, average="macro", zero_division=0), 4),
                     "Salah prediksi": int((pr != yte).sum())})
    table(pd.DataFrame(rows))

    wrong = np.flatnonzero(ps != yte)
    only_wrong = st.checkbox(f"Hanya data test yang salah diprediksi oleh subset ({len(wrong)})", value=False,
                             disabled=len(wrong) == 0, key="knn_wrong")
    if only_wrong and len(wrong):
        qi = int(st.selectbox("Data test", wrong.tolist(), format_func=lambda i: f"indeks {i}", key="knn_q_wrong"))
    elif len(Xte_a) > 1:
        qi = int(st.slider("Indeks data test (query)", 0, len(Xte_a) - 1, 0, key="knn_q"))
    else:
        qi = 0
    dist_a, nb_a = NearestNeighbors(n_neighbors=k).fit(Xtr_a).kneighbors(Xte_a[qi:qi + 1])
    dist_s, nb_s = NearestNeighbors(n_neighbors=k).fit(Xtr_s).kneighbors(Xte_s[qi:qi + 1])
    nb_a, nb_s, dist_s = nb_a[0], nb_s[0], dist_s[0]
    jac = len(set(nb_a) & set(nb_s)) / len(set(nb_a) | set(nb_s))
    kpis([("Kelas sebenarnya", code_name(ds, yte[qi]), None), ("Prediksi · semua fitur", code_name(ds, pa[qi]), "benar" if pa[qi] == yte[qi] else "salah"),
          ("Prediksi · subset", code_name(ds, ps[qi]), "benar" if ps[qi] == yte[qi] else "salah"),
          ("Tetangga yang sama", f"{100 * jac:.0f}%", "Jaccard kedua himpunan tetangga")])
    c1, c2 = st.columns(2)
    with c1:
        plot(_pca_view(Xtr_a, Xte_a[qi:qi + 1], nb_a, ytr, pa[qi], yte[qi], ds, "Semua fitur"))
    with c2:
        plot(_pca_view(Xtr_s, Xte_s[qi:qi + 1], nb_s, ytr, ps[qi], yte[qi], ds, "Subset terpilih"))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Tetangga (subset terpilih)**")
        nbt = pd.DataFrame({"Peringkat": np.arange(1, k + 1), "Indeks data latih": nb_s, "Kelas": [code_name(ds, c) for c in ytr[nb_s]],
                            "Jarak Euclidean": dist_s.round(4)})
        table(nbt)
    with c2:
        st.markdown("**Hasil voting**")
        vt = pd.Series([code_name(ds, c) for c in ytr[nb_s]]).value_counts().rename_axis("Kelas").reset_index(name="Suara")
        table(vt)
        st.caption("Fitur terpilih: " + ", ".join(fdisp(ds, f) for f in common[:12]) + (" …" if len(common) > 12 else ""))


def render_knn():
    pagehead("K-Nearest Neighbors", "Pengklasifikasi yang menilai setiap subset fitur: cara kerjanya, perannya dalam penelitian, dan penentuan k.")
    tabs = st.tabs(["Cara kerja", "Peran dalam penelitian", "Tuning k", "Data nyata"])
    for t, fn in zip(tabs, [knn_how, knn_role, knn_tuning, knn_real]):
        with t:
            fn()

# ═════════════════════════════════════════════════════════════════════════════
# 11. HALAMAN: TELUSURI RUN
# ═════════════════════════════════════════════════════════════════════════════
BIT_SCALE = [[0, "#E1E5EA"], [1, INK]]


def bit_heatmap(bitstrings, labels, names, title):
    z = np.array([[int(c) for c in str(s)] for s in bitstrings])
    show_ticks = z.shape[1] <= 60
    fig = go.Figure(go.Heatmap(z=z, x=names if show_ticks else list(range(z.shape[1])), y=labels, colorscale=BIT_SCALE,
                               showscale=False, xgap=1 if show_ticks else 0, ygap=1,
                               hovertemplate="%{y} · %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    if show_ticks:
        fig.update_xaxes(tickangle=-60)
    style_fig(fig, max(240, 34 * len(labels) + (150 if show_ticks else 70)), title, legend=False)
    return fig


def trace_ga(names):
    d = RDIR
    if SEL["alg"] == "SA":
        st.info("Run yang dipilih adalah SA — operator GA (seleksi, crossover, mutasi) tidak berlaku. "
                "Pilih algoritma lain pada bagian Pilih eksperimen di atas.")
        return
    pop = rd(d / "population.csv", cols=["generation", "individual_id", "chromosome", "fitness", "accuracy", "error", "n_selected"])
    sel, cross, mut = rd(d / "selection.csv"), rd(d / "crossover.csv"), rd(d / "mutation.csv")
    if pop.empty:
        st.warning("`population.csv` tidak ditemukan untuk run ini.")
        return
    gens = sorted(pop["generation"].astype(int).unique())
    gen = int(st.select_slider("Pilih generasi", options=gens, value=gens[1] if len(gens) > 1 else gens[0], key=f"tr_gen|{RDIR.name}"))
    if gen > 0 and not cross.empty:
        cg = cross[cross["generation"].astype(int) == gen]
        mg_all = mut[mut["generation"].astype(int) == gen] if not mut.empty else pd.DataFrame()
        n_pairs = len(cg)
        n_cross = int((cg["crossover_applied"].astype(str).str.lower() == "true").sum())
        n_swap = sum(len(load_json_list(x)) for x in cg["points"])
        n_flip = sum(len(load_json_list(x)) for x in mg_all["mutation_positions"]) if len(mg_all) else 0
        prev_best = pop[pop["generation"].astype(int) == gen - 1]["fitness"].min()
        now_best = pop[pop["generation"].astype(int) == gen]["fitness"].min()
        st.markdown(f"##### Ringkasan generasi {gen}")
        kpis([("Pasangan induk", n_pairs, "hasil seleksi turnamen"), ("Crossover terjadi", f"{n_cross} dari {n_pairs}", "sesuai peluang pc"),
              ("Gen ditukar", n_swap, "total pada semua pasangan"), ("Gen dimutasi", n_flip, "total bit yang dibalik"),
              ("Fitness terbaik", fmt(now_best, 5), f"generasi sebelumnya {fmt(prev_best, 5)}")])
    st.markdown("##### Populasi")
    pg = pop[pop["generation"] == gen].sort_values("fitness").reset_index(drop=True)

    def origin(i):
        n = int(str(i).split("_I")[-1])
        return "inisialisasi" if gen == 0 else ("elit (salinan)" if n < 2 else "offspring")

    pg["Asal"] = pg["individual_id"].map(origin)
    n_show = len(pg) if len(pg) <= 1 else st.slider("Individu terbaik yang ditampilkan", 1, len(pg), min(8, len(pg)), key=f"tr_nshow|{RDIR.name}")
    view = pg.head(n_show)
    t = view[["individual_id", "Asal", "fitness", "accuracy", "n_selected"]].copy()
    t["fitness"], t["accuracy"] = t["fitness"].round(5), t["accuracy"].round(4)
    t["kromosom"] = view["chromosome"]
    table(t.rename(columns={"individual_id": "Individu", "accuracy": "akurasi val.", "n_selected": "fitur"}))
    st.markdown(f"**Matriks kromosom generasi {gen}**")
    bit_legend()
    bit_rows([(i, c, [], "f") for i, c in zip(view["individual_id"], view["chromosome"])], names=names)

    if gen == 0:
        st.info("Generasi 0 adalah populasi awal, sehingga belum ada seleksi, crossover, atau mutasi. Geser ke generasi 1 atau lebih.")
        return
    sg = sel[sel["generation"] == gen] if not sel.empty else pd.DataFrame()
    if sg.empty:
        st.info("Tidak ada log operator untuk generasi ini (individu generasi ini seluruhnya elit).")
    else:
        st.markdown("##### 1 · Seleksi turnamen")
        pair = st.selectbox("Pasangan induk yang diperiksa", sg["pair_id"].tolist(), key=f"tr_pair|{RDIR.name}|{gen}")
        sr = sg[sg["pair_id"] == pair].iloc[0]
        prev = pop[pop["generation"] == gen - 1].set_index("individual_id")["fitness"]
        c1, c2 = st.columns(2)
        for col, no in [(c1, 1), (c2, 2)]:
            tour = load_json_list(sr.get(f"tournament{no}"))
            ids = [f"G{gen - 1}_I{i}" for i in tour]
            win = sr.get(f"parent{no}_id")
            lines = " · ".join(f"<b>{i.split('_')[-1]}</b> ({fmt(prev.get(i), 4)})" if i == win else f"{i.split('_')[-1]} ({fmt(prev.get(i), 4)})" for i in ids)
            with col:
                html(f'<div class="card"><h4>Induk {no}</h4><div style="font-size:.88rem">Peserta turnamen (fitness): {lines}<br>'
                     f'Pemenang: <b>{win}</b> — fitness terendah menang.</div></div>')
        cr = cross[cross["pair_id"] == pair] if not cross.empty else pd.DataFrame()
        if not cr.empty:
            cr = cr.iloc[0]
            st.markdown("##### 2 · Uniform crossover")
            swap = load_json_list(cr.get("points"))
            applied = str(cr.get("crossover_applied")).lower() == "true"
            kpis([("Crossover terjadi", "Ya" if applied else "Tidak", f"pc = {fmt(cr.get('pc_used'), 3)}"),
                  ("Gen ditukar", len(swap), "posisi dengan topeng acak = 1"), ("pm pada generasi ini", fmt(cr.get("pm_used"), 3), "dicatat di log crossover")])
            bit_legend('<span><i class="s"></i>gen yang ditukar</span>')
            bit_rows([("Induk 1", cr["parent1"], swap, "s"), ("Induk 2", cr["parent2"], swap, "s"),
                      ("Anak 1 (pra-mutasi)", cr["child1_pre_mutation"], swap, "s"),
                      ("Anak 2 (pra-mutasi)", cr["child2_pre_mutation"], swap, "s")], names=names)
        mg = mut[mut["offspring_id"].astype(str).str.startswith(f"G{gen}_{pair}_C")] if not mut.empty else pd.DataFrame()
        if not mg.empty:
            st.markdown("##### 3 · Mutasi bit-flip")
            bit_legend('<span><i class="f"></i>gen yang dibalik</span>')
            for _, mr in mg.iterrows():
                pos = load_json_list(mr["mutation_positions"])
                bit_rows([(f"{mr['offspring_id'].split('_')[-1]} sebelum", mr["chromosome_before"], pos, "f"),
                          (f"{mr['offspring_id'].split('_')[-1]} sesudah", mr["chromosome_after"], pos, "f")], names=names)
                flipped = [names[i] for i in pos if i < len(names)]
                st.caption(f"Gen dibalik: {', '.join(flipped) if flipped else 'tidak ada (mutasi tidak mengenai gen mana pun)'}")
    if SEL["alg"] == "Hybrid_GA_SA":
        ig = rd(d / "hybrid_integration.csv")
        if not ig.empty:
            g = ig[ig["generation_id"] == gen]
            st.markdown("##### 4 · Keputusan integrasi SA lokal")
            if g.empty:
                st.caption("Tidak ada SA lokal pada generasi ini.")
            else:
                t = g[["individual_id", "fitness_before_sa", "fitness_after_sa", "integrated"]].copy()
                t["perbaikan"] = (t["fitness_before_sa"] - t["fitness_after_sa"]).round(5)
                table(t.rename(columns={"individual_id": "Kandidat", "fitness_before_sa": "fitness sebelum SA",
                                        "fitness_after_sa": "fitness sesudah SA", "integrated": "menggantikan offspring"}))
                st.caption("Hasil SA menggantikan offspring hanya jika fitness-nya lebih rendah.")


def trace_sa(names):
    d = RDIR
    steps = rd(d / "sa_steps.csv")
    if steps.empty:
        st.info("Run ini tidak memiliki `sa_steps.csv` (GA murni tidak menjalankan SA).")
        return
    if "generation_id" in steps and steps["generation_id"].notna().any():
        st.caption("Run Hybrid: setiap generasi menjalankan SA lokal pada 2 offspring terbaik. Pilih lintasan SA yang ingin dilihat.")
        c1, c2 = st.columns(2)
        g = c1.selectbox("Generasi", sorted(steps["generation_id"].dropna().astype(int).unique()), key=f"sa_gen|{RDIR.name}")
        sub = steps[steps["generation_id"] == g]
        ind = c2.selectbox("Kandidat local search", sorted(sub["individual_id"].dropna().unique()), key=f"sa_ind|{RDIR.name}|{g}")
        steps = sub[sub["individual_id"] == ind]
    steps = steps.sort_values("iteration").reset_index(drop=True)
    acc = steps["accepted"].astype(str).str.lower() == "true"
    uphill = acc & (steps["delta_fitness"] > 0)
    kpis([("Iterasi", len(steps), None), ("Diterima", f"{100 * acc.mean():.0f}%", f"{int(acc.sum())} langkah"),
          ("Lebih buruk tetapi diterima", int(uphill.sum()), "lolos berkat peluang exp(−Δ/T)"),
          ("Ditolak", int((~acc).sum()), None), ("Fitness terbaik", fmt(steps["best_fitness_so_far"].iloc[-1], 5), "best-so-far akhir")])
    its = steps["iteration"].astype(int).tolist()
    it = int(st.select_slider("Pilih langkah SA", options=its, value=its[0], key=f"sa_it|{RDIR.name}"))
    sr = steps[steps["iteration"] == it].iloc[0]
    accepted = str(sr["accepted"]).lower() == "true"
    html(f'<div class="card"><span class="tag {"acc" if accepted else "rej"}">{"DITERIMA" if accepted else "DITOLAK"}</span>'
         f'<div style="margin-top:.6rem;display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.3rem 1.2rem;font-size:.9rem">'
         f'<span>Fitness saat ini <b>{fmt(sr["fitness_current"], 5)}</b></span><span>Fitness tetangga <b>{fmt(sr["fitness_neighbor"], 5)}</b></span>'
         f'<span>Δ fitness <b>{float(sr["delta_fitness"]):+.5f}</b></span><span>Suhu T <b>{fmt(sr["temperature"], 4)}</b></span>'
         f'<span>P(terima) <b>{fmt(sr["acceptance_probability"], 5)}</b></span><span>Δ terskala (×100) <b>{fmt(sr.get("delta_scaled", float(sr["delta_fitness"]) * DELTA_SCALE), 4)}</b></span><span>Angka acak <b>{fmt(sr["random_number"], 5)}</b></span>'
         f'<span>Best-so-far <b>{fmt(sr["best_fitness_so_far"], 5)}</b></span></div>'
         f'<div style="margin-top:.5rem;font-size:.85rem;color:{MUTED}">'
         + ("Δ ≤ 0 → tetangga lebih baik atau sama, selalu diterima." if float(sr["delta_fitness"]) <= 0 else
            f"Δ > 0 → diterima hanya jika angka acak < P. Di sini {fmt(sr['random_number'], 4)} {'<' if accepted else '≥'} {fmt(sr['acceptance_probability'], 4)}.")
         + "</div></div>")
    bi = int(sr["neighbor_bit_index"])
    bit_legend('<span><i class="f"></i>bit yang dibalik untuk membentuk tetangga</span>')
    bit_rows([("Solusi saat ini", sr["current_solution_before"], [bi], "f"), ("Tetangga", sr["neighbor_solution"], [bi], "f"),
              ("Setelah keputusan", sr["current_solution_after"], [], "f")], names=names)
    if bi < len(names):
        now = str(sr["neighbor_solution"])[bi] == "1"
        st.caption(f"Bit {bi} = fitur **{fdisp(SEL['ds'], names[bi])}** {'ditambahkan ke' if now else 'dikeluarkan dari'} subset pada tetangga ini.")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=steps["iteration"], y=steps["fitness_current"], name="Fitness solusi saat ini", line=dict(color="#2A5CAA", width=2)))
    fig.add_trace(go.Scatter(x=steps["iteration"], y=steps["best_fitness_so_far"], name="Best-so-far", line=dict(color=INK, width=3)))
    fig.add_trace(go.Scatter(x=steps.loc[acc, "iteration"], y=steps.loc[acc, "fitness_neighbor"], mode="markers", name="Tetangga diterima",
                             marker=dict(color="#1E8E5A", size=7)))
    fig.add_trace(go.Scatter(x=steps.loc[~acc, "iteration"], y=steps.loc[~acc, "fitness_neighbor"], mode="markers", name="Tetangga ditolak",
                             marker=dict(color="#C8393F", size=7, symbol="x")))
    fig.add_vline(x=it, line_dash="dash", line_color="#99A2AF")
    fig.update_xaxes(title="Iterasi")
    fig.update_yaxes(title="Fitness (minimisasi)")
    style_fig(fig, 380, "Lintasan SA")
    plot(fig)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.08,
                        subplot_titles=("Peluang penerimaan vs angka acak (acak < peluang → diterima)", "Suhu"))
    fig.add_trace(go.Scatter(x=steps["iteration"], y=steps["acceptance_probability"], name="P(terima)", line=dict(color="#B9540F", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps["iteration"], y=steps["random_number"], mode="markers", name="Angka acak",
                             marker=dict(size=5, color=np.where(acc, "#1E8E5A", "#C8393F"))), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps["iteration"], y=steps["temperature"], name="Suhu", line=dict(color="#677282", width=2), showlegend=False), row=2, col=1)
    fig.update_yaxes(type="log", row=2, col=1)
    fig.update_xaxes(title="Iterasi", row=2, col=1)
    style_fig(fig, 420)
    plot(fig)
    with st.expander("Log lengkap penerimaan / penolakan"):
        table(steps[["iteration", "fitness_current", "fitness_neighbor", "delta_fitness", "temperature",
                     "acceptance_probability", "random_number", "accepted", "best_fitness_so_far"]].round(6))


def trace_curve(names):
    ds = SEL["ds"]
    kpis([("Fitness validasi", fmt(ROW.get("fitness_validation")), "diminimalkan"), ("Akurasi test", fmt(ROW.get("accuracy"), 4), None),
          ("F1-Macro test", fmt(ROW.get("f1_macro"), 4), None),
          ("Presisi / Recall (macro)", f"{fmt(ROW.get('precision_macro'), 3)} / {fmt(ROW.get('recall_macro'), 3)}", None),
          ("Fitur terpilih", int(ROW.get("n_selected", 0)), f"reduksi {fmt(ROW.get('feature_reduction_pct'), 1)}%"),
          ("Waktu", f"{fmt(ROW.get('runtime_seconds'), 1)} s", META.get("stop_reason"))])
    t = trajectory(ROW)
    if not t.empty:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Fitness terbaik (best-so-far)", "Jumlah fitur pada solusi terbaik"))
        col = ALG_COLOR.get(SEL["alg"], INK)
        xl = "Iterasi" if SEL["alg"] == "SA" else "Generasi"
        fig.add_trace(go.Scatter(x=t["step"], y=t["fitness"], mode="lines+markers", line=dict(color=col, width=3), name="fitness"), row=1, col=1)
        fig.add_trace(go.Scatter(x=t["step"], y=t["n_selected"], mode="lines+markers", line=dict(color=col, width=3), name="fitur", showlegend=False), row=1, col=2)
        fig.update_xaxes(title=xl)
        style_fig(fig, 340, legend=False)
        plot(fig)
    c1, c2 = st.columns(2)
    with c1:
        cm = rd(RESULTS / "evaluation" / f"{ROW['experiment_id']}_confusion_matrix.csv")
        if cm.empty:
            st.caption("Confusion matrix tidak ditemukan di results/evaluation/.")
        else:
            z = cm.to_numpy()
            labs = [code_name(ds, i) for i in range(z.shape[0])]
            fig = go.Figure(go.Heatmap(z=z, x=[f"Prediksi {l}" for l in labs], y=[f"Aktual {l}" for l in labs], colorscale="Blues",
                                       text=z, texttemplate="%{text}", showscale=False))
            fig.update_yaxes(autorange="reversed")
            style_fig(fig, 320, "Confusion matrix (test)", legend=False)
            plot(fig)
    with c2:
        rep = rj(RESULTS / "evaluation" / f"{ROW['experiment_id']}_classification_report.json")
        if rep:
            rows = [{"kelas": (code_name(ds, k) if k.isdigit() else k), "presisi": v.get("precision"), "recall": v.get("recall"),
                     "f1": v.get("f1-score"), "support": v.get("support")} for k, v in rep.items() if isinstance(v, dict)]
            table(pd.DataFrame(rows).round(4))
    st.markdown("##### Fitur yang dipilih")
    fn, fi = META.get("selected_feature_names", []), META.get("selected_feature_indices", [])
    if fn:
        table(pd.DataFrame({"Indeks asli": fi if len(fi) == len(fn) else range(len(fn)), "Fitur": [fdisp(ds, f) for f in fn]}), height=260)
    with st.expander("Metadata & konfigurasi run (JSON)"):
        st.json({k: v for k, v in META.items() if k not in ("best_mask", "micc_selected_indices", "selected_feature_indices", "initialization")})
    files = sorted(RDIR.glob("*.csv*")) if RDIR.exists() else []
    if files:
        name = st.selectbox("Log mentah", [p.name for p in files], key="raw_log")
        raw = rd(RDIR / name)
        table(raw.head(300), height=260)
        st.download_button("Unduh log CSV", data=(RDIR / name).read_bytes(), file_name=name, mime="text/csv")


def process_flow():
    """Alur algoritma terpilih dengan parameter nyata dari konfigurasi run."""
    alg, cfg = SEL["alg"], (META.get("config", {}) or {})
    g = lambda key: pfmt(cfg[key]) if key in cfg else "?"
    if alg == "SA":
        steps = [("Solusi awal", "Satu deretan bit: acak (Direct) atau hasil inisialisasi MICC."),
                 ("Bentuk tetangga", "Satu bit dibalik, sehingga satu fitur ditambah atau dikeluarkan."),
                 ("Hitung Δ fitness", "Fitness tetangga dikurangi fitness solusi saat ini."),
                 ("Terima atau tolak", "Δ ≤ 0 selalu diterima; jika Δ > 0 diterima dengan peluang exp(−Δ/T)."),
                 (f"Dinginkan suhu", f"T ← α·T dengan T₀ = {g('T0')} dan α = {g('cooling')}."),
                 ("Berhenti", f"Setelah {g('iters')} iterasi atau T ≤ {g('Tf')}.")]
        col = ALG_COLOR["SA"]
    else:
        steps = [("Populasi awal", f"{g('pop')} kromosom: acak (Direct) atau dari wakil cluster (MICC + Clustering)."),
                 ("Evaluasi", "Tiap kromosom dinilai dengan fitness KNN pada validation."),
                 ("Elitisme", "Dua individu terbaik disalin utuh ke generasi berikutnya."),
                 ("Seleksi turnamen", "Tiga kandidat acak; fitness terkecil menjadi induk."),
                 ("Crossover", f"Uniform crossover dengan peluang pc = {g('pc')} (mode {g('probability_mode')})."),
                 ("Mutasi", f"Bit-flip per gen dengan peluang pm = {g('pm')}.")]
        col = ALG_COLOR["GA"]
        if alg == "Hybrid_GA_SA":
            steps.append(("SA lokal", f"SA (T₀ = {g('T0')}, α = {g('cooling')}, {g('sa_iters')} iterasi) pada offspring terbaik; hasilnya menggantikan offspring bila lebih baik."))
            col = ALG_COLOR["Hybrid_GA_SA"]
        steps.append(("Generasi baru", f"Diulang sampai {g('gens')} generasi atau berhenti lebih awal."))
    flow(steps, color=col)


def render_trace():
    pagehead("Proses seleksi fitur", "Ikuti pencarian langkah demi langkah dari hasil running: kromosom yang berubah, crossover, mutasi, dan tetangga pada SA.")
    activate(DS, True)
    note(f"Proses di bawah berasal dari satu run nyata (seed {SEL['seed']}) pada kombinasi yang Anda pilih. "
         f"Hasil akhir di halaman Ringkasan dan Bandingkan adalah rata-rata {SEL['n_seeds']} seed dengan parameter yang sama.",
         color=ALG_COLOR.get(SEL["alg"], GA_C), title="Dari mana data ini?")
    render_runbar()
    section("Alur algoritma", "Langkah yang dijalankan pada kombinasi ini, dengan parameternya.")
    process_flow()
    names = position_names(META, SEL["ds"])
    alg = SEL["alg"]
    if alg == "SA":
        views = {"Proses SA": trace_sa, "Kurva & metrik": trace_curve}
    elif alg == "Hybrid_GA_SA":
        views = {"Proses GA per generasi": trace_ga, "Proses SA lokal": trace_sa, "Kurva & metrik": trace_curve}
    else:
        views = {"Proses GA per generasi": trace_ga, "Kurva & metrik": trace_curve}
    if META.get("log_level") == "summary":
        views = {"Kurva & metrik": trace_curve}
        note("Log proses lengkap tidak tersedia untuk run ini; hanya kurva dan metrik.", color=MUTED, title="Run ringkas")
    v = st.radio("Tampilan", list(views), horizontal=True, key=f"trace_view|{alg}", label_visibility="collapsed")
    if not RDIR.exists():
        st.warning(f"Folder log run tidak ditemukan: {RDIR}")
        return
    views[v](names)


# ═════════════════════════════════════════════════════════════════════════════
# 12. HALAMAN: BANDINGKAN
# ═════════════════════════════════════════════════════════════════════════════
def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def rows_for(scen, alg, cfg, k, seeds=None):
    m = SUMM[(SUMM.dataset == SEL["ds"]) & (SUMM.scenario == scen) & (SUMM.algorithm == alg) &
             (SUMM.config_id == cfg) & (SUMM.k == k)]
    return m if seeds is None else m[m.seed.isin(seeds)]


def sel_box(label, opts, default, key, f=str):
    opts = list(opts)
    i = opts.index(default) if default in opts else 0
    return st.selectbox(label, opts, index=i, format_func=f, key=f"cmp_{key}|{SEL['ds']}")


def build_series(mode):
    """Kembalikan daftar seri; tiap seri = satu kombinasi (skenario, algoritma, konfigurasi, k) dengan 1 atau banyak seed."""
    ds, crit, asc = SEL["ds"], SEL["crit"], SEL["asc"]
    S = SUMM[SUMM.dataset == ds]
    G = GROUPS[GROUPS.dataset == ds]
    scen_opts = sorted(S.scenario.unique())
    series = []

    def add(label, scen, alg, cfg, k, seeds, color):
        r = rows_for(scen, alg, cfg, k, seeds)
        if not r.empty:
            series.append(dict(label=label, scenario=scen, algorithm=alg, config_id=cfg, k=int(k), rows=r, color=color))

    if mode == "Bebas (pilih run sendiri)":
        S2 = S.assign(lab=S.experiment_id)
        pool = list(order_best(S2, crit, asc)["experiment_id"])
        default = [str(ROW["experiment_id"])]
        ids = st.multiselect("Pilih run (maks. 10)", pool, default=default, key=f"cmp_free|{ds}")[:10]
        for i, eid in enumerate(ids):
            r = S[S.experiment_id == eid]
            x = r.iloc[0]
            add(f"{ALG_SHORT[x.algorithm]} {x.config_id} k{x.k} s{x.seed} [{'MICC' if x.scenario != 'direct' else 'direct'}]",
                x.scenario, x.algorithm, x.config_id, x.k, [int(x.seed)], PALETTE[i % len(PALETTE)])
        return series

    c = st.columns(3)

    def seeds_arg():
        return None   # selalu rata-rata semua seed

    if mode == "Algoritma":
        with c[0]:
            scen = sel_box("Skenario", scen_opts, SEL["scen"], "scen", lambda s: SCEN_NAME.get(s, s))
        with c[1]:
            ks = sorted(S[S.scenario == scen].k.unique())
            k = sel_box("Nilai k", ks, SEL["k"], "k", lambda v: f"k = {v}")
        algs = [a for a in ALG_KEYS if not G[(G.algorithm == a) & (G.scenario == scen) & (G.k == k)].empty]
        use = st.multiselect("Algoritma", algs, default=algs, format_func=lambda a: ALG_NAME[a], key=f"cmp_algs|{ds}|{scen}|{k}")
        cc = st.columns(max(len(use), 1))
        for col, a in zip(cc, use):
            Ga = G[(G.algorithm == a) & (G.scenario == scen) & (G.k == k)]
            with col:
                cfg = pick(st, f"Konfigurasi {ALG_SHORT[a]}", sorted(Ga.config_id.unique()), best_row(Ga, crit, asc)["config_id"],
                           f"cmpcfg|{ds}|{scen}|{k}|{a}|{crit}")
            add(f"{ALG_SHORT[a]} · {cfg}", scen, a, cfg, k, seeds_arg(), ALG_COLOR[a])
    elif mode == "Skenario":
        scens = st.multiselect("Skenario", scen_opts, default=scen_opts, format_func=lambda s: SCEN_NAME.get(s, s), key=f"cmp_scens|{ds}")
        st.caption(f"Faktor lain tetap: {ALG_SHORT[SEL['alg']]} · {SEL['cfg']} · k = {SEL['k']} (kombinasi terbaik pada dataset ini).")
        for i, s in enumerate(scens):
            add(SCEN_NAME.get(s, s), s, SEL["alg"], SEL["cfg"], SEL["k"], seeds_arg(), ["#677282", "#C0407E", "#1E8E5A"][i % 3])
    elif mode == "Konfigurasi":
        with c[0]:
            alg = sel_box("Algoritma", [a for a in ALG_KEYS if a in set(S.algorithm)], SEL["alg"], "alg", lambda a: ALG_NAME[a])
        with c[1]:
            scen = sel_box("Skenario", scen_opts, SEL["scen"], "scen2", lambda s: SCEN_NAME.get(s, s))
        Ga = G[(G.algorithm == alg) & (G.scenario == scen)]
        k = sel_box("Nilai k", sorted(Ga.k.unique()), SEL["k"], "k2", lambda v: f"k = {v}")
        Gk = Ga[Ga.k == k]
        cfgs = list(order_best(Gk, crit, asc)["config_id"])
        use = st.multiselect("Konfigurasi (maks. 8)", cfgs, default=cfgs[:4], format_func=cfg_label, key=f"cmp_cfgs|{ds}|{alg}|{scen}|{k}|{crit}")[:8]
        for i, cfg in enumerate(use):
            add(cfg, scen, alg, cfg, k, seeds_arg(), PALETTE[i % len(PALETTE)])
    elif mode == "Nilai k":
        with c[0]:
            alg = sel_box("Algoritma", [a for a in ALG_KEYS if a in set(S.algorithm)], SEL["alg"], "alg3", lambda a: ALG_NAME[a])
        with c[1]:
            scen = sel_box("Skenario", scen_opts, SEL["scen"], "scen3", lambda s: SCEN_NAME.get(s, s))
        Ga = S[(S.algorithm == alg) & (S.scenario == scen)]
        cfg = sel_box("Konfigurasi", sorted(Ga.config_id.unique()), SEL["cfg"], "cfg3")
        ks = sorted(Ga[Ga.config_id == cfg].k.unique())
        use = st.multiselect("Nilai k", ks, default=ks, format_func=lambda v: f"k = {v}", key=f"cmp_ks|{ds}|{alg}|{scen}|{cfg}")
        for i, kk in enumerate(use):
            add(f"k = {kk}", scen, alg, cfg, kk, seeds_arg(), PALETTE[i % len(PALETTE)])
    elif mode == "Seed":
        seeds = sorted(rows_for(SEL["scen"], SEL["alg"], SEL["cfg"], SEL["k"]).seed.unique())
        use = st.multiselect("Seed", seeds, default=seeds, format_func=lambda v: f"seed {v}", key=f"cmp_seeds|{ds}|{SEL['cfg']}|{SEL['k']}")
        st.caption(f"Faktor lain tetap: {ALG_SHORT[SEL['alg']]} · {SEL['cfg']} · k = {SEL['k']} · {SCEN_NAME.get(SEL['scen'])}.")
        for i, sd in enumerate(use):
            add(f"seed {sd}", SEL["scen"], SEL["alg"], SEL["cfg"], SEL["k"], [int(sd)], PALETTE[i % len(PALETTE)])
    return series


def series_summary(series):
    rows = []
    for s in series:
        r = s["rows"]
        d = {"Seri": s["label"], "Algoritma": ALG_SHORT[s["algorithm"]], "Skenario": s["scenario"], "Konfigurasi": s["config_id"],
             "k": s["k"], "Run": len(r)}
        for c in ["fitness_validation", "accuracy", "precision_macro", "recall_macro", "f1_macro", "n_selected", "feature_reduction_pct", "runtime_seconds"]:
            d[c] = r[c].mean()
            d[c + "_sd"] = r[c].std(ddof=0) if len(r) > 1 else 0.0
        rows.append(d)
    return pd.DataFrame(rows)


def convergence_figure(series, xmode):
    fig = go.Figure()
    curves = []
    for s in series:
        trs = [trajectory(r) for _, r in s["rows"].iterrows()]
        trs = [t for t in trs if not t.empty]
        curves.append(trs)
    allx = []
    for trs in curves:
        for t in trs:
            allx.append(t["evals"].to_numpy() if xmode == "evals" else t["step"].to_numpy())
    if not allx:
        return None
    if xmode == "pct":
        grid = np.linspace(0, 100, 101)
    elif xmode == "evals":
        grid = np.linspace(min(a.min() for a in allx), max(a.max() for a in allx), 300)
    else:
        grid = np.arange(min(a.min() for a in allx), max(a.max() for a in allx) + 1)
    for s, trs in zip(series, curves):
        if not trs:
            continue
        ys = []
        for t in trs:
            if xmode == "pct":
                st_ = t["step"].to_numpy(float)
                x = 100 * (st_ - st_.min()) / max(st_.max() - st_.min(), 1)
            elif xmode == "evals":
                x = t["evals"].to_numpy(float)
            else:
                x = t["step"].to_numpy(float)
            ys.append(stepwise(x, t["fitness"].to_numpy(), grid))
        Y = np.vstack(ys)
        mu, sd = Y.mean(0), Y.std(0)
        if len(ys) > 1:
            fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[mu + sd, (mu - sd)[::-1]], fill="toself", hoverinfo="skip",
                                     fillcolor=rgba(s["color"], .15), line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=grid, y=mu, mode="lines", name=s["label"], line=dict(color=s["color"], width=3)))
    fig.update_xaxes(title={"step": "Iterasi / generasi (apa adanya)", "pct": "Progres run (%)",
                            "evals": "Evaluasi fitness KNN (estimasi)"}[xmode])
    fig.update_yaxes(title="Fitness validasi terbaik (↓ lebih baik)")
    return style_fig(fig, 420, "Konvergensi — rata-rata ± SD antar seed" if any(len(t) > 1 for t in curves) else "Konvergensi")


def overlap_figures(series):
    reps = []
    for s in series:
        r = best_row(s["rows"], "fitness_validation", True)
        m = rj(run_dir(r) / "metadata.json")
        reps.append((s, set(int(i) for i in m.get("selected_feature_indices", [])),
                     dict(zip([int(i) for i in m.get("selected_feature_indices", [])], m.get("selected_feature_names", [])))))
    if not reps or all(not x[1] for x in reps):
        return None, None
    freq = pd.Series([i for _, ids, _ in reps for i in ids]).value_counts()
    top = list(freq.head(60).index)
    namemap = {}
    for _, _, nm in reps:
        namemap.update(nm)
    labels = [s["label"] for s, _, _ in reps]
    z = np.array([[1 if i in ids else 0 for i in top] for _, ids, _ in reps])
    f1 = go.Figure(go.Heatmap(z=z, x=[str(namemap.get(i, i)) for i in top], y=labels, colorscale=BIT_SCALE, showscale=False, xgap=1, ygap=2))
    f1.update_yaxes(autorange="reversed")
    f1.update_xaxes(tickangle=-60)
    style_fig(f1, max(260, 40 * len(labels) + 170), f"Fitur terpilih (maks. 60 fitur tersering muncul dari {len(freq)} fitur berbeda)", legend=False)
    n = len(reps)
    J = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            u = reps[a][1] | reps[b][1]
            J[a, b] = len(reps[a][1] & reps[b][1]) / len(u) if u else 0
    f2 = go.Figure(go.Heatmap(z=J, x=labels, y=labels, zmin=0, zmax=1, colorscale="Blues", text=np.round(J, 2), texttemplate="%{text}", showscale=False))
    f2.update_yaxes(autorange="reversed")
    style_fig(f2, max(260, 50 * n + 130), "Kemiripan subset fitur (Jaccard)", legend=False)
    return f1, f2


def render_compare():
    pagehead("Bandingkan hasil", "Pilih faktor yang ingin dibandingkan; faktor lain dikunci supaya perbandingan adil. "
             "Setiap seri adalah rata-rata semua seed, dan semua grafik memakai seri dan warna yang sama.")
    modes = ["Algoritma", "Skenario", "Konfigurasi", "Nilai k"]
    mode = st.radio("Yang dibandingkan", modes, horizontal=True, key="cmp_mode")
    series = build_series(mode)
    if len(series) == 0:
        st.info("Belum ada seri yang dipilih / tidak ada hasil untuk kombinasi ini.")
        return
    if len(series) == 1:
        st.caption("Baru satu seri — tambahkan seri lain agar bisa dibandingkan.")
    T = series_summary(series)
    crit, asc = SEL["crit"], SEL["asc"]
    winner = T.sort_values(crit, ascending=asc).iloc[0]
    kpis([("Seri dibandingkan", len(T), f"{int(T['Run'].sum())} run"),
          (f"Terbaik · {METRIC_LABEL[crit]}", winner["Seri"], f"{fmt(winner[crit], 4)}"),
          ("F1-Macro tertinggi", T.sort_values("f1_macro", ascending=False).iloc[0]["Seri"], fmt(T["f1_macro"].max(), 4)),
          ("Fitur paling sedikit", T.sort_values("n_selected").iloc[0]["Seri"], fmt(T["n_selected"].min(), 1)),
          ("Tercepat", T.sort_values("runtime_seconds").iloc[0]["Seri"], f"{fmt(T['runtime_seconds'].min(), 1)} s")])

    t1, t2, t3, t4 = st.tabs(["Konvergensi", "Metrik & trade-off", "Antar seed", "Subset fitur"])
    with t1:
        xl = st.radio("Sumbu-x", ["Iterasi / generasi", "Progres (%)", "Evaluasi fitness (estimasi)"], horizontal=True, key="cmp_x")
        xmode = {"Iterasi / generasi": "step", "Progres (%)": "pct", "Evaluasi fitness (estimasi)": "evals"}[xl]
        fig = convergence_figure(series, xmode)
        if fig is None:
            st.info("Log konvergensi (best.csv / sa_steps.csv) tidak ditemukan.")
        else:
            plot(fig)
        st.caption({"step": "GA/Hybrid dihitung per generasi, SA per iterasi — satuannya berbeda, jadi sumbu ini kurang adil lintas algoritma.",
                    "pct": "Setiap run dinormalkan ke 0–100% panjangnya sendiri; berguna untuk membandingkan bentuk kurva.",
                    "evals": "Jumlah pemanggilan KNN diperkirakan dari parameter (populasi, generasi, iterasi SA, inisialisasi). "
                             "Ini sumbu paling adil untuk membandingkan GA, SA, dan Hybrid pada anggaran komputasi yang sama."}[xmode])
    with t2:
        metrics = st.multiselect("Metrik uji", ["accuracy", "precision_macro", "recall_macro", "f1_macro"],
                                 default=["accuracy", "precision_macro", "recall_macro", "f1_macro"], format_func=lambda m: METRIC_LABEL[m], key="cmp_met")
        fig = go.Figure()
        for _, r in T.iterrows():
            col = next(s["color"] for s in series if s["label"] == r["Seri"])
            fig.add_trace(go.Bar(x=[METRIC_LABEL[m] for m in metrics], y=[r[m] for m in metrics], name=r["Seri"], marker_color=col,
                                 error_y=dict(type="data", array=[r[m + "_sd"] for m in metrics], thickness=1.2)))
        fig.update_layout(barmode="group")
        lo = min([T[m].min() for m in metrics] or [0])
        fig.update_yaxes(title="Nilai (rata-rata ± SD)", range=[max(0, lo - 0.08), 1.0])
        style_fig(fig, 380, "Metrik test per seri (sumbu-y dipotong agar selisih kecil terlihat)")
        plot(fig)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            for s in series:
                r = s["rows"]
                fig.add_trace(go.Scatter(x=r["n_selected"], y=r["f1_macro"], mode="markers", name=s["label"], showlegend=False,
                                         marker=dict(size=8, color=rgba(s["color"], .35)), hovertext=r["experiment_id"]))
                fig.add_trace(go.Scatter(x=[r["n_selected"].mean()], y=[r["f1_macro"].mean()], mode="markers+text", name=s["label"],
                                         text=[s["label"]], textposition="top center",
                                         marker=dict(size=16, color=s["color"], line=dict(width=2, color="white"))))
            fig.update_xaxes(title="Jumlah fitur terpilih")
            fig.update_yaxes(title="F1-Macro test")
            style_fig(fig, 380, "Trade-off: fitur vs F1 (titik besar = rata-rata)", legend=False)
            plot(fig)
        with c2:
            fig = make_subplots(rows=1, cols=2, subplot_titles=("Reduksi fitur (%)", "Waktu komputasi (detik)"))
            for _, r in T.iterrows():
                col = next(s["color"] for s in series if s["label"] == r["Seri"])
                fig.add_trace(go.Bar(x=[r["Seri"]], y=[r["feature_reduction_pct"]], marker_color=col, showlegend=False), row=1, col=1)
                fig.add_trace(go.Bar(x=[r["Seri"]], y=[r["runtime_seconds"]], marker_color=col, showlegend=False), row=1, col=2)
            style_fig(fig, 380, legend=False)
            plot(fig)
        out = T.copy()
        show = out[["Seri", "Algoritma", "Skenario", "Konfigurasi", "k", "Run"]].copy()
        for c, lab in [("fitness_validation", "Fitness val."), ("accuracy", "Akurasi"), ("precision_macro", "Presisi"), ("recall_macro", "Recall"),
                       ("f1_macro", "F1-Macro"), ("n_selected", "Fitur"), ("feature_reduction_pct", "Reduksi %"), ("runtime_seconds", "Waktu (s)")]:
            show[lab] = [f"{a:.4f} ± {b:.4f}" if c not in ("n_selected", "feature_reduction_pct", "runtime_seconds") else f"{a:.1f} ± {b:.1f}"
                         for a, b in zip(out[c], out[c + "_sd"])]
        show.insert(0, "Peringkat", out[crit].rank(ascending=asc, method="min").astype(int))
        table(show.sort_values("Peringkat"))
        st.download_button("Unduh tabel perbandingan (CSV)", data=show.to_csv(index=False).encode("utf-8"), file_name="perbandingan.csv", mime="text/csv")
    with t3:
        m = st.selectbox("Metrik", ["f1_macro", "accuracy", "fitness_validation", "n_selected"], format_func=lambda x: METRIC_LABEL[x], key="cmp_box")
        fig = go.Figure()
        for s in series:
            fig.add_trace(go.Box(y=s["rows"][m], name=s["label"], marker_color=s["color"], boxpoints="all", jitter=.4, pointpos=0, line=dict(width=2)))
        fig.update_yaxes(title=METRIC_LABEL[m])
        style_fig(fig, 400, f"Sebaran {METRIC_LABEL[m]} antar seed", legend=False)
        plot(fig)
        st.caption("Jika kotak dua seri saling tumpang-tindih, selisih rata-ratanya belum tentu berarti — variasi antar seed sama besar. "
                   "Setiap seri berisi semua seed.")
    with t4:
        f1, f2 = overlap_figures(series)
        if f1 is None:
            st.info("Metadata fitur terpilih tidak ditemukan.")
        else:
            plot(f1)
            plot(f2)
            st.caption("Untuk seri multi-seed dipakai run dengan fitness validasi terbaik sebagai wakil.")


# ═════════════════════════════════════════════════════════════════════════════
# 13. NAVIGASI UTAMA
# ═════════════════════════════════════════════════════════════════════════════
PAGES = {"Ringkasan": render_overview, "Data": render_eda, "Metode": render_methods,
         "KNN": render_knn, "Proses": render_trace, "Bandingkan": render_compare}
page, DS = render_appbar()
if page != "Proses":          # halaman Proses menampilkan pemilih eksperimen sendiri
    activate(DS, False)
    if page != "Ringkasan":
        render_runbar()
PAGES[page]()
if page != "Ringkasan":
    render_footer()
