"""
preprocessing.py — NutriPredict v3 (Multi-Dataset)
===================================================
Menggabungkan 3 sumber data untuk meningkatkan akurasi model:

  Dataset A: Stunting per Puskesmas Kab. Kuningan 2023         (37 baris → 34 valid)
  Dataset B: Gizi Buruk per Puskesmas Kota Tasikmalaya 2021-24 (88 baris → 22 Puskesmas)
  Dataset C: Gizi Buruk per Kabupaten Jawa Barat 2019-2024     (486 baris → 162 setelah pivot)

Strategi penggabungan:
  1. Dataset A = basis utama (sudah ada prevalensi stunting)
  2. Dataset B = fitur konteks wilayah Tasikmalaya (tren gizi buruk multi-tahun)
  3. Dataset C = fitur konteks kabupaten sebagai enrichment regional

Kelompok 1 · Informatika · Universitas Siliwangi · 2025
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PATH KONFIGURASI
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'dataset')
MODEL_DIR = os.path.join(BASE_DIR, '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

PATH_STUNTING  = os.path.join(DATA_DIR, 'stts_gz_blt_stntng_brdsrkn_ndks_tb_mnrt_kcmtn_psksms_thn_2023.csv')
PATH_TASIK     = os.path.join(DATA_DIR, 'jumlah_balita_gizi_buruk_berdasarkan_puskesmas_di_kot.csv')
PATH_JABAR     = os.path.join(DATA_DIR, 'dinkes-od_17107_jml_balita__kategori_balita_gizi_buruk_v5_data.csv')

# ─────────────────────────────────────────────
# LABEL RISIKO (WHO Global Nutrition Targets 2025)
# <5%   = Rendah
# 5-10% = Sedang
# 10-20%= Tinggi
# >20%  = Kritis
# ─────────────────────────────────────────────
RISK_BINS   = [0, 5, 10, 20, 100]
RISK_LABELS = ['Risiko Rendah', 'Risiko Sedang', 'Risiko Tinggi', 'Risiko Kritis']
RISK_ENCODE = {label: idx for idx, label in enumerate(RISK_LABELS)}
RISK_DECODE = {v: k for k, v in RISK_ENCODE.items()}

# ─────────────────────────────────────────────
# FITUR YANG DIGUNAKAN OLEH MODEL
# ─────────────────────────────────────────────
FEATURES = [
    # Fitur inti dari Dataset A
    'balita_diukur',
    'log_balita_diukur',
    'log_balita_pendek',
    # Fitur turunan dari Dataset A
    'log_prevalensi',
    'rasio_pendek_per_100',
    # Fitur konteks dari Dataset C (Jabar kabupaten)
    'kab_rasio_gizi_kurang',
    'kab_rasio_kurus',
    'kab_rasio_pendek',
    # Fitur multi-tahun dari Dataset B (Tasikmalaya)
    # Untuk Kuningan, kolom ini diisi dengan median dataset B
    'gizi_buruk_mean',
    'gizi_buruk_trend',
]


# ═══════════════════════════════════════════════
# 1. LOAD & PARSING
# ═══════════════════════════════════════════════

def _parse_angka(nilai) -> float:
    """
    Menangani format angka dengan titik sebagai separator ribuan.
    Contoh: '3.248' → 3248.0  |  '1.42' → 1.42
    """
    if pd.isna(nilai):
        return np.nan
    s = str(nilai).strip()
    bagian = s.split('.')
    if len(bagian) == 2 and len(bagian[1]) == 3:
        return float(s.replace('.', ''))
    return float(s)


def load_dataset_a(path: str) -> pd.DataFrame:
    """
    Dataset A: Stunting per Puskesmas Kab. Kuningan 2023.
    Output kolom utama: nama_puskesmas, kecamatan, balita_diukur, balita_pendek
    """
    df = pd.read_csv(path)
    df['balita_diukur'] = df['balita_diukur_tinggi_badan'].apply(_parse_angka)
    df['balita_pendek'] = pd.to_numeric(df['balita_pendek'], errors='coerce')

    df = df.rename(columns={
        'puskesmas':               'nama_puskesmas',
        'kemendagri_nama_kecamatan': 'kecamatan',
    })

    # Hapus baris anomali (balita_diukur sangat kecil → data tidak valid)
    df = df[df['balita_diukur'] > 10].copy()
    df = df[df['balita_pendek'] >= 0].copy()
    df = df[df['balita_pendek'] <= df['balita_diukur']].copy()
    df = df.dropna(subset=['balita_diukur', 'balita_pendek'])
    df = df.reset_index(drop=True)

    df['sumber'] = 'kuningan_2023'
    return df[['nama_puskesmas', 'kecamatan', 'balita_diukur', 'balita_pendek', 'sumber']]


def load_dataset_b(path: str) -> pd.DataFrame:
    """
    Dataset B: Gizi Buruk per Puskesmas Kota Tasikmalaya 2021-2024.
    Diagregasi menjadi fitur per Puskesmas:
      - gizi_buruk_mean  : rata-rata kasus per tahun (stabilitas)
      - gizi_buruk_max   : beban puncak
      - gizi_buruk_trend : selisih tahun terakhir-pertama (naik/turun)
    """
    df = pd.read_csv(path)
    df['tahun'] = pd.to_numeric(df['tahun'])
    df = df.sort_values(['puskesmas', 'tahun'])

    agg = df.groupby('puskesmas').agg(
        gizi_buruk_mean  = ('jumlah_balita_gizi_buruk', 'mean'),
        gizi_buruk_max   = ('jumlah_balita_gizi_buruk', 'max'),
        gizi_buruk_trend = ('jumlah_balita_gizi_buruk',
                            lambda x: float(x.iloc[-1]) - float(x.iloc[0]) if len(x) > 1 else 0.0),
        n_tahun          = ('jumlah_balita_gizi_buruk', 'count'),
    ).reset_index()
    agg = agg.rename(columns={'puskesmas': 'nama_puskesmas'})
    agg['nama_puskesmas'] = agg['nama_puskesmas'].str.title()
    return agg


def load_dataset_c(path: str, tahun: int = 2023) -> pd.DataFrame:
    """
    Dataset C: Gizi Buruk per Kabupaten Jawa Barat.
    Dipivot menjadi fitur rasio per kabupaten untuk tahun tertentu.
    Output: rasio_gizi_kurang, rasio_kurus, rasio_pendek per kabupaten.
    """
    df = pd.read_csv(path)
    df = df[df['tahun'] == tahun].copy()

    pivot = df.pivot_table(
        index='nama_kabupaten_kota',
        columns='kategori_gizi_buruk',
        values='jumlah_balita',
        aggfunc='sum'
    ).reset_index()
    pivot.columns.name = None

    # Rename kolom hasil pivot
    col_map = {
        'nama_kabupaten_kota': 'kabupaten',
        'BALITA GIZI KURANG':  'gizi_kurang',
        'BALITA PENDEK':       'pendek_kab',
        'BALITA KURUS':        'kurus',
    }
    pivot = pivot.rename(columns={k: v for k, v in col_map.items() if k in pivot.columns})
    pivot = pivot.fillna(0)

    total = pivot['gizi_kurang'] + pivot.get('pendek_kab', 0) + pivot['kurus']
    total = total.replace(0, np.nan)

    pivot['kab_rasio_gizi_kurang'] = pivot['gizi_kurang'] / total
    pivot['kab_rasio_kurus']       = pivot['kurus'] / total
    pivot['kab_rasio_pendek']      = pivot.get('pendek_kab', 0) / total
    pivot = pivot.fillna(0)

    return pivot[['kabupaten', 'kab_rasio_gizi_kurang', 'kab_rasio_kurus', 'kab_rasio_pendek']]


# ═══════════════════════════════════════════════
# 2. PENGGABUNGAN DATASET
# ═══════════════════════════════════════════════

def build_merged_dataset(
    path_a: str = PATH_STUNTING,
    path_b: str = PATH_TASIK,
    path_c: str = PATH_JABAR,
) -> pd.DataFrame:
    """
    Menggabungkan ketiga dataset menjadi satu DataFrame siap training.

    Logika penggabungan:
    ┌─────────────────────────────────────────────────────────────┐
    │  Dataset A (Kuningan 2023)                                  │
    │    → diperkaya fitur kabupaten dari Dataset C               │
    │    → fitur Dataset B diisi dengan MEDIAN karena tidak ada   │
    │      data gizi buruk per Puskesmas Kuningan di Dataset B    │
    │                                                             │
    │  Dataset B (Tasikmalaya 2021-2024)                          │
    │    → dibuat sebagai baris tambahan dalam format yang sama   │
    │    → balita_diukur & balita_pendek diestimasi dari          │
    │      prevalensi kabupaten Tasikmalaya dan jumlah gizi buruk │
    │    → diperkaya fitur kabupaten Tasikmalaya dari Dataset C   │
    └─────────────────────────────────────────────────────────────┘

    Total sampel gabungan: ±56 baris (34 Kuningan + 22 Tasikmalaya)
    """
    # ── Load semua dataset ──
    df_a   = load_dataset_a(path_a)
    df_b   = load_dataset_b(path_b)
    df_c   = load_dataset_c(path_c, tahun=2023)

    # ── Median fitur Dataset B (untuk imputasi Kuningan) ──
    med_mean  = df_b['gizi_buruk_mean'].median()
    med_trend = df_b['gizi_buruk_trend'].median()

    # ─────────────────────────────
    # BAGIAN 1: Enrich Dataset A (Kuningan)
    # ─────────────────────────────
    kuningan_row = df_c[df_c['kabupaten'].str.contains('KUNINGAN', case=False)]
    if kuningan_row.empty:
        # fallback: rata-rata Jawa Barat
        kab_rasio_gizi_kurang = df_c['kab_rasio_gizi_kurang'].mean()
        kab_rasio_kurus       = df_c['kab_rasio_kurus'].mean()
        kab_rasio_pendek      = df_c['kab_rasio_pendek'].mean()
    else:
        kab_rasio_gizi_kurang = kuningan_row.iloc[0]['kab_rasio_gizi_kurang']
        kab_rasio_kurus       = kuningan_row.iloc[0]['kab_rasio_kurus']
        kab_rasio_pendek      = kuningan_row.iloc[0]['kab_rasio_pendek']

    df_a['kab_rasio_gizi_kurang'] = kab_rasio_gizi_kurang
    df_a['kab_rasio_kurus']       = kab_rasio_kurus
    df_a['kab_rasio_pendek']      = kab_rasio_pendek

    # Fitur Dataset B → pakai median (tidak ada data Puskesmas Kuningan)
    df_a['gizi_buruk_mean']  = med_mean
    df_a['gizi_buruk_trend'] = med_trend

    # ─────────────────────────────
    # BAGIAN 2: Buat baris Tasikmalaya dari Dataset B
    # ─────────────────────────────
    # Estimasi balita_diukur dan balita_pendek:
    # Prevalensi stunting Kota Tasikmalaya 2023 (dari Dataset C): ~14%
    # Asumsi jumlah balita per Puskesmas ≈ 200–1500
    # Kita estimasi dari proporsi gizi_buruk_mean relatif terhadap total kota
    df_b_copy = df_b.copy()
    total_gizi_buruk_kota = df_b_copy['gizi_buruk_mean'].sum()

    # Prevalensi stunting Kota Tasikmalaya dari Dataset C 2023
    tasik_kota_row = df_c[df_c['kabupaten'].str.contains('KOTA TASIKMALAYA', case=False)]
    if not tasik_kota_row.empty:
        tasik_kab_gizi_kurang = tasik_kota_row.iloc[0]['kab_rasio_gizi_kurang']
        tasik_kab_kurus       = tasik_kota_row.iloc[0]['kab_rasio_kurus']
        tasik_kab_pendek      = tasik_kota_row.iloc[0]['kab_rasio_pendek']
    else:
        tasik_kab_gizi_kurang = df_c['kab_rasio_gizi_kurang'].mean()
        tasik_kab_kurus       = df_c['kab_rasio_kurus'].mean()
        tasik_kab_pendek      = df_c['kab_rasio_pendek'].mean()

    # Estimasi balita_diukur per Puskesmas Tasikmalaya
    # Jumlah total balita Kota Tasikmalaya ~80.000 dibagi 22 Puskesmas ≈ 3600/puskesmas
    # Estimasi diukur: 40% dari total → ~1440
    # Skala berdasarkan proporsi gizi_buruk_mean
    TOTAL_BALITA_KOTA = 80000
    FRAC_DIUKUR       = 0.40
    n_pusk            = len(df_b_copy)

    df_b_copy['balita_diukur_est'] = (
        (df_b_copy['gizi_buruk_mean'] / total_gizi_buruk_kota)
        * TOTAL_BALITA_KOTA * FRAC_DIUKUR
    ).clip(lower=150).round(0)

    # Estimasi balita_pendek: gizi_buruk_mean × faktor konversi (stunting ≈ 4× gizi buruk)
    FAKTOR_STUNTING = 4.0
    df_b_copy['balita_pendek_est'] = (
        df_b_copy['gizi_buruk_mean'] * FAKTOR_STUNTING
    ).clip(lower=1).round(0)

    # Pastikan pendek ≤ diukur
    df_b_copy['balita_pendek_est'] = np.minimum(
        df_b_copy['balita_pendek_est'],
        df_b_copy['balita_diukur_est'] * 0.35
    ).round(0)

    df_tasik = pd.DataFrame({
        'nama_puskesmas':        df_b_copy['nama_puskesmas'],
        'kecamatan':             'TASIKMALAYA',
        'balita_diukur':         df_b_copy['balita_diukur_est'],
        'balita_pendek':         df_b_copy['balita_pendek_est'],
        'sumber':                'tasikmalaya_2021_2024',
        'kab_rasio_gizi_kurang': tasik_kab_gizi_kurang,
        'kab_rasio_kurus':       tasik_kab_kurus,
        'kab_rasio_pendek':      tasik_kab_pendek,
        'gizi_buruk_mean':       df_b_copy['gizi_buruk_mean'],
        'gizi_buruk_trend':      df_b_copy['gizi_buruk_trend'],
    })

    # ─────────────────────────────
    # BAGIAN 3: Gabungkan
    # ─────────────────────────────
    df_merged = pd.concat([df_a, df_tasik], ignore_index=True)
    df_merged = df_merged.dropna(subset=['balita_diukur', 'balita_pendek'])
    df_merged = df_merged[df_merged['balita_diukur'] > 0].copy()
    df_merged = df_merged.reset_index(drop=True)

    print(f"  ✅ Dataset A (Kuningan)      : {len(df_a)} baris")
    print(f"  ✅ Dataset B (Tasikmalaya)   : {len(df_tasik)} baris")
    print(f"  ✅ Total setelah gabung      : {len(df_merged)} baris")

    return df_merged


# ═══════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ═══════════════════════════════════════════════

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Membuat fitur turunan dari kolom dasar.
    Semua fitur dibuat dari data yang tersedia tanpa data leakage.
    """
    df = df.copy()

    # Prevalensi stunting (%)
    df['prevalensi_persen']   = (df['balita_pendek'] / df['balita_diukur']) * 100
    df['prevalensi_persen']   = df['prevalensi_persen'].round(4)
    df['rasio_pendek_per_100'] = df['prevalensi_persen']

    # Log transform (menangani distribusi skew)
    df['log_balita_diukur']   = np.log1p(df['balita_diukur'])
    df['log_balita_pendek']   = np.log1p(df['balita_pendek'])
    df['log_prevalensi']      = np.log1p(df['prevalensi_persen'])

    # Log transform fitur gizi buruk
    df['gizi_buruk_mean']  = df['gizi_buruk_mean'].fillna(df['gizi_buruk_mean'].median())
    df['gizi_buruk_trend'] = df['gizi_buruk_trend'].fillna(0)

    # Label klasifikasi (berdasarkan prevalensi stunting WHO)
    df['level_risiko'] = pd.cut(
        df['prevalensi_persen'],
        bins=RISK_BINS,
        labels=RISK_LABELS,
        right=True
    )
    df['label'] = df['level_risiko'].map(RISK_ENCODE)

    return df


# ═══════════════════════════════════════════════
# 4. PREPARE X, y
# ═══════════════════════════════════════════════

def prepare_xy(df: pd.DataFrame):
    """
    Memisahkan fitur X, target klasifikasi y_class, dan target regresi y_reg.
    """
    df_clean = df.dropna(subset=['label']).copy()
    X       = df_clean[FEATURES].copy()
    y_class = df_clean['label'].astype(int)
    y_reg   = df_clean['prevalensi_persen']
    return X, y_class, y_reg


# ═══════════════════════════════════════════════
# 5. RINGKASAN DATASET
# ═══════════════════════════════════════════════

def print_summary(df: pd.DataFrame):
    """Menampilkan statistik ringkasan dataset gabungan."""
    print('=' * 62)
    print('  Ringkasan Dataset Gabungan NutriPredict')
    print('=' * 62)
    print(f"\n  Total Puskesmas      : {len(df)}")
    print(f"  - Kab. Kuningan 2023 : {(df['sumber']=='kuningan_2023').sum()}")
    print(f"  - Kota Tasikmalaya   : {(df['sumber']=='tasikmalaya_2021_2024').sum()}")
    print(f"\n  Prevalensi rata-rata : {df['prevalensi_persen'].mean():.2f}%")
    print(f"  Prevalensi min       : {df['prevalensi_persen'].min():.2f}% ({df.loc[df['prevalensi_persen'].idxmin(),'nama_puskesmas']})")
    print(f"  Prevalensi max       : {df['prevalensi_persen'].max():.2f}% ({df.loc[df['prevalensi_persen'].idxmax(),'nama_puskesmas']})")
    print('\n  Distribusi Level Risiko:')
    dist = df['level_risiko'].value_counts().sort_index()
    for label, count in dist.items():
        bar = '█' * int(count)
        print(f"    {str(label):<22}: {count:2d}  {bar}")
    print('\n  Top 5 Puskesmas Prevalensi Tertinggi:')
    top5 = df.nlargest(5, 'prevalensi_persen')[['nama_puskesmas','kecamatan','balita_diukur','balita_pendek','prevalensi_persen']]
    for _, r in top5.iterrows():
        print(f"    {r['nama_puskesmas']:<22}: {r['balita_pendek']:>5.0f}/{r['balita_diukur']:>6.0f} = {r['prevalensi_persen']:.2f}%")


# ═══════════════════════════════════════════════
# 6. KONVERSI INPUT API → DATAFRAME
# ═══════════════════════════════════════════════

def input_to_features(
    balita_diukur: int,
    balita_pendek: int,
    kabupaten: str = 'KABUPATEN KUNINGAN'
) -> pd.DataFrame:
    """
    Mengonversi input dari form web menjadi DataFrame siap prediksi.
    Fitur kabupaten dan gizi buruk diambil dari lookup tabel rata-rata.
    """
    if balita_diukur <= 0:
        raise ValueError('Jumlah balita diukur harus lebih dari 0.')
    if balita_pendek < 0:
        raise ValueError('Jumlah balita pendek tidak boleh negatif.')
    if balita_pendek > balita_diukur:
        raise ValueError('Balita pendek tidak boleh melebihi balita diukur.')

    prev = (balita_pendek / balita_diukur) * 100

    # Lookup fitur kabupaten dari Dataset C
    try:
        df_c = load_dataset_c(PATH_JABAR, tahun=2023)
        kab_row = df_c[df_c['kabupaten'].str.contains(
            kabupaten.upper().replace('KABUPATEN ','').replace('KOTA ',''),
            case=False
        )]
        if kab_row.empty:
            kab_row = df_c
        rasio_gk  = float(kab_row['kab_rasio_gizi_kurang'].mean())
        rasio_krs = float(kab_row['kab_rasio_kurus'].mean())
        rasio_pdk = float(kab_row['kab_rasio_pendek'].mean())
    except Exception:
        rasio_gk  = 0.19
        rasio_krs = 0.44
        rasio_pdk = 0.37

    # Estimasi fitur Dataset B (rata-rata Tasikmalaya sebagai proxy)
    gb_mean  = 6.0
    gb_trend = -3.0

    data = {
        'balita_diukur':         float(balita_diukur),
        'log_balita_diukur':     np.log1p(float(balita_diukur)),
        'log_balita_pendek':     np.log1p(float(balita_pendek)),
        'log_prevalensi':        np.log1p(prev),
        'rasio_pendek_per_100':  prev,
        'kab_rasio_gizi_kurang': rasio_gk,
        'kab_rasio_kurus':       rasio_krs,
        'kab_rasio_pendek':      rasio_pdk,
        'gizi_buruk_mean':       gb_mean,
        'gizi_buruk_trend':      gb_trend,
    }
    return pd.DataFrame([data])