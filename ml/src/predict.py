"""
predict.py — NutriPredict v3
=============================
Modul inference: menerima input dari API dan mengembalikan
hasil prediksi lengkap beserta rekomendasi tindakan.

Dua mode:
  1. predict_by_count(balita_diukur, balita_pendek, kabupaten)
  2. predict_by_puskesmas(nama_puskesmas)

Kelompok 1 · Informatika · Universitas Siliwangi · 2025
"""

import joblib
import numpy as np
import pandas as pd
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import (
    input_to_features, RISK_DECODE, MODEL_DIR
)

# ─── Path ───
CLF_PATH  = os.path.join(MODEL_DIR, 'nutripredict_classifier.pkl')
REG_PATH  = os.path.join(MODEL_DIR, 'nutripredict_regressor.pkl')
SCL_PATH  = os.path.join(MODEL_DIR, 'scaler.pkl')
REF_PATH  = os.path.join(MODEL_DIR, 'referensi_puskesmas.csv')
META_PATH = os.path.join(MODEL_DIR, 'model_metadata.json')

# ─── Cache ───
_clf  = None
_reg  = None
_scl  = None
_ref  = None
_meta = None


def _load():
    global _clf, _reg, _scl, _ref, _meta
    if _clf is None:
        _clf = joblib.load(CLF_PATH)
        _reg = joblib.load(REG_PATH)
        _scl = joblib.load(SCL_PATH)
        if os.path.exists(REF_PATH):
            _ref = pd.read_csv(REF_PATH)
        if os.path.exists(META_PATH):
            with open(META_PATH) as f:
                _meta = json.load(f)


# ─────────────────────────────────────────────
# REKOMENDASI PER LEVEL
# ─────────────────────────────────────────────
REKOMENDASI = {
    'Risiko Rendah': [
        'Pertahankan program pemantauan rutin bulanan di Posyandu.',
        'Lanjutkan edukasi gizi seimbang kepada orang tua balita.',
        'Pastikan cakupan imunisasi dasar lengkap di wilayah ini.',
        'Dokumentasikan data pertumbuhan balita secara konsisten.',
    ],
    'Risiko Sedang': [
        'Tingkatkan frekuensi kunjungan kader ke rumah tangga prioritas.',
        'Lakukan skrining antropometri lebih teliti (BB, TB, LILA).',
        'Berikan edukasi MPASI dan gizi 1000 HPK kepada ibu baduta.',
        'Identifikasi dan tangani faktor risiko lokal (sanitasi, ekonomi).',
        'Koordinasikan dengan Dinkes untuk intervensi gizi tambahan.',
    ],
    'Risiko Tinggi': [
        '⚠️ Lakukan sweeping balita stunting di seluruh wilayah kerja.',
        'Aktifkan program Pemberian Makanan Tambahan (PMT) segera.',
        'Libatkan ahli gizi untuk konsultasi kasus secara individual.',
        'Perkuat koordinasi lintas sektor (PKK, Dinsos, BKKBN).',
        'Laporkan dan eskalasi ke Dinas Kesehatan Kabupaten.',
        'Evaluasi dan perbaiki akses air bersih dan sanitasi.',
    ],
    'Risiko Kritis': [
        '🚨 Segera laporkan ke Dinas Kesehatan Kabupaten/Kota.',
        'Aktifkan Penanggulangan Gizi Buruk skala darurat.',
        'Kerjakan program intervensi multi-sektoral intensif.',
        'Rekrut dan mobilisasi kader tambahan untuk sweeping masif.',
        'Audit seluruh program gizi yang berjalan di wilayah ini.',
        'Pertimbangkan penetapan wilayah sebagai kawasan prioritas stunting nasional.',
    ],
}


# ─────────────────────────────────────────────
# PREDIKSI UTAMA
# ─────────────────────────────────────────────

def predict_by_count(
    balita_diukur: int,
    balita_pendek: int,
    nama_puskesmas: str = 'Tidak Diketahui',
    kabupaten: str = 'KABUPATEN KUNINGAN'
) -> dict:
    """
    Prediksi level risiko stunting dari jumlah balita diukur & pendek.

    Args:
        balita_diukur  : jumlah balita yang diukur tinggi badan
        balita_pendek  : jumlah balita yang terdeteksi pendek (stunting)
        nama_puskesmas : nama Puskesmas (untuk output, opsional)
        kabupaten      : nama kabupaten untuk lookup fitur konteks

    Returns:
        dict hasil prediksi lengkap
    """
    _load()

    # Validasi
    if balita_diukur <= 0:
        return {'error': 'Jumlah balita diukur harus lebih dari 0.'}
    if balita_pendek < 0:
        return {'error': 'Jumlah balita pendek tidak boleh negatif.'}
    if balita_pendek > balita_diukur:
        return {'error': 'Jumlah balita pendek tidak boleh melebihi balita diukur.'}

    # Hitung prevalensi aktual
    prevalensi = (balita_pendek / balita_diukur) * 100

    # Buat fitur
    try:
        X_df = input_to_features(balita_diukur, balita_pendek, kabupaten)
    except ValueError as e:
        return {'error': str(e)}

    X_scaled = _scl.transform(X_df)

    # Prediksi
    label_idx   = int(_clf.predict(X_scaled)[0])
    probabilities = _clf.predict_proba(X_scaled)[0]
    pred_prev   = float(_reg.predict(X_scaled)[0])
    pred_prev   = max(0, round(pred_prev, 2))

    level       = RISK_DECODE[label_idx]
    kepercayaan = float(probabilities[label_idx])

    proba_dict = {
        RISK_DECODE[i]: round(float(p), 4)
        for i, p in enumerate(probabilities)
    }

    # Info model
    model_info = _meta or {}

    return {
        'puskesmas':                   nama_puskesmas,
        'balita_diukur':               balita_diukur,
        'balita_pendek':               balita_pendek,
        'prevalensi_aktual_persen':    round(prevalensi, 2),
        'prevalensi_prediksi_persen':  pred_prev,
        'level_risiko':                level,
        'tingkat_kepercayaan':         round(kepercayaan, 4),
        'probabilitas':                proba_dict,
        'rekomendasi_tindakan':        REKOMENDASI[level],
        'model_versi':                 model_info.get('versi', 'v3'),
        'model_f1_score':              model_info.get('f1_weighted', '—'),
        'catatan': (
            'Hasil prediksi ini dihasilkan oleh model NutriPredict v3 '
            'yang dilatih dari 3 sumber data: Stunting Puskesmas Kab. Kuningan 2023, '
            'Gizi Buruk Puskesmas Kota Tasikmalaya 2021–2024, dan '
            'Data Gizi Buruk Kabupaten Jawa Barat 2019–2024. '
            'Gunakan sebagai alat bantu, bukan pengganti analisis klinis.'
        ),
        'error': None,
    }


def predict_by_puskesmas(nama_puskesmas: str) -> dict:
    """
    Lookup prediksi berdasarkan nama Puskesmas dari tabel referensi.
    """
    _load()
    if _ref is None:
        return {'error': 'Tabel referensi tidak ditemukan. Jalankan train.py terlebih dahulu.'}

    row = _ref[_ref['nama_puskesmas'].str.lower() == nama_puskesmas.strip().lower()]
    if row.empty:
        row = _ref[_ref['nama_puskesmas'].str.lower().str.contains(
            nama_puskesmas.strip().lower(), na=False
        )]
    if row.empty:
        return {
            'error': f"Puskesmas '{nama_puskesmas}' tidak ditemukan.",
            'puskesmas_tersedia': _ref['nama_puskesmas'].tolist()
        }

    r = row.iloc[0]
    return predict_by_count(
        balita_diukur  = int(r['balita_diukur']),
        balita_pendek  = int(r['balita_pendek']),
        nama_puskesmas = r['nama_puskesmas'],
    )


def get_all_puskesmas() -> list:
    """Mengembalikan semua data referensi Puskesmas."""
    _load()
    if _ref is None:
        return []
    return _ref.to_dict(orient='records')


def get_model_info() -> dict:
    """Mengembalikan metadata model."""
    _load()
    return _meta or {}


# ─── Test manual ───
if __name__ == '__main__':
    import json as _json

    print('\n--- Test predict_by_count (Puskesmas Sangkali) ---')
    hasil = predict_by_count(
        balita_diukur  = 1800,
        balita_pendek  = 54,
        nama_puskesmas = 'Puskesmas Sangkali',
        kabupaten      = 'KOTA TASIKMALAYA'
    )
    print(_json.dumps(hasil, indent=2, ensure_ascii=False))

    print('\n--- Test predict_by_puskesmas (Nusaherang) ---')
    hasil2 = predict_by_puskesmas('Nusaherang')
    print(_json.dumps(hasil2, indent=2, ensure_ascii=False))

    print('\n--- Model Info ---')
    print(_json.dumps(get_model_info(), indent=2, ensure_ascii=False))
    
def predict_individual_status(data: dict) -> dict:
    """
    Prediksi status stunting untuk satu balita individu.
    """
    # 1. Ekstrak data dari payload
    try:
        tb = float(data.get("tinggi_badan", 0))
        bb = float(data.get("berat_badan", 0))
        jk = str(data.get("jenis_kelamin", ""))
        usia = int(data.get("usia_bulan", 0))
        status_asi = str(data.get("status_asi", ""))
        # ... ekstrak variabel lain sesuai kebutuhan model ...
    except ValueError:
        return {'error': 'Format angka untuk TB, BB, atau Usia tidak valid.'}

    # 2. Preprocessing (Ubah data menjadi format yang dimengerti model)
    # Contoh sederhana: Laki-laki = 1, Perempuan = 0
    jk_encoded = 1 if jk.lower() == 'laki-laki' else 0
    
    # PERHATIAN: Array fitur di bawah ini HARUS sama persis urutan dan jumlahnya 
    # dengan saat Anda melatih model individual yang baru.
    fitur_input = np.array([[usia, jk_encoded, tb, bb]]) 

    # 3. Load Model Individual (Anda harus membuat file .pkl baru)
    # individual_model = joblib.load('path/to/new_model.pkl')
    
    # 4. Prediksi (Simulasi)
    # hasil_prediksi = individual_model.predict(fitur_input)[0]
    
    # --- BLOCK SEMENTARA SEBELUM MODEL BARU SIAP ---
    # Karena Anda belum punya model baru, kita kembalikan data dummy agar API tidak error 422
    return {
        "nama_balita": data.get("nama_balita", "Tidak diketahui"),
        "status_gizi": "Beresiko Stunting", # Ganti dengan hasil_prediksi nanti
        "pesan": "Ini adalah hasil prediksi sementara. Model ML individu perlu di-training.",
        "rekomendasi_tindakan": [
            "Bawa balita ke posyandu terdekat",
            "Perbaiki asupan gizi"
        ]
    }