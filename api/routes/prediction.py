import sys, os
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../ml/src")
))

from flask import Blueprint, request, jsonify
from predict import predict_by_count, predict_by_puskesmas, get_all_puskesmas, get_model_info

prediction_bp = Blueprint("prediction", __name__)


# ─────────────────────────────────────────────
# POST /api/predict
# Prediksi risiko dengan input jumlah balita
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
@prediction_bp.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify({"error": "Content-Type harus application/json"}), 415

    data = request.get_json()
    if not data:
        return jsonify({"error": "Request body tidak boleh kosong."}), 400

    # Validasi field wajib berdasarkan payload frontend Anda
    # Sesuaikan list ini dengan apa yang paling penting untuk prediksi
    required_fields = ["tinggi_badan", "berat_badan", "jenis_kelamin", "usia_bulan"]
    for field in required_fields:
        if field not in data:
            return jsonify({"error": f"Field '{field}' wajib diisi."}), 422

    try:
        # Panggil fungsi prediksi baru yang khusus untuk individu
        from predict import predict_individual_status # Pastikan import ini ada di atas
        hasil = predict_individual_status(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 422

    if hasil.get("error"):
        return jsonify(hasil), 422

    return jsonify(hasil), 200


# ─────────────────────────────────────────────
# GET /api/puskesmas
# Semua Puskesmas beserta data risiko
# ─────────────────────────────────────────────
@prediction_bp.route("/puskesmas", methods=["GET"])
def list_puskesmas():
    data = get_all_puskesmas()
    return jsonify({
        "total": len(data),
        "sumber": "Dataset Stunting Kab. Kuningan, Jawa Barat 2023",
        "data": data
    }), 200


# ─────────────────────────────────────────────
# GET /api/puskesmas/<nama>
# Detail prediksi satu Puskesmas
# ─────────────────────────────────────────────
@prediction_bp.route("/puskesmas/<string:nama>", methods=["GET"])
def detail_puskesmas(nama: str):
    hasil = predict_by_puskesmas(nama)
    if hasil.get("error"):
        return jsonify(hasil), 404
    return jsonify(hasil), 200


# ─────────────────────────────────────────────
# GET /api/health
# ─────────────────────────────────────────────
@prediction_bp.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "NutriPredict ML API v2"}), 200