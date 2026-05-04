from flask import Blueprint, request, jsonify, current_app
import pymysql

balita_bp = Blueprint("balita", __name__)


def get_db():
    return current_app.config['get_db']()


# ── CREATE: Simpan data balita + prediksi ──
@balita_bp.route("/balita", methods=["POST"])
def tambah_balita():
    data = request.get_json()
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                INSERT INTO data_balita
                  (user_id, nama_balita, nama_ortu, tanggal_lahir,
                   usia_bulan, jenis_kelamin, berat_badan, tinggi_badan,
                   berat_lahir, status_asi, status_imunisasi,
                   pendidikan_ibu, tingkat_ekonomi, status_gizi,
                   riwayat_perokok, nama_puskesmas)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, (
                data.get('user_id', 1),
                data['nama_balita'], data['nama_ortu'],
                data['tanggal_lahir'], data.get('usia_bulan', 0),
                data['jenis_kelamin'], data['berat_badan'],
                data['tinggi_badan'], data.get('berat_lahir'),
                data.get('status_asi'), data.get('status_imunisasi'),
                data.get('pendidikan_ibu'), data.get('tingkat_ekonomi'),
                data.get('status_gizi'), data.get('riwayat_perokok'),
                data.get('nama_puskesmas')
            ))
            balita_id = cur.lastrowid
        conn.commit()
        return jsonify({"message": "Data berhasil disimpan", "id": balita_id}), 201
    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()


# ── READ: Ambil semua data balita ──
@balita_bp.route("/balita", methods=["GET"])
def get_all_balita():
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT b.*, p.level_risiko, p.skor, p.prevalensi,
                       p.source, p.model_versi, p.created_at AS tgl_prediksi
                FROM data_balita b
                LEFT JOIN prediksi p ON p.balita_id = b.id
                ORDER BY b.created_at DESC
            """)
            rows = cur.fetchall()
        return jsonify({"total": len(rows), "data": rows}), 200
    finally:
        conn.close()


# ── READ: Detail satu balita ──
@balita_bp.route("/balita/<int:id>", methods=["GET"])
def get_balita(id):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT b.*, p.level_risiko, p.skor, p.prevalensi,
                       p.probabilitas, p.rekomendasi, p.source
                FROM data_balita b
                LEFT JOIN prediksi p ON p.balita_id = b.id
                WHERE b.id = %s
            """, (id,))
            row = cur.fetchone()
        if not row:
            return jsonify({"error": "Data tidak ditemukan"}), 404
        return jsonify(row), 200
    finally:
        conn.close()


# ── UPDATE: Ubah data balita ──
@balita_bp.route("/balita/<int:id>", methods=["PUT"])
def update_balita(id):
    data = request.get_json()
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE data_balita SET
                  nama_balita=%s, nama_ortu=%s, tanggal_lahir=%s,
                  usia_bulan=%s, jenis_kelamin=%s, berat_badan=%s,
                  tinggi_badan=%s, berat_lahir=%s, status_asi=%s,
                  status_imunisasi=%s, pendidikan_ibu=%s,
                  tingkat_ekonomi=%s, status_gizi=%s,
                  riwayat_perokok=%s, nama_puskesmas=%s
                WHERE id=%s
            """, (
                data['nama_balita'], data['nama_ortu'],
                data['tanggal_lahir'], data.get('usia_bulan', 0),
                data['jenis_kelamin'], data['berat_badan'],
                data['tinggi_badan'], data.get('berat_lahir'),
                data.get('status_asi'), data.get('status_imunisasi'),
                data.get('pendidikan_ibu'), data.get('tingkat_ekonomi'),
                data.get('status_gizi'), data.get('riwayat_perokok'),
                data.get('nama_puskesmas'), id
            ))
        conn.commit()
        return jsonify({"message": "Data berhasil diperbarui"}), 200
    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()


# ── DELETE: Hapus data balita ──
@balita_bp.route("/balita/<int:id>", methods=["DELETE"])
def hapus_balita(id):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM data_balita WHERE id = %s", (id,))
        conn.commit()
        return jsonify({"message": "Data berhasil dihapus"}), 200
    except Exception as e:
        conn.rollback()
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()
