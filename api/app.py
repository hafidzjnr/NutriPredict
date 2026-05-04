from flask import Flask, jsonify
from flask_cors import CORS
from routes.prediction import prediction_bp
from routes.balita import balita_bp
import pymysql

app = Flask(__name__)
CORS(app)

app.register_blueprint(prediction_bp, url_prefix="/api")
app.register_blueprint(balita_bp, url_prefix="/api")

DB_CONFIG = {
    'host': '127.0.0.1',
    'user': 'root',
    'password': '',
    'database': 'nutripredict_db',
    'charset': 'utf8mb4',
    'port': 3307,
}

def get_db():
    return pymysql.connect(
        **DB_CONFIG,
        cursorclass=pymysql.cursors.DictCursor
        )
    
app.config['get_db'] = get_db

@app.route("/")
def index():
    return jsonify({
        "aplikasi": "NutriPredict API",
        "versi": "2.0.0",
        "dataset": "MySQL (Laragon)",
        "endpoint": {
            "POST /api/predict"         : "Prediksi risiko berdasarkan jumlah balita",
            "GET  /api/puskesmas"        : "Daftar semua Puskesmas beserta data risiko",
            "GET  /api/puskesmas/<nama>" : "Detail prediksi per Puskesmas",
            "GET  /api/health"           : "Cek status API",
        }
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
