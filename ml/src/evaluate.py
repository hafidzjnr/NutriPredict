import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report, mean_absolute_error, r2_score
)
from preprocessing import load_data, create_features, prepare_xy, RISK_LABEL_DECODE

MODEL_DIR = "../models/"


def evaluate(csv_path: str):
    clf   = joblib.load(f"{MODEL_DIR}nutripredict_classifier.pkl")
    reg   = joblib.load(f"{MODEL_DIR}nutripredict_regressor.pkl")
    scaler = joblib.load(f"{MODEL_DIR}scaler.pkl")

    df = create_features(load_data(csv_path))
    X, y_class, y_reg = prepare_xy(df)
    X_scaled = scaler.transform(X)

    # Evaluasi Klasifikasi
    y_pred_class = clf.predict(X_scaled)
    labels = [RISK_LABEL_DECODE[i] for i in sorted(RISK_LABEL_DECODE.keys())]

    print("=" * 55)
    print("  Evaluasi Klasifikasi Level Risiko")
    print("=" * 55)
    print(classification_report(
        y_class, y_pred_class,
        target_names=labels, zero_division=0
    ))

    # Evaluasi Regresi
    y_pred_reg = reg.predict(X_scaled)
    mae = mean_absolute_error(y_reg, y_pred_reg)
    r2  = r2_score(y_reg, y_pred_reg)

    print("=" * 55)
    print("  Evaluasi Regresi Prevalensi")
    print("=" * 55)
    print(f"  MAE : {mae:.4f}%")
    print(f"  R²  : {r2:.4f}")

    # Detail per Puskesmas
    df["pred_prevalensi"] = y_pred_reg.round(2)
    df["pred_level"] = [RISK_LABEL_DECODE[p] for p in y_pred_class]
    print("\n  Detail Prediksi per Puskesmas:")
    print(df[["puskesmas", "prevalensi_persen", "pred_prevalensi",
              "level_risiko", "pred_level"]].to_string(index=False))


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else \
        "../data/raw/stts_gz_blt_stntng_brdsrkn_ndks_tb_mnrt_kcmtn_psksms_thn_2023.csv"
    evaluate(path)