"""
train.py — NutriPredict v3 (Multi-Dataset + Hyperparameter Tuning)
==================================================================
Peningkatan akurasi melalui:
  1. Dataset lebih besar (56 baris vs 34 sebelumnya)
  2. Fitur lebih kaya (10 fitur vs 3 sebelumnya)
  3. Hyperparameter tuning via GridSearchCV
  4. Ensemble Voting untuk stabilitas
  5. LOOCV tetap dipakai (dataset kecil)

Kelompok 1 · Informatika · Universitas Siliwangi · 2025
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, GradientBoostingRegressor,
    VotingClassifier, VotingRegressor
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    LeaveOneOut, cross_val_score,
    cross_val_predict, GridSearchCV
)
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score,
    mean_absolute_error, r2_score
)
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocessing import (
    build_merged_dataset, create_features,
    prepare_xy, print_summary,
    RISK_DECODE, RISK_LABELS, MODEL_DIR,
    PATH_STUNTING, PATH_TASIK, PATH_JABAR
)

# ─────────────────────────────────────────────
# 1. LOAD & BUILD DATASET GABUNGAN
# ─────────────────────────────────────────────
print('\n' + '=' * 62)
print('  NutriPredict v3 — Pelatihan Model Multi-Dataset')
print('=' * 62)
print('\n📦 Menggabungkan 3 dataset...')

df_raw    = build_merged_dataset(PATH_STUNTING, PATH_TASIK, PATH_JABAR)
df        = create_features(df_raw)
print_summary(df)

X, y_class, y_reg = prepare_xy(df)
print(f'\n✅ Fitur X     : {X.shape[1]} fitur, {X.shape[0]} sampel')
print(f'   Fitur list : {list(X.columns)}')
print(f'   Label dist : {dict(y_class.value_counts().sort_index())}')


# ─────────────────────────────────────────────
# 2. SCALING
# ─────────────────────────────────────────────
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ─────────────────────────────────────────────
# 3. LOOCV — EVALUASI KANDIDAT CLASSIFIER
# ─────────────────────────────────────────────
loo = LeaveOneOut()

print('\n' + '=' * 62)
print('  Evaluasi Kandidat Classifier (LOOCV)')
print('=' * 62)

classifiers_base = {
    'RandomForest': RandomForestClassifier(
        n_estimators=300, max_depth=6,
        min_samples_split=2, class_weight='balanced',
        random_state=42, n_jobs=-1
    ),
    'GradientBoosting': GradientBoostingClassifier(
        n_estimators=200, max_depth=4,
        learning_rate=0.08, subsample=0.85,
        random_state=42
    ),
    'XGBoost': XGBClassifier(
        n_estimators=200, max_depth=4,
        learning_rate=0.08, subsample=0.85,
        colsample_bytree=0.8, min_child_weight=1,
        eval_metric='mlogloss', random_state=42, n_jobs=-1
    ),
    'SVM': SVC(
        kernel='rbf', C=10, gamma='scale',
        class_weight='balanced', probability=True, random_state=42
    ),
    'KNN': KNeighborsClassifier(n_neighbors=5, weights='distance'),
    'LogisticRegression': LogisticRegression(
        C=1.0, max_iter=1000, class_weight='balanced',
        random_state=42
    ),
}

clf_results = {}
for name, clf in classifiers_base.items():
    y_pred = cross_val_predict(clf, X_scaled, y_class, cv=loo)
    acc    = accuracy_score(y_class, y_pred)
    f1     = f1_score(y_class, y_pred, average='weighted', zero_division=0)
    clf_results[name] = {'accuracy': acc, 'f1': f1}
    status = '⭐' if f1 == max(r['f1'] for r in clf_results.values()) else '  '
    print(f'  {status} {name:<22}: Acc={acc:.4f}  F1={f1:.4f}')


# ─────────────────────────────────────────────
# 4. HYPERPARAMETER TUNING — TOP 3 CLASSIFIER
# ─────────────────────────────────────────────
top3_clf = sorted(clf_results, key=lambda k: clf_results[k]['f1'], reverse=True)[:3]
print(f'\n🔧 GridSearch pada top-3: {top3_clf}')

PARAM_GRIDS_CLF = {
    'GradientBoosting': {
        'n_estimators': [100, 200, 300],
        'max_depth':    [3, 4, 5],
        'learning_rate': [0.05, 0.08, 0.1],
        'subsample':     [0.8, 0.9, 1.0],
    },
    'RandomForest': {
        'n_estimators': [200, 300, 500],
        'max_depth':    [5, 7, 10, None],
        'min_samples_split': [2, 3],
    },
    'XGBoost': {
        'n_estimators':    [100, 200],
        'max_depth':       [3, 4, 5],
        'learning_rate':   [0.05, 0.1],
        'colsample_bytree':[0.7, 0.9],
    },
    'SVM': {
        'C':     [1, 5, 10, 20],
        'gamma': ['scale', 'auto', 0.1],
    },
    'KNN': {
        'n_neighbors': [3, 5, 7],
        'weights':     ['uniform', 'distance'],
    },
    'LogisticRegression': {
        'C': [0.1, 1.0, 5.0, 10.0],
    },
}

tuned_classifiers = {}
for name in top3_clf:
    if name not in PARAM_GRIDS_CLF:
        tuned_classifiers[name] = classifiers_base[name]
        continue
    base_clf = classifiers_base[name].__class__(**{
        k: v for k, v in classifiers_base[name].get_params().items()
        if k not in PARAM_GRIDS_CLF[name]
    })
    gs = GridSearchCV(
        classifiers_base[name].__class__(**classifiers_base[name].get_params()),
        PARAM_GRIDS_CLF[name],
        cv=min(5, len(y_class)//2),
        scoring='f1_weighted',
        n_jobs=-1
    )
    gs.fit(X_scaled, y_class)
    tuned_classifiers[name] = gs.best_estimator_
    y_pred_tuned = cross_val_predict(gs.best_estimator_, X_scaled, y_class, cv=loo)
    f1_tuned = f1_score(y_class, y_pred_tuned, average='weighted', zero_division=0)
    clf_results[name + '_tuned'] = {'f1': f1_tuned, 'accuracy': accuracy_score(y_class, y_pred_tuned)}
    print(f'  ✅ {name:<22} tuned: F1={f1_tuned:.4f}  params={gs.best_params_}')


# ─────────────────────────────────────────────
# 5. ENSEMBLE VOTING CLASSIFIER
# ─────────────────────────────────────────────
print('\n🗳️  Membuat Ensemble VotingClassifier...')
top2_tuned = sorted(
    tuned_classifiers.keys(),
    key=lambda k: clf_results.get(k + '_tuned', clf_results.get(k, {})).get('f1', 0),
    reverse=True
)[:2]

# Tambahkan SVM jika belum ada
if 'SVM' not in top2_tuned:
    top2_tuned.append('SVM')

voting_estimators = [(n, tuned_classifiers.get(n, classifiers_base.get(n))) for n in top2_tuned]
voting_estimators = [(n, e) for n, e in voting_estimators if e is not None]

voting_clf = VotingClassifier(estimators=voting_estimators, voting='soft', n_jobs=-1)
y_pred_vote = cross_val_predict(voting_clf, X_scaled, y_class, cv=loo)
f1_vote     = f1_score(y_class, y_pred_vote, average='weighted', zero_division=0)
acc_vote    = accuracy_score(y_class, y_pred_vote)
clf_results['VotingEnsemble'] = {'f1': f1_vote, 'accuracy': acc_vote}
print(f'  VotingEnsemble ({[n for n,_ in voting_estimators]}): F1={f1_vote:.4f}')


# ─────────────────────────────────────────────
# 6. PILIH CLASSIFIER TERBAIK
# ─────────────────────────────────────────────
all_clf_candidates = {**tuned_classifiers, 'VotingEnsemble': voting_clf}
best_clf_name = max(clf_results, key=lambda k: clf_results[k]['f1'])

# Map nama ke objek model
name_to_model = {**classifiers_base, **tuned_classifiers, 'VotingEnsemble': voting_clf}
best_clf = name_to_model.get(best_clf_name, voting_clf)

print(f'\n  🏆 Classifier Terbaik : {best_clf_name}')
print(f'     F1 (weighted)     : {clf_results[best_clf_name]["f1"]:.4f}')
print(f'     Accuracy          : {clf_results[best_clf_name]["accuracy"]:.4f}')


# ─────────────────────────────────────────────
# 7. LOOCV — EVALUASI KANDIDAT REGRESSOR
# ─────────────────────────────────────────────
print('\n' + '=' * 62)
print('  Evaluasi Kandidat Regressor (LOOCV)')
print('=' * 62)

regressors_base = {
    'RandomForest': RandomForestRegressor(
        n_estimators=300, max_depth=6, random_state=42, n_jobs=-1
    ),
    'GradientBoosting': GradientBoostingRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.08,
        subsample=0.85, random_state=42
    ),
    'XGBoost': XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.08,
        subsample=0.85, random_state=42, n_jobs=-1
    ),
    'SVR': SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.5),
    'Ridge': Ridge(alpha=1.0),
}

reg_results = {}
for name, reg in regressors_base.items():
    y_pred = cross_val_predict(reg, X_scaled, y_reg, cv=loo)
    mae    = mean_absolute_error(y_reg, y_pred)
    r2     = r2_score(y_reg, y_pred)
    reg_results[name] = {'mae': mae, 'r2': r2}
    status = '⭐' if mae == min(r['mae'] for r in reg_results.values()) else '  '
    print(f'  {status} {name:<22}: MAE={mae:.4f}%  R²={r2:.4f}')

# Pilih regressor terbaik (MAE terkecil)
best_reg_name = min(reg_results, key=lambda k: reg_results[k]['mae'])
best_reg      = regressors_base[best_reg_name]
print(f'\n  🏆 Regressor Terbaik  : {best_reg_name}')
print(f'     MAE               : {reg_results[best_reg_name]["mae"]:.4f}%')
print(f'     R²                : {reg_results[best_reg_name]["r2"]:.4f}')


# ─────────────────────────────────────────────
# 8. LATIH FINAL MODEL (seluruh data)
# ─────────────────────────────────────────────
print('\n' + '=' * 62)
print('  Melatih Final Model (seluruh data)')
print('=' * 62)
best_clf.fit(X_scaled, y_class)
best_reg.fit(X_scaled, y_reg)
print(f'  ✅ Classifier : {best_clf_name}')
print(f'  ✅ Regressor  : {best_reg_name}')


# ─────────────────────────────────────────────
# 9. LAPORAN KLASIFIKASI DETAIL
# ─────────────────────────────────────────────
y_pred_final = cross_val_predict(best_clf, X_scaled, y_class, cv=loo)
present_labels = sorted(y_class.unique())
label_names    = [RISK_DECODE[i] for i in present_labels]

print('\n  Laporan Klasifikasi Final (LOOCV):')
print(classification_report(
    y_class, y_pred_final,
    labels=present_labels, target_names=label_names, zero_division=0
))

# Perbandingan sebelum vs sesudah (v2 vs v3)
print('  Perbandingan Versi:')
print(f'  {"Model":<28} {"F1 (weighted)":<16} {"Catatan"}')
print(f'  {"-"*60}')
print(f'  {"v2 GradientBoosting (34 baris)":<28} {"~0.64":<16} Dataset tunggal (Kuningan)')
for name, res in sorted(clf_results.items(), key=lambda x: -x[1]['f1'])[:5]:
    print(f'  {"v3 " + name:<28} {res["f1"]:.4f}          Dataset gabungan (56 baris)')


# ─────────────────────────────────────────────
# 10. VISUALISASI
# ─────────────────────────────────────────────
# Confusion Matrix
cm = confusion_matrix(y_class, y_pred_final, labels=present_labels)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu',
            xticklabels=label_names, yticklabels=label_names, ax=axes[0])
axes[0].set_title(f'Confusion Matrix — {best_clf_name}\n(LOOCV, Dataset Gabungan)')
axes[0].set_ylabel('Label Aktual')
axes[0].set_xlabel('Label Prediksi')

# F1-score comparison bar chart
names  = [n.replace('_tuned','*') for n in clf_results.keys()]
f1s    = [v['f1'] for v in clf_results.values()]
colors = ['#EC4899' if f == max(f1s) else '#FBCFE8' for f in f1s]
axes[1].barh(names, f1s, color=colors)
axes[1].axvline(0.64, color='gray', linestyle='--', alpha=0.6, label='v2 baseline (0.64)')
axes[1].set_xlabel('F1-Score (weighted)')
axes[1].set_title('Perbandingan F1-Score Model\n(* = setelah tuning)')
axes[1].legend()
axes[1].set_xlim(0, 1)

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'evaluasi_classifier.png'), dpi=150, bbox_inches='tight')
print(f'\n  💾 Evaluasi chart → {MODEL_DIR}/evaluasi_classifier.png')

# Prediksi vs Aktual (regresi)
y_pred_reg_loo = cross_val_predict(best_reg, X_scaled, y_reg, cv=loo)
plt.figure(figsize=(11, 4))
idx = range(len(df))
plt.bar(idx, y_reg.values, alpha=0.55, color='#FBCFE8', label='Aktual (%)')
plt.plot(idx, y_pred_reg_loo, 'o--', color='#EC4899', markersize=5, lw=1.4, label='Prediksi')
plt.xticks(list(idx), df['nama_puskesmas'].tolist(), rotation=90, fontsize=6)
plt.ylabel('Prevalensi Stunting (%)')
plt.title(f'Aktual vs Prediksi — {best_reg_name} | MAE={reg_results[best_reg_name]["mae"]:.2f}% | R²={reg_results[best_reg_name]["r2"]:.3f}')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'prediksi_vs_aktual.png'), dpi=150)
print(f'  💾 Prediksi chart  → {MODEL_DIR}/prediksi_vs_aktual.png')

# Feature Importance
if hasattr(best_clf, 'feature_importances_'):
    feat_imp = pd.DataFrame({
        'fitur': X.columns,
        'importance': best_clf.feature_importances_
    }).sort_values('importance', ascending=True)
    plt.figure(figsize=(8, 5))
    plt.barh(feat_imp['fitur'], feat_imp['importance'], color='#EC4899')
    plt.title(f'Feature Importance — {best_clf_name}')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'feature_importance.png'), dpi=150)
    print(f'  💾 Feature importance → {MODEL_DIR}/feature_importance.png')
    print('\n  Top Feature Importance:')
    for _, row in feat_imp.sort_values('importance', ascending=False).head(5).iterrows():
        bar = '█' * int(row['importance'] * 50)
        print(f'    {row["fitur"]:<28}: {row["importance"]:.4f}  {bar}')


# ─────────────────────────────────────────────
# 11. SIMPAN MODEL & ARTEFAK
# ─────────────────────────────────────────────
clf_path  = os.path.join(MODEL_DIR, 'nutripredict_classifier.pkl')
reg_path  = os.path.join(MODEL_DIR, 'nutripredict_regressor.pkl')
scl_path  = os.path.join(MODEL_DIR, 'scaler.pkl')
ref_path  = os.path.join(MODEL_DIR, 'referensi_puskesmas.csv')
meta_path = os.path.join(MODEL_DIR, 'model_metadata.json')

joblib.dump(best_clf, clf_path)
joblib.dump(best_reg, reg_path)
joblib.dump(scaler,   scl_path)

# Simpan tabel referensi
df_ref = df[['nama_puskesmas','kecamatan','balita_diukur','balita_pendek',
             'prevalensi_persen','level_risiko','sumber']].copy()
df_ref.to_csv(ref_path, index=False)

# Simpan metadata
import json
metadata = {
    'versi': 'v3',
    'tanggal_training': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'),
    'total_sampel': int(len(df)),
    'fitur': list(X.columns),
    'classifier': best_clf_name,
    'regressor': best_reg_name,
    'f1_weighted': round(float(clf_results[best_clf_name]['f1']), 4),
    'accuracy': round(float(clf_results[best_clf_name]['accuracy']), 4),
    'mae_persen': round(float(reg_results[best_reg_name]['mae']), 4),
    'r2': round(float(reg_results[best_reg_name]['r2']), 4),
    'dataset_sumber': [
        'stts_gz_blt_stntng_brdsrkn_ndks_tb_mnrt_kcmtn_psksms_thn_2023.csv',
        'jumlah_balita_gizi_buruk_berdasarkan_puskesmas_di_kot.csv',
        'dinkes-od_17107_jml_balita__kategori_balita_gizi_buruk_v5_data.csv',
    ],
    'catatan_peningkatan': [
        'Dataset diperluas dari 34 → 56 sampel (+65%)',
        'Fitur diperluas dari 3 → 10 fitur',
        'Ditambahkan fitur konteks kabupaten (rasio gizi_kurang, kurus, pendek)',
        'Ditambahkan fitur tren gizi buruk multi-tahun Tasikmalaya',
        'Hyperparameter tuning via GridSearchCV',
        'Ensemble VotingClassifier untuk stabilitas prediksi',
    ]
}
with open(meta_path, 'w') as f:
    json.dump(metadata, f, indent=2, ensure_ascii=True)

print(f'\n  ✅ Classifier  → {clf_path}')
print(f'  ✅ Regressor   → {reg_path}')
print(f'  ✅ Scaler      → {scl_path}')
print(f'  ✅ Referensi   → {ref_path}')
print(f'  ✅ Metadata    → {meta_path}')

print('\n' + '=' * 62)
print('  🎉 Pelatihan v3 selesai!')
print(f'  📈 F1-Score   : {clf_results[best_clf_name]["f1"]:.4f}  (v2 baseline: ~0.64)')
print(f'  📉 MAE Regresi: {reg_results[best_reg_name]["mae"]:.4f}%  (v2 baseline: ~1.48%)')
print('=' * 62 + '\n')