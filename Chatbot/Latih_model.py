"""Latih model klasifikasi intent FinFamily, lalu bandingkan dengan cara lama."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report

BASE = Path(__file__).parent
data = pd.read_csv(BASE / "Dataset Chatbot.csv", encoding="utf-8-sig")
embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


def vektor(teks):
    return embedder.encode(list(teks), normalize_embeddings=True)


train = data[(data.split == "train") & (data.intent != "tidak_dikenal")]
dev = data[(data.split == "dev") & (data.intent == "tidak_dikenal")]
test = data[data.split == "test"]
X_train, X_test = vektor(train.kalimat), vektor(test.kalimat)

# ---------- latih ----------
model = LogisticRegression(C=10, max_iter=3000)
model.fit(X_train, train.intent)

# Ambang: sekitar 90% contoh "tidak_dikenal" di data dev harus ditolak
ambang = float(np.quantile(model.predict_proba(vektor(dev.kalimat)).max(axis=1), 0.9)) if len(dev) else 0.0
proba = model.predict_proba(X_test)
pred_baru = np.where(proba.max(axis=1) > ambang, model.classes_[proba.argmax(axis=1)], "tidak_dikenal")


# ---------- cara lama (7 contoh termirip, ambang 0.5) ----------
def cara_lama(v):
    skor = X_train @ v
    teratas = skor.argsort()[::-1][:7]
    if skor[teratas[0]] < 0.5:
        return "tidak_dikenal"
    suara = {}
    for i in teratas:
        suara[train.intent.iloc[i]] = suara.get(train.intent.iloc[i], 0) + skor[i]
    return max(suara, key=suara.get)


pred_lama = [cara_lama(v) for v in X_test]

# ---------- hasil ----------
laporan = (f"Data latih: {len(train)}, data uji: {len(test)}, ambang: {ambang:.3f}\n"
           f"Akurasi cara lama : {accuracy_score(test.intent, pred_lama):.4f}\n"
           f"Akurasi model baru: {accuracy_score(test.intent, pred_baru):.4f}\n\n"
           + classification_report(test.intent, pred_baru, zero_division=0))
print(laporan)
(BASE / "laporan_evaluasi.txt").write_text(laporan, encoding="utf-8")

fig, ax = plt.subplots(figsize=(14, 14))
ConfusionMatrixDisplay.from_predictions(test.intent, pred_baru, ax=ax,
                                        xticks_rotation=90, colorbar=False)
fig.tight_layout()
fig.savefig(BASE / "confusion_matrix.png", dpi=120)

joblib.dump({"model": model, "ambang": ambang}, BASE / "model_intent.joblib")
print("Tersimpan: model_intent.joblib, laporan_evaluasi.txt, confusion_matrix.png")
