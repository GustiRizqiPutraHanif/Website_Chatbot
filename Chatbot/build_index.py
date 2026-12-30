"""Jalankan SEKALI (atau tiap dataset berubah): python build_index.py"""
from pathlib import Path

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent

df = pd.read_csv(BASE / "Dataset Chatbot.csv", encoding="utf-8-sig")
train = df[df["split"] == "train"]          # hanya train, sama seperti di notebook

teks = (BASE / "pengetahuan.txt").read_text(encoding="utf-8")
info = [p.strip() for p in teks.split("\n\n") if p.strip()]

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
torch.save({
    "intent": train["intent"].tolist(),
    "vektor_intent": model.encode(train["kalimat"].tolist(), convert_to_tensor=True).cpu(),
    "info": info,
    "vektor_info": model.encode(info, convert_to_tensor=True).cpu(),
}, BASE / "index.pt")

print(f"index.pt dibuat: {len(train)} contoh intent, {len(info)} paragraf pengetahuan")
