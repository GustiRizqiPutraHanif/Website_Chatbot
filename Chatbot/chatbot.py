"""Otak chatbot FinFamily (hasil pindahan dari notebook Colab)."""
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import torch
from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer, util

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")

NAMA_EMBEDDER = "paraphrase-multilingual-MiniLM-L12-v2"
MODEL_GEMINI = os.getenv("MODEL_GEMINI", "gemini-flash-latest")
TOP_K, AMBANG = 7, 0.5          # hasil pemilihan di notebook
DB = BASE / "finfamily.db"
KATEGORI = {"makanan", "transportasi", "pendidikan", "kesehatan", "gaji", "lainnya"}

# Aksi yang mengubah data tidak boleh bergantung pada tebakan model
KATA_YA = {"simpan", "ya", "iya", "ya simpan", "iya benar", "ok", "oke", "setuju", "lanjut", "konfirmasi"}
KATA_TIDAK = {"batal", "batal saja", "batalkan", "tidak", "tidak jadi", "jangan", "cancel"}

# Data CONTOH. Di aplikasi asli, ambil dari database keuanganmu.
ANGGARAN = {"makanan": 1_500_000, "transportasi": 500_000, "pendidikan": 800_000, "kesehatan": 300_000}
TABUNGAN = {"dana darurat": (3_000_000, 10_000_000), "pendidikan anak": (5_000_000, 20_000_000)}
JATAH_ANAK = {"Anak 1": (200_000, 75_000)}
CONTOH = [
    ("pemasukan", "gaji", 5_000_000, "gaji bulanan"),
    ("pengeluaran", "makanan", 900_000, "belanja dapur"),
    ("pengeluaran", "transportasi", 250_000, "bensin"),
    ("pengeluaran", "pendidikan", 400_000, "iuran sekolah"),
]

embedder = SentenceTransformer(NAMA_EMBEDDER)
index = torch.load(BASE / "index.pt", map_location="cpu", weights_only=True)


# ---------- database ----------
def db():
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def siapkan_db():
    with closing(db()) as con, con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS pengguna (user_id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS transaksi (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT,
            jenis TEXT, kategori TEXT, nominal INTEGER, ket TEXT);
        CREATE TABLE IF NOT EXISTS tertunda (user_id TEXT PRIMARY KEY, isi TEXT);
        """)


def pastikan_pengguna(user):
    with closing(db()) as con, con:
        if con.execute("INSERT OR IGNORE INTO pengguna VALUES (?)", (user,)).rowcount:
            con.executemany(
                "INSERT INTO transaksi (user_id, jenis, kategori, nominal, ket) VALUES (?,?,?,?,?)",
                [(user, *t) for t in CONTOH])


def daftar_transaksi(user):
    with closing(db()) as con:
        return [dict(r) for r in con.execute(
            "SELECT * FROM transaksi WHERE user_id=? ORDER BY id", (user,))]


def simpan_tertunda(user, aksi, t):
    with closing(db()) as con, con:
        con.execute("INSERT OR REPLACE INTO tertunda VALUES (?,?)", (user, json.dumps([aksi, t])))


def ambil_tertunda(user):
    """Ambil sekaligus hapus, supaya satu aksi hanya bisa dijalankan sekali."""
    with closing(db()) as con, con:
        r = con.execute("DELETE FROM tertunda WHERE user_id=? RETURNING isi", (user,)).fetchall()
    return json.loads(r[0]["isi"]) if r else None


def jalankan(user, aksi, t):
    nilai = (t["jenis"], t["kategori"], t["nominal"], t["ket"])
    with closing(db()) as con, con:
        if aksi == "catat":
            con.execute("INSERT INTO transaksi (user_id, jenis, kategori, nominal, ket) VALUES (?,?,?,?,?)",
                        (user, *nilai))
        elif aksi == "ubah":
            con.execute("UPDATE transaksi SET jenis=?, kategori=?, nominal=?, ket=? WHERE id=? AND user_id=?",
                        (*nilai, t["id"], user))
        else:
            con.execute("DELETE FROM transaksi WHERE id=? AND user_id=?", (t["id"], user))


# ---------- retrieval ----------
def embed(teks):
    return embedder.encode(teks, convert_to_tensor=True)


def deteksi_intent(kalimat, q):
    bersih = " ".join(re.sub(r"[^\w\s]", " ", kalimat.lower()).split())
    if bersih in KATA_YA:
        return "konfirmasi"
    if bersih in KATA_TIDAK:
        return "batal"
    hasil = util.semantic_search(q, index["vektor_intent"], top_k=TOP_K)[0]
    if hasil[0]["score"] < AMBANG:
        return "tidak_dikenal"
    suara = {}
    for h in hasil:
        nama = index["intent"][h["corpus_id"]]
        suara[nama] = suara.get(nama, 0) + h["score"]
    intent = max(suara, key=suara.get)
    return "tidak_dikenal" if intent in ("konfirmasi", "batal") else intent


def konteks_pengetahuan(q):
    hasil = util.semantic_search(q, index["vektor_info"], top_k=3)[0]
    return "\n".join(index["info"][h["corpus_id"]] for h in hasil)


# ---------- jawaban berbasis angka (tanpa Gemini, hemat kuota) ----------
def jawab_data(user, intent):
    trx = daftar_transaksi(user)

    def total(jenis, kategori=None):
        return sum(t["nominal"] for t in trx
                   if t["jenis"] == jenis and kategori in (None, t["kategori"]))

    if intent == "cek_pengeluaran":
        rinci = [f"- {t['kategori']} ({t['ket']}): Rp{t['nominal']:,}" for t in trx if t["jenis"] == "pengeluaran"]
        return f"Total pengeluaran Rp{total('pengeluaran'):,}\n" + "\n".join(rinci)
    if intent == "cek_anggaran":
        return "\n".join(f"{k}: sisa Rp{b - total('pengeluaran', k):,} dari Rp{b:,}" for k, b in ANGGARAN.items())
    if intent == "cek_tabungan_tujuan":
        return "\n".join(f"{n}: Rp{a:,} dari Rp{t:,} ({a / t:.0%})" for n, (a, t) in TABUNGAN.items())
    if intent == "cek_jatah_anak":
        return "\n".join(f"{n}: sisa Rp{j - p:,} dari Rp{j:,}" for n, (j, p) in JATAH_ANAK.items())
    if intent == "cek_kondisi_kebutuhan":
        masuk, keluar = total("pemasukan"), total("pengeluaran")
        return f"Pemasukan Rp{masuk:,}, pengeluaran Rp{keluar:,}, sisa Rp{masuk - keluar:,}."
    return None


# ---------- Gemini ----------
_client = None


def tanya_llm(prompt, sebagai_json=False):
    global _client
    _client = _client or genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    config = types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json" if sebagai_json else "text/plain")
    return _client.models.generate_content(model=MODEL_GEMINI, contents=prompt, config=config).text.strip()


def ekstrak_transaksi(kalimat, lama=None):
    prompt = f"""Ambil data transaksi dari kalimat pengguna. Balas JSON dengan kunci:
jenis ("pemasukan"/"pengeluaran"), kategori ({", ".join(sorted(KATEGORI))}),
nominal (angka rupiah, 0 jika tidak disebut), ket (keterangan singkat).
Jika ada transaksi lama, ubah hanya bagian yang diminta.
Transaksi lama: {json.dumps(lama)}
Kalimat: {kalimat}"""
    t = json.loads(tanya_llm(prompt, sebagai_json=True))
    return {
        "jenis": t.get("jenis") if t.get("jenis") in ("pemasukan", "pengeluaran") else "pengeluaran",
        "kategori": t.get("kategori") if t.get("kategori") in KATEGORI else "lainnya",
        "nominal": max(int(t.get("nominal") or 0), 0),
        "ket": str(t.get("ket") or "")[:100],
    }


def jelaskan(t):
    return f"{t['jenis']} {t['kategori']} Rp{t['nominal']:,} ({t['ket']})"


# ---------- pintu masuk ----------
def jawab(user, kalimat):
    """Kembalikan (balasan, perlu_konfirmasi)."""
    pastikan_pengguna(user)
    q = embed(kalimat)
    intent = deteksi_intent(kalimat, q)
    tertunda = ambil_tertunda(user)   # pesan lain otomatis membatalkan aksi lama

    if intent == "konfirmasi":
        if not tertunda:
            return "Tidak ada yang perlu dikonfirmasi.", False
        jalankan(user, *tertunda)
        return "Sudah disimpan ✅", False
    if intent == "batal":
        return "Baik, dibatalkan.", False
    if intent == "sapaan":
        return "Halo! Ada yang bisa FinFamily bantu?", False
    if intent == "di_luar_topik":
        return "Maaf, saya hanya membantu urusan keuangan keluarga.", False
    if intent == "tidak_dikenal":
        return "Maaf, saya belum paham. Coba tulis dengan kalimat lain.", False

    data = jawab_data(user, intent)
    if data:
        return data, False

    try:
        if intent in ("catat_pemasukan", "catat_pengeluaran"):
            t = ekstrak_transaksi(kalimat)
            t["jenis"] = intent.replace("catat_", "")
            if not t["nominal"]:
                return "Berapa nominalnya? Tulis ulang lengkap dengan jumlahnya.", False
            simpan_tertunda(user, "catat", t)
            return f"Catat {jelaskan(t)}?", True

        if intent in ("ubah_transaksi", "hapus_transaksi"):
            trx = daftar_transaksi(user)
            if not trx:
                return "Belum ada transaksi.", False
            lama = trx[-1]
            if intent == "hapus_transaksi":
                simpan_tertunda(user, "hapus", lama)
                return f"Hapus transaksi TERAKHIR: {jelaskan(lama)}?", True
            baru = {**ekstrak_transaksi(kalimat, lama), "id": lama["id"]}
            if not baru["nominal"]:
                baru["nominal"] = lama["nominal"]
            simpan_tertunda(user, "ubah", baru)
            return f"Ubah transaksi terakhir menjadi {jelaskan(baru)}?", True

        prompt = f"""Kamu asisten keuangan keluarga FinFamily. Jawab singkat dan ramah dalam Bahasa Indonesia,
HANYA berdasarkan konteks. Jika tidak ada di konteks, katakan "Maaf, saya belum punya informasinya."

Konteks:
{konteks_pengetahuan(q)}

Pertanyaan: {kalimat}
Jawaban:"""
        return tanya_llm(prompt), False
    except Exception as e:      # kuota habis (429), jaringan, JSON rusak, dll.
        print("Gagal memanggil Gemini:", e)
        return "Maaf, asisten sedang sibuk. Coba lagi nanti ya.", False


siapkan_db()
