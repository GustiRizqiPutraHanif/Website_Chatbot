"""API web. Jalankan: uvicorn app:app --reload"""
import os
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import chatbot

app = FastAPI()
# Hanya dipakai kalau website dan API beda alamat (saat online). Isi ORIGIN_WEB di .env
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ORIGIN_WEB", "http://localhost:5173").split(","),
    allow_credentials=True,
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


class Pesan(BaseModel):
    pesan: str = Field(min_length=1, max_length=500)


@app.get("/")
def halaman():
    return FileResponse(chatbot.BASE / "index.html")


@app.post("/chat")
def chat(body: Pesan, request: Request, response: Response):
    # DEMO: cookie acak sebagai identitas. Di produksi, ganti dengan user dari sistem login-mu.
    user = request.cookies.get("uid")
    if not user:
        user = uuid.uuid4().hex
        response.set_cookie("uid", user, httponly=True, samesite="lax", max_age=30 * 86400)
    balasan, konfirmasi = chatbot.jawab(user, body.pesan.strip())
    return {"balasan": balasan, "konfirmasi": konfirmasi}