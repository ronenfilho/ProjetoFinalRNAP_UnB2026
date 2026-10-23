#!/usr/bin/env python3
"""Extrai os embeddings faciais do LFW no próprio ESP32-S3 (MobileFaceNet int8 do ESP-DL), pela USB nativa.

[código próprio]

A placa roda o firmware do porteiro com o canal de coleta serial (coleta_serial.cpp): o PC envia
"EMB?" + uint32 LE (tamanho) + JPEG e recebe a linha "@EMB <json>" com o embedding de cada rosto em base64
(float32 LE) e um CRC32 para descartar respostas corrompidas. Não depende de Wi-Fi.

Cada foto é reencodada como na página do celular (JPEG q85, <= 640 px), igual à avaliação do porteiro.
Usa o rosto mais próximo do centro (o LFW centraliza a identidade).

Retomável: o progresso vai para dados/embeddings/placa_mbf_parcial.jsonl (uma linha por foto); ao final,
gera dados/embeddings/placa_mbf.npz no mesmo formato do extrator do InsightFace (emb, nome, foto).
Dados biométricos: dados/ fica fora do git.

Outras bases (ex.: DigiFace-1M, rostos sintéticos recortados em 112x112): --pasta aponta a raiz com uma subpasta
por identidade, --saida dá o nome do .npz, --amostra sorteia N imagens (semente fixa) e --margem coloca o recorte
no centro de uma tela maior com borda replicada, para o detector da placa ver o rosto com contexto, como no LFW.

Uso: .venv/bin/python scripts/extrair_embeddings_placa.py [--porta /dev/cu.usbmodem2101] [--limite N]
     .venv/bin/python scripts/extrair_embeddings_placa.py --pasta dados/digiface --saida placa_digiface \
         --amostra 30000 --margem 224
"""

import argparse
import base64
import io
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import serial
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parent.parent
LFW = RAIZ / "dados" / "lfw"


def preparar_jpeg(caminho, margem=0, escala=1.0):
    img = ImageOps.exif_transpose(Image.open(caminho)).convert("RGB")
    if escala != 1.0:
        img = img.resize((round(img.width * escala), round(img.height * escala)), Image.BICUBIC)
    if margem and max(img.size) < margem:
        # borda replicada (cv2.BORDER_REPLICATE equivalente): estende as bordas do recorte até margem x margem
        a = np.asarray(img)
        dy, dx = margem - a.shape[0], margem - a.shape[1]
        a = np.pad(a, ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2), (0, 0)), mode="edge")
        img = Image.fromarray(a)
    k = min(1.0, 640 / max(img.size))
    if k < 1.0:
        img = img.resize((round(img.width * k), round(img.height * k)), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue(), img.size


def consultar(s, jpeg, timeout=10.0):
    s.reset_input_buffer()
    s.write(b"EMB?" + struct.pack("<I", len(jpeg)) + jpeg)
    fim = time.time() + timeout
    while time.time() < fim:
        linha = s.readline()
        if linha.startswith(b"@ERR"):
            raise RuntimeError(linha.decode(errors="replace").strip())
        if linha.startswith(b"@EMB "):
            j = json.loads(linha[5:])
            crc = 0
            for r in j["rostos"]:
                crc = zlib.crc32(r["emb"].encode(), crc)
            if crc != j["crc"]:
                raise ValueError("CRC divergente")
            return j
    raise TimeoutError("sem resposta da placa")


def rosto_central(rostos, w, h):
    cx, cy = w / 2, h / 2
    return min(rostos, key=lambda f: ((f["box"][0] + f["box"][2]) / 2 - cx) ** 2 +
                                     ((f["box"][1] + f["box"][3]) / 2 - cy) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--porta", default="/dev/cu.usbmodem2101")
    ap.add_argument("--limite", type=int, default=0, help="processa só as N primeiras fotos (teste)")
    ap.add_argument("--pasta", default=str(LFW), help="raiz com uma subpasta por identidade")
    ap.add_argument("--saida", default="placa_mbf", help="nome do .npz em dados/embeddings/")
    ap.add_argument("--amostra", type=int, default=0, help="sorteia N imagens (semente 0)")
    ap.add_argument("--identidades", type=int, default=0, help="sorteia N identidades inteiras (semente 0)")
    ap.add_argument("--margem", type=int, default=0, help="lado da tela com borda replicada (0 = sem margem)")
    ap.add_argument("--escala", type=float, default=1.0, help="amplia o recorte antes da margem")
    args = ap.parse_args()

    raiz = Path(args.pasta).resolve()
    parcial = RAIZ / "dados" / "embeddings" / f"{args.saida}_parcial.jsonl"
    saida = RAIZ / "dados" / "embeddings" / f"{args.saida}.npz"
    fotos = sorted(p for p in raiz.glob("*/*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if args.identidades:
        pastas = sorted({p.parent for p in fotos})
        escolhidas = set(np.random.default_rng(0).choice(pastas, size=min(args.identidades, len(pastas)), replace=False))
        fotos = [p for p in fotos if p.parent in escolhidas]
    if args.amostra:
        fotos = sorted(np.random.default_rng(0).choice(fotos, size=min(args.amostra, len(fotos)), replace=False))
    if args.limite:
        fotos = fotos[:args.limite]
    feitas = set()
    if parcial.exists():
        feitas = {json.loads(l)["foto"] for l in parcial.read_text().splitlines() if l.strip()}
    parcial.parent.mkdir(parents=True, exist_ok=True)

    s = serial.Serial(args.porta, 921600, timeout=1)
    time.sleep(0.5)
    t0, n, meta = time.time(), 0, None
    with parcial.open("a") as out:
        for f in fotos:
            rel = str(f.relative_to(raiz))
            if rel in feitas:
                continue
            jpeg, (w, h) = preparar_jpeg(f, args.margem, args.escala)
            for tentativa in range(3):
                try:
                    j = consultar(s, jpeg)
                    break
                except (ValueError, TimeoutError, RuntimeError, json.JSONDecodeError) as e:
                    print(f"  {rel}: {e} (tentativa {tentativa + 1})", flush=True)
                    time.sleep(1)  # deixa a placa voltar a sincronizar no "EMB?"
            else:
                print(f"  {rel}: desisti", flush=True)
                continue
            meta = meta or {k: j[k] for k in ("saida_dtype", "saida_expoente")}
            reg = {"foto": rel, "nome": f.parent.name, "tempo_ms": j["tempo_ms"], "emb": None}
            if j["rostos"]:
                reg["emb"] = rosto_central(j["rostos"], w, h)["emb"]
            out.write(json.dumps(reg) + "\n")
            out.flush()
            n += 1
            if n % 200 == 0:
                print(f"{len(feitas) + n}/{len(fotos)} fotos ({time.time() - t0:.0f} s)", flush=True)

    regs = [json.loads(l) for l in parcial.read_text().splitlines() if l.strip()]
    ok = [r for r in regs if r["emb"]]
    emb = np.stack([np.frombuffer(base64.b64decode(r["emb"]), dtype="<f4") for r in ok])
    np.savez_compressed(saida, emb=emb, nome=np.array([r["nome"] for r in ok]),
                        foto=np.array([r["foto"] for r in ok]))
    print(f"ok: {len(ok)} embeddings, {len(regs) - len(ok)} fotos sem rosto, saída da rede {meta} -> {saida}")


if __name__ == "__main__":
    sys.exit(main())
