#!/usr/bin/env python3
"""Extrai embeddings faciais do LFW no computador com o MobileFaceNet de referência do InsightFace.

[código próprio; usa o pacote insightface e o modelo buffalo_s (det_500m + w600k_mbf, 512 dimensões)]

Serve de backbone de desenvolvimento enquanto os embeddings da placa (ESP32-S3, MobileFaceNet int8 do ESP-DL)
não são exportados: mesma arquitetura e mesma dimensão, pesos e quantização diferentes. Para cada foto, usa o
rosto mais próximo do centro (o LFW centraliza o rosto da identidade), como no protocolo da placa.

Saída: dados/embeddings/insightface_mbf.npz com
  emb   float32 [N, 512]  embeddings L2-normalizados
  nome  str     [N]       identidade (pasta do LFW)
  foto  str     [N]       caminho relativo da foto
Fotos sem rosto detectado ficam de fora e são contadas no log.

Uso: .venv/bin/python scripts/extrair_embeddings_insightface.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

RAIZ = Path(__file__).resolve().parent.parent
LFW = RAIZ / "dados" / "lfw"
SAIDA = RAIZ / "dados" / "embeddings" / "insightface_mbf.npz"


def rosto_central(rostos, w, h):
    cx, cy = w / 2, h / 2
    return min(rostos, key=lambda f: ((f.bbox[0] + f.bbox[2]) / 2 - cx) ** 2 + ((f.bbox[1] + f.bbox[3]) / 2 - cy) ** 2)


def main():
    app = FaceAnalysis(name="buffalo_s", allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(320, 320))

    fotos = sorted(LFW.glob("*/*.jpg"))
    embs, nomes, caminhos, sem_rosto = [], [], [], []
    t0 = time.time()
    for i, f in enumerate(fotos, 1):
        img = cv2.imread(str(f))
        rostos = app.get(img)
        if not rostos:
            sem_rosto.append(str(f.relative_to(LFW)))
        else:
            r = rosto_central(rostos, img.shape[1], img.shape[0])
            embs.append(r.normed_embedding.astype(np.float32))
            nomes.append(f.parent.name)
            caminhos.append(str(f.relative_to(LFW)))
        if i % 1000 == 0:
            print(f"{i}/{len(fotos)} fotos ({time.time() - t0:.0f} s)", flush=True)

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SAIDA, emb=np.stack(embs), nome=np.array(nomes), foto=np.array(caminhos))
    print(f"ok: {len(embs)} embeddings, {len(sem_rosto)} fotos sem rosto, {time.time() - t0:.0f} s -> {SAIDA}")
    for s in sem_rosto:
        print("  sem rosto:", s)


if __name__ == "__main__":
    sys.exit(main())
