#!/usr/bin/env python3
"""E5: bancada de compressão no próprio ESP32-S3 (firmware do porteiro, bancada.cpp), pela USB nativa.

[código próprio]

1. Aquecimento: uma consulta de embedding carrega os modelos na placa (memória livre realista, em operação).
2. Correção: a galeria do LFW (1.665 cadastros) é comprimida em TurboQuant-mse 4 bits no computador e enviada à
   placa, com a rotação e os centróides; consultas reais (genuínas e impostoras) são respondidas pela placa e o
   top-1/similaridade são comparados com o cálculo do computador.
3. Tempo de varredura por formato (float32, int8, TurboQuant 4 bits, KS2) para N cadastros sintéticos na PSRAM.
4. Capacidade real: quantos cadastros cabem na PSRAM livre por formato, alocando de verdade (respeitando a
   reserva de 1,5 MB do firmware).

Uso: .venv/bin/python scripts/e5_bancada_placa.py [--porta /dev/cu.usbmodem2101]
Saída: resultados/e5_placa.json e .md
"""

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import serial

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))
from extrair_embeddings_placa import consultar as consultar_emb, preparar_jpeg  # noqa: E402


def ben(s, op, payload=b"", timeout=120):
    s.reset_input_buffer()
    s.write(b"BEN?" + op.encode() + struct.pack("<I", len(payload)) + payload)
    fim = time.time() + timeout
    while time.time() < fim:
        l = s.readline()
        if l.startswith(b"@BEN "):
            return json.loads(l[5:])
        if l.startswith(b"@ERR"):
            raise RuntimeError(l.decode().strip())
    raise TimeoutError(op)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--porta", default="/dev/cu.usbmodem2101")
    ap.add_argument("--consultas", type=int, default=300)
    args = ap.parse_args()
    s = serial.Serial(args.porta, 921600, timeout=2)
    time.sleep(0.5)
    res = {}

    # 1. aquecimento (carrega os modelos de rosto)
    jpeg, _ = preparar_jpeg(sorted((RAIZ / "dados" / "lfw").glob("*/*.jpg"))[0])
    for _ in range(3):
        try:
            consultar_emb(s, jpeg, timeout=30)
            break
        except Exception as e:  # noqa: BLE001
            print("aquecimento:", e)

    # 2. correção com a galeria real
    ev = np.load(RAIZ / "dados" / "embeddings" / "placa_mbf.npz")
    emb, nomes, fotos = T.normalizar(ev["emb"].astype(np.float64)), ev["nome"], ev["foto"]
    sp = P.montar_split(nomes, fotos)
    G = emb[sp.galeria]
    tq = T.TurboQuant(512, 4, "mse")
    print(ben(s, "R", tq.pi.astype("<f4").tobytes()))
    print(ben(s, "C", tq.centroides.astype("<f4").tobytes()))
    cod = tq.codigos(G)
    pac = ((cod[:, 0::2] << 4) | cod[:, 1::2]).astype(np.uint8)
    print(ben(s, "Z", struct.pack("<I", len(G))))
    for i in range(0, len(pac), 64):
        r = ben(s, "G", pac[i:i + 64].tobytes())
    print("galeria na placa:", r)
    Gq = T.normalizar(tq.reconstruir(G))
    rng = np.random.default_rng(0)
    Q = np.concatenate([emb[sp.genuinas][rng.permutation(len(sp.genuinas))[:args.consultas // 2]],
                        emb[sp.impostoras][rng.permutation(len(sp.impostoras))[:args.consultas // 2]]])
    iguais, dsim, rot, var = 0, [], [], []
    for q in Q:
        r = ben(s, "Q", q.astype("<f4").tobytes())
        sims = Gq @ q
        j = int(sims.argmax())
        iguais += r["top1"] == j
        dsim.append(abs(r["sim"] - sims[j]))
        rot.append(r["us_rotacao"])
        var.append(r["us_varredura"])
    res["correcao"] = {"consultas": len(Q), "top1_igual": iguais / len(Q), "max_dif_sim": float(max(dsim)),
                       "rotacao_us_mediana": float(np.median(rot)), "varredura_us_mediana_n1665": float(np.median(var))}
    print(res["correcao"])

    # 3. varredura sintética
    res["varredura"] = []
    for n in (1000, 2000, 4000, 6000):
        r = ben(s, "B", struct.pack("<II", n, 3), timeout=600)
        res["varredura"].append(r)
        print(r)

    # 4. capacidade real
    ben(s, "Z", struct.pack("<I", 1))  # libera a galeria de teste
    res["capacidade"] = {}
    for nome, bpe in (("float32", 2048), ("int8", 514), ("tq4", 256), ("tq4+ks2", 290)):
        r = ben(s, "K", struct.pack("<I", bpe), timeout=300)
        res["capacidade"][nome] = r["cadastros"]
        print(nome, r)

    (RAIZ / "resultados" / "e5_placa.json").write_text(json.dumps(res, indent=1))
    with open(RAIZ / "resultados" / "e5_placa.md", "w") as fh:
        c = res["correcao"]
        fh.write("# E5 — bancada no ESP32-S3\n\n## Correção (TurboQuant 4 bits, galeria LFW de 1.665)\n\n")
        fh.write(f"- top-1 igual ao do computador: {100 * c['top1_igual']:.1f}% de {c['consultas']} consultas\n")
        fh.write(f"- maior diferença de similaridade: {c['max_dif_sim']:.2e}\n")
        fh.write(f"- rotação da consulta: {c['rotacao_us_mediana'] / 1000:.1f} ms; varredura de 1.665: "
                 f"{c['varredura_us_mediana_n1665'] / 1000:.1f} ms\n\n")
        fh.write("## Varredura (µs por 1.000 cadastros)\n\n| N | float32 | int8 | TQ 4 bits | KS2 |\n|---|---|---|---|---|\n")
        for r in res["varredura"]:
            f = lambda k: f"{1000 * r[k] / r['n']:.0f}" if r.get(k) else "não coube"  # noqa: E731
            fh.write(f"| {r['n']} | {f('float32_us')} | {f('int8_us')} | {f('tq4_us')} | {f('ks2_us')} |\n")
        fh.write("\n## Capacidade real (cadastros na PSRAM livre, com os modelos carregados)\n\n| Formato | Cadastros |\n|---|---|\n")
        for k, v in res["capacidade"].items():
            fh.write(f"| {k} | {v} |\n")
    print(open(RAIZ / "resultados" / "e5_placa.md").read())


if __name__ == "__main__":
    sys.exit(main())
