#!/usr/bin/env python3
"""E5b: busca completa na placa (filtro KS2 + etapa exata TurboQuant 4 bits) e capacidade com a sobrecarga fixa.

[código próprio]

Corrige dois pontos levantados pelo comitê de avaliação (comite/ata-sintese.md, itens A, C e J):
  1. Pipeline ponta a ponta medido NA PLACA, com dados reais: galeria de 5.000 cadastros (LFW 1.665 + 3.335
     distratores DigiFace extraídos na mesma placa), rotação da consulta (compartilhada entre TurboQuant e KS2),
     montagem da tabela KS2 da consulta, filtro KS2 (estimativa >= tau) e etapa exata TurboQuant 4 bits nos
     sobreviventes. Cada resposta é conferida contra o mesmo pipeline calculado no computador, e o tempo total é
     comparado com a varredura exaustiva TurboQuant 4 bits na mesma galeria.
  2. Capacidade com a memória fixa de cada formato realmente alocada: float32 e int8 sem nada; TurboQuant 4 bits com
     a rotação (1 MiB); TurboQuant 4 bits + KS2 com a rotação compartilhada e as tabelas do KS2 (512 KiB). O estado da
     bancada é liberado antes ('L').

tau é calibrado no computador numa metade das consultas (99% dos pares com similaridade exata >= t_ref passam) e
as consultas medidas na placa vêm da outra metade.

Uso: .venv/bin/python scripts/e5b_pipeline_placa.py [--porta /dev/cu.usbmodem2101]
Saída: resultados/e5b_placa.json e .md
"""

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import serial

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))
from rnap import ks2 as K  # noqa: E402
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402
from e5_bancada_placa import ben  # noqa: E402
from extrair_embeddings_placa import consultar as consultar_emb, preparar_jpeg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--porta", default="/dev/cu.usbmodem2101")
    ap.add_argument("--n-distratores", type=int, default=3335)
    ap.add_argument("--consultas", type=int, default=300)
    args = ap.parse_args()
    s = serial.Serial(args.porta, 921600, timeout=2)
    time.sleep(0.5)
    jpeg, _ = preparar_jpeg(sorted((RAIZ / "dados" / "lfw").glob("*/*.jpg"))[0])
    for _ in range(3):  # aquecimento: carrega os modelos de rosto (memória livre realista)
        try:
            consultar_emb(s, jpeg, timeout=30)
            break
        except Exception as e:  # noqa: BLE001
            print("aquecimento:", e)

    ev = np.load(RAIZ / "dados" / "embeddings" / "placa_mbf.npz")
    emb, nomes, fotos = T.normalizar(ev["emb"].astype(np.float64)), ev["nome"], ev["foto"]
    sp = P.montar_split(nomes, fotos)
    G, Qg, Qi = emb[sp.galeria], emb[sp.genuinas], emb[sp.impostoras]
    sg, ig = P.top1(Qg, G)
    si, _ = P.top1(Qi, G)
    t_ref = P.avaliar(sg, ig, si, sp, np.inf).t_fpir1
    D = T.normalizar(np.load(RAIZ / "dados" / "embeddings" / "placa_digiface.npz")["emb"].astype(np.float64))
    D = D[np.random.default_rng(0).permutation(len(D))][:args.n_distratores]
    gal = np.concatenate([G, D])
    n = len(gal)

    tq = T.TurboQuant(512, 4, "mse")
    ks = K.KS2(512, 32, 256, "pol")
    ks.h = tq.pi  # rotação compartilhada: uma só rotação da consulta na placa
    idx, A = ks.indexar(gal)
    cod = tq.codigos(gal)
    pac = ((cod[:, 0::2] << 4) | cod[:, 1::2]).astype(np.uint8)
    Gq = T.normalizar(tq.reconstruir(gal))

    # consultas: metade A calibra tau, metade B vai para a placa
    rng = np.random.default_rng(1)
    Q = np.concatenate([Qg[rng.permutation(len(Qg))[:1500]], Qi[rng.permutation(len(Qi))[:1500]]])
    a = rng.random(len(Q)) < 0.5
    QA, QB = Q[a], Q[~a]
    estA = ks.estimar(QA, idx, A)
    tau = float(np.quantile(estA[(QA @ gal.T) >= t_ref], 0.01))
    QB = QB[rng.permutation(len(QB))[:args.consultas]]
    estB = ks.estimar(QB, idx, A)
    print(f"galeria {n} | t_ref {t_ref:.4f} | tau {tau:.4f}")

    print(ben(s, "L"))
    print(ben(s, "R", tq.pi.astype("<f4").tobytes()))
    print(ben(s, "C", tq.centroides.astype("<f4").tobytes()))
    print(ben(s, "S", ks.S.astype("<f4").tobytes()))
    print(ben(s, "Z", struct.pack("<I", n)))
    for i in range(0, n, 64):
        r = ben(s, "G", pac[i:i + 64].tobytes())
    print("galeria TQ:", r)
    reg = np.concatenate([idx.astype(np.uint8), A.astype("<f4")[:, None].view(np.uint8)], axis=1)
    for i in range(0, n, 256):
        r = ben(s, "H", reg[i:i + 256].tobytes())
    print("códigos KS2:", r)

    linhas = []
    for qi, q in enumerate(QB):
        rf = ben(s, "F", q.astype("<f4").tobytes() + struct.pack("<f", tau))
        rq = ben(s, "Q", q.astype("<f4").tobytes())
        sob = np.where(estB[qi] >= tau)[0]
        sims = Gq[sob] @ q
        j = int(sob[sims.argmax()]) if len(sob) else -1
        linhas.append({"top1_placa": rf["top1"], "top1_pc": j, "sob_placa": rf["sobreviventes"], "sob_pc": int(len(sob)),
                       "sim_placa": rf["sim"], "sim_pc": float(sims.max()) if len(sob) else -2.0,
                       "top1_exaustivo": rq["top1"], **{k: rf[k] for k in rf if k.startswith("us_")},
                       "us_exaustivo": rq["us_rotacao"] + rq["us_varredura"]})
    L = linhas
    res = {"n": n, "tau": tau, "t_ref": t_ref, "consultas": len(L),
           "top1_igual_pc": float(np.mean([l["top1_placa"] == l["top1_pc"] for l in L])),
           "sobreviventes_igual_pc": float(np.mean([l["sob_placa"] == l["sob_pc"] for l in L])),
           "top1_igual_exaustivo": float(np.mean([l["top1_placa"] == l["top1_exaustivo"] for l in L])),
           "sobreviventes_media": float(np.mean([l["sob_placa"] for l in L])),
           "max_dif_sim": float(max(abs(l["sim_placa"] - l["sim_pc"]) for l in L if l["top1_pc"] >= 0))}
    for k in ("us_rotacao", "us_tabela", "us_filtro", "us_exata", "us_total", "us_exaustivo"):
        res[k + "_mediana"] = float(np.median([l[k] for l in L]))
    print({k: v for k, v in res.items()})

    print(ben(s, "L"))
    cap = {}
    for nome, bpe, fixo in (("float32", 2048, 0), ("int8", 514, 0), ("tq4", 256, 512 * 512 * 4),
                            ("tq4+ks2", 256 + 34, 512 * 512 * 4 + 32 * 256 * 16 * 4)):
        r = ben(s, "K", struct.pack("<II", bpe, fixo), timeout=300)
        cap[nome] = r["cadastros"]
        print(nome, r)
    res["capacidade"] = cap
    (RAIZ / "resultados" / "e5b_placa.json").write_text(json.dumps({"resumo": res, "consultas": L}, indent=1))
    with open(RAIZ / "resultados" / "e5b_placa.md", "w") as fh:
        fh.write(f"# E5b — busca completa na placa e capacidade com sobrecarga fixa\n\n")
        fh.write(f"Galeria de {n} cadastros (LFW + distratores DigiFace), {len(L)} consultas reais, tau = {tau:.4f}.\n\n")
        fh.write("## Correção\n\n")
        fh.write(f"- top-1 do pipeline na placa = top-1 do mesmo pipeline no PC: {100 * res['top1_igual_pc']:.1f}%\n")
        fh.write(f"- sobreviventes do filtro iguais aos do PC: {100 * res['sobreviventes_igual_pc']:.1f}%"
                 f" (média de {res['sobreviventes_media']:.1f} de {n})\n")
        fh.write(f"- top-1 com filtro = top-1 da varredura exaustiva TQ-4b na placa: {100 * res['top1_igual_exaustivo']:.1f}%\n")
        fh.write(f"- maior diferença de similaridade placa x PC: {res['max_dif_sim']:.2e}\n\n")
        fh.write("## Tempo por consulta na placa (mediana, ms)\n\n| Etapa | ms |\n|---|---|\n")
        for k, rot in (("us_rotacao", "rotação da consulta (512x512)"), ("us_tabela", "tabela KS2 da consulta"),
                       ("us_filtro", f"filtro KS2 ({n} cadastros)"), ("us_exata", "etapa exata TQ-4b (sobreviventes)"),
                       ("us_total", "**total com filtro**"), ("us_exaustivo", "**varredura exaustiva TQ-4b (rotação + todos)**")):
            fh.write(f"| {rot} | {res[k + '_mediana'] / 1000:.1f} |\n")
        fh.write("\n## Capacidade (PSRAM livre, modelos carregados, reserva de 1,5 MB, sobrecarga fixa alocada)\n\n"
                 "| Formato | Sobrecarga fixa | Cadastros | Ganho |\n|---|---|---|---|\n")
        fixos = {"float32": "—", "int8": "—", "tq4": "rotação 1 MiB", "tq4+ks2": "rotação 1 MiB + tabelas KS2 512 KiB"}
        for k, v in cap.items():
            fh.write(f"| {k} | {fixos[k]} | {v} | {v / cap['float32']:.1f}× |\n")
    print(open(RAIZ / "resultados" / "e5b_placa.md").read())


if __name__ == "__main__":
    sys.exit(main())
