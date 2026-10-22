#!/usr/bin/env python3
"""E1 + E2: linha de base float32 e compressão da galeria (TurboQuant e linhas de base) no LFW.

[código próprio]

Para cada esquema, a galeria é comprimida e as consultas ficam em precisão cheia. Pontua-se de duas formas:
  ip  = produto interno <q, x~> com a reconstrução crua (o que o TurboQuant promete preservar)
  cos = cosseno, renormalizando x~ (corrige o encolhimento multiplicativo da norma)
O limiar de referência t_ref é o de FPIR = 1% do float32: mede-se quanto cada esquema desloca esse ponto de
operação (DIR/FPIR no t_ref fixo, sem recalibrar) e o DIR depois de recalibrar o limiar.

Uso: .venv/bin/python scripts/e2_turboquant.py --emb insightface_mbf
Saída: resultados/e2_<emb>.csv e .md
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="insightface_mbf")
    ap.add_argument("--seeds", type=int, default=3, help="sementes da rotação/projeção (média e desvio)")
    args = ap.parse_args()

    d = np.load(RAIZ / "dados" / "embeddings" / f"{args.emb}.npz")
    emb, nomes, fotos = d["emb"].astype(np.float64), d["nome"], d["foto"]
    emb = T.normalizar(emb)
    sp = P.montar_split(nomes, fotos)
    G, Qg, Qi = emb[sp.galeria], emb[sp.genuinas], emb[sp.impostoras]
    dim = emb.shape[1]
    print(f"{args.emb}: {len(emb)} embeddings, d={dim} | galeria {len(G)}, genuínas {len(Qg)}, impostoras {len(Qi)}")

    sg, ig = P.top1(Qg, G)
    si, _ = P.top1(Qi, G)
    base = P.avaliar(sg, ig, si, sp, t_ref=np.inf)
    t_ref = base.t_fpir1
    base = P.avaliar(sg, ig, si, sp, t_ref)
    print(f"float32 (2048 B): {base.linha()}")

    esquemas = [("float32", 4 * dim, lambda x, s: x), ("int8", dim + 2, lambda x, s: T.int8_por_vetor(x))]
    for b in (1, 2, 3, 4):
        esquemas.append((f"SQ-{b}b", int(np.ceil(b * dim / 8)), lambda x, s, b=b: T.sq_uniforme(x, b)))
    esquemas.append(("sinal-1b", dim // 8, lambda x, s: T.sinal(x)))
    for b in (1, 2, 3, 4):
        for modo in ("mse", "prod"):
            if modo == "mse" or b >= 1:
                tq = T.TurboQuant(dim, b, modo)
                esquemas.append((f"TQ-{modo}-{b}b", tq.bytes_por_vetor(),
                                 lambda x, s, b=b, modo=modo: T.TurboQuant(dim, b, modo, seed=s).reconstruir(x)))

    linhas = []
    for nome, nbytes, f in esquemas:
        aleatorio = nome.startswith("TQ")
        for pont in ("ip", "cos"):
            res = []
            for s in range(args.seeds if aleatorio else 1):
                Gq = f(G, 1000 * s)
                if pont == "cos":
                    Gq = T.normalizar(Gq)
                sg, ig = P.top1(Qg, Gq)
                si, _ = P.top1(Qi, Gq)
                res.append(P.avaliar(sg, ig, si, sp, t_ref))
            m = {k: float(np.mean([getattr(r, k) for r in res])) for k in vars(res[0])}
            dp = float(np.std([r.dir_fpir1 for r in res]))
            linhas.append({"esquema": nome, "pontuacao": pont, "bytes": nbytes, **m, "dp_dir_fpir1": dp})
            print(f"{nome:12s} {pont:3s} {nbytes:5d} B: rank-1 {m['rank1']:.4f} | t@1% {m['t_fpir1']:.4f} "
                  f"(Δ {m['t_fpir1'] - t_ref:+.4f}) | DIR@1% {m['dir_fpir1']:.4f}±{dp:.4f} | "
                  f"DIR@t_ref {m['dir_t']:.4f} | FPIR@t_ref {m['fpir_t']:.4f}", flush=True)

    out = RAIZ / "resultados" / f"e2_{args.emb}"
    with open(f"{out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    with open(f"{out}.md", "w") as fh:
        fh.write(f"# E2 — {args.emb} (t_ref = {t_ref:.4f}, limiar de FPIR 1% do float32)\n\n")
        fh.write("| Esquema | Pont. | Bytes | Rank-1 | t@FPIR1% (Δ) | DIR@FPIR1% | DIR@t_ref | FPIR@t_ref |\n")
        fh.write("|---|---|---|---|---|---|---|---|\n")
        for l in linhas:
            fh.write(f"| {l['esquema']} | {l['pontuacao']} | {l['bytes']} | {l['rank1']:.4f} | "
                     f"{l['t_fpir1']:.4f} ({l['t_fpir1'] - t_ref:+.4f}) | {l['dir_fpir1']:.4f} ± {l['dp_dir_fpir1']:.4f} | "
                     f"{l['dir_t']:.4f} | {l['fpir_t']:.4f} |\n")
    print(f"-> {out}.csv / .md")


if __name__ == "__main__":
    sys.exit(main())
