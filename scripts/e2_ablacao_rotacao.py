#!/usr/bin/env python3
"""Ablação da rotação do TurboQuant-mse no E2 (comitê, rodada 3), nos embeddings da placa (galeria LFW de 1.665).

Compara, com 1 a 4 bits e pontuação por cosseno:
  - rotação densa (a do artigo; matriz d x d, 1 MiB em float32 no firmware);
  - rotação de Hadamard randomizada H D3 H D2 H D1 (a do firmware integrado: 3 x 512 sinais, 192 B);
  - sem rotação: o mesmo dicionário de Lloyd-Max aplicado direto às coordenadas do embedding.
As duas rotações usam as sementes do E2 (0, 1000, 2000; média, comparável à Tab. II) e o desvio entre 10 sementes
(0 a 9000), que mede a variação devida à rotação. O limiar recalibrado e o t_ref seguem o e2_turboquant.py.
[código próprio]

Uso: .venv/bin/python scripts/e2_ablacao_rotacao.py
Saída: resultados/e2_ablacao_rotacao.md e .csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402

SEMENTES = tuple(1000 * s for s in range(10))  # as 3 primeiras são as do E2
N_E2 = 3


def sem_rotacao(x, bits, d=512):
    c = T.lloyd_max_esfera(d, bits)
    idx = np.searchsorted((c[:-1] + c[1:]) / 2, x)
    return c[idx]


def main():
    ev = np.load(RAIZ / "dados" / "embeddings" / "placa_mbf.npz")
    emb, nomes, fotos = T.normalizar(ev["emb"].astype(np.float64)), ev["nome"], ev["foto"]
    sp = P.montar_split(nomes, fotos)
    G, Qg, Qi = emb[sp.galeria], emb[sp.genuinas], emb[sp.impostoras]
    sg, ig = P.top1(Qg, G)
    si, _ = P.top1(Qi, G)
    t_ref = P.avaliar(sg, ig, si, sp, np.inf).t_fpir1

    def medir(Gq):
        Gq = T.normalizar(Gq)
        sg, ig = P.top1(Qg, Gq)
        si, _ = P.top1(Qi, Gq)
        r = P.avaliar(sg, ig, si, sp, t_ref)
        return r.dir_fpir1, r.fpir_t, r.t_fpir1 - t_ref

    linhas = []
    for bits in (1, 2, 3, 4):
        for rot in ("densa", "hadamard"):
            v = np.array([medir(T.TurboQuant(512, bits, "mse", seed=s, rot=rot).reconstruir(G)) for s in SEMENTES])
            linhas.append((bits, f"rotação {rot}", *v[:N_E2].mean(0), v[:, 0].std()))
        linhas.append((bits, "sem rotação", *medir(sem_rotacao(G, bits)), 0.0))
        for l in linhas[-3:]:
            print(f"{l[0]}b {l[1]:18s} DIR@FPIR1% {l[2]:.4f} ± {l[5]:.4f} | FPIR fixo {l[3]:.4f} | Δt {l[4]:+.4f}",
                  flush=True)

    with open(RAIZ / "resultados" / "e2_ablacao_rotacao.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bits", "rotacao", "dir_fpir1", "fpir_t", "delta_t", "dp_dir_fpir1"])
        w.writerows(linhas)
    with open(RAIZ / "resultados" / "e2_ablacao_rotacao.md", "w") as fh:
        fh.write(f"# Ablação da rotação do TurboQuant-mse (cosseno; placa_mbf, galeria 1.665; t_ref = {t_ref:.4f})\n\n"
                 "Rotações: média nas sementes do E2 (0, 1000, 2000; comparável à Tab. II) ± desvio do DIR entre 10 "
                 "sementes. \"Sem rotação\": o mesmo Lloyd-Max direto nas coordenadas.\n\n| Bits | Rotação | DIR@FPIR1% | FPIR fixo | Δt |\n|---|---|---|---|---|\n")
        for b, r, d, f, dt, dp in linhas:
            fh.write(f"| {b} | {r} | {d:.3f}{f' ± {dp:.3f}' if dp else ''} | {100 * f:.1f}% | {dt:+.3f} |\n")


if __name__ == "__main__":
    main()
