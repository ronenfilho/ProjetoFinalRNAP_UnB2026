#!/usr/bin/env python3
"""Intervalos de confiança de 95% (bootstrap percentil, 1.000 reamostragens) para DIR@FPIR1%, DIR e FPIR no limiar
fixo, nos esquemas do E2 (embeddings da placa, galeria LFW) e no E4 com a maior galeria (24.287, distratores DigiFace).
Reamostra as sondas genuínas e as impostoras separadamente, com reposição; t_ref (FPIR 1% do float32 na amostra
completa, N = 1.665) fica fixo. O limiar recalibrado é recalculado em cada reamostragem.
[código próprio]

Uso: .venv/bin/python scripts/ic_bootstrap.py
Saída: resultados/ic_bootstrap.csv e .md
"""
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402

B = 1000


def main():
    ev = np.load(RAIZ / "dados" / "embeddings" / "placa_mbf.npz")
    emb, nomes, fotos = T.normalizar(ev["emb"].astype(np.float64)), ev["nome"], ev["foto"]
    sp = P.montar_split(nomes, fotos)
    G, Qg, Qi = emb[sp.galeria], emb[sp.genuinas], emb[sp.impostoras]
    D = T.normalizar(np.load(RAIZ / "dados" / "embeddings" / "placa_digiface.npz")["emb"].astype(np.float64))
    D = D[np.random.default_rng(0).permutation(len(D))]
    sg, ig = P.top1(Qg, G)
    si, _ = P.top1(Qi, G)
    t_ref = P.avaliar(sg, ig, si, sp, np.inf).t_fpir1
    dim = 512
    esquemas = [("float32", lambda x: x, False), ("int8", T.int8_por_vetor, False),
                ("TQ-mse-1b cos", lambda x: T.TurboQuant(dim, 1, "mse").reconstruir(x), True),
                ("TQ-mse-2b cos", lambda x: T.TurboQuant(dim, 2, "mse").reconstruir(x), True),
                ("TQ-mse-4b cos", lambda x: T.TurboQuant(dim, 4, "mse").reconstruir(x), True),
                ("TQ-prod-1b ip", lambda x: T.TurboQuant(dim, 1, "prod").reconstruir(x), False),
                ("TQ-prod-2b ip", lambda x: T.TurboQuant(dim, 2, "prod").reconstruir(x), False)]
    rng = np.random.default_rng(0)
    bg = rng.integers(0, len(Qg), (B, len(Qg)))
    bi = rng.integers(0, len(Qi), (B, len(Qi)))
    linhas = []
    for nome, f, renorm in esquemas:
        for rotulo, gal, ids in (("N=1.665", G, sp.id_galeria),
                                 ("N=24.287", np.concatenate([G, D]),
                                  np.concatenate([sp.id_galeria, np.array(["__d__"] * len(D))]))):
            if nome == "int8" and rotulo != "N=1.665":
                continue
            Gq = f(gal)
            if renorm:
                Gq = T.normalizar(Gq)
            sg, ig = P.top1(Qg, Gq)
            si, _ = P.top1(Qi, Gq)
            correto = ids[ig] == sp.id_genuinas
            pont = P.avaliar(sg, ig, si, replace(sp, id_galeria=ids), t_ref)
            dirs, dirt, fpt = [], [], []
            for b in range(B):
                c, s, i = correto[bg[b]], sg[bg[b]], si[bi[b]]
                t1 = np.quantile(i, 0.99)
                dirs.append((c & (s > t1)).mean())
                dirt.append((c & (s >= t_ref)).mean())
                fpt.append((i >= t_ref).mean())
            ic = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))  # noqa: E731
            l = {"esquema": nome, "galeria": rotulo, "dir_fpir1": pont.dir_fpir1, "dir_fpir1_ic": ic(dirs),
                 "dir_t": pont.dir_t, "dir_t_ic": ic(dirt), "fpir_t": pont.fpir_t, "fpir_t_ic": ic(fpt)}
            linhas.append(l)
            print(f"{nome:14s} {rotulo:9s} DIR@1% {l['dir_fpir1']:.4f} [{l['dir_fpir1_ic'][0]:.4f}, {l['dir_fpir1_ic'][1]:.4f}]"
                  f" | FPIR@t {l['fpir_t']:.4f} [{l['fpir_t_ic'][0]:.4f}, {l['fpir_t_ic'][1]:.4f}]", flush=True)
    with open(RAIZ / "resultados" / "ic_bootstrap.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["esquema", "galeria", "dir_fpir1", "dir_fpir1_ic_inf", "dir_fpir1_ic_sup", "dir_t", "dir_t_ic_inf",
                    "dir_t_ic_sup", "fpir_t", "fpir_t_ic_inf", "fpir_t_ic_sup"])
        for l in linhas:
            w.writerow([l["esquema"], l["galeria"], l["dir_fpir1"], *l["dir_fpir1_ic"], l["dir_t"], *l["dir_t_ic"],
                        l["fpir_t"], *l["fpir_t_ic"]])
    with open(RAIZ / "resultados" / "ic_bootstrap.md", "w") as fh:
        fh.write(f"# IC 95% por bootstrap ({B} reamostragens das sondas; t_ref = {t_ref:.4f})\n\n"
                 "| Esquema | Galeria | DIR@FPIR1% [IC] | DIR@t_ref [IC] | FPIR@t_ref [IC] |\n|---|---|---|---|---|\n")
        for l in linhas:
            f3 = lambda v, i: f"{v:.3f} [{i[0]:.3f}; {i[1]:.3f}]"  # noqa: E731
            fh.write(f"| {l['esquema']} | {l['galeria']} | {f3(l['dir_fpir1'], l['dir_fpir1_ic'])} | "
                     f"{f3(l['dir_t'], l['dir_t_ic'])} | {f3(l['fpir_t'], l['fpir_t_ic'])} |\n")


if __name__ == "__main__":
    main()
