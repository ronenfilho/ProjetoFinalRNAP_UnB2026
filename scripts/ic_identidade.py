#!/usr/bin/env python3
"""IC 95% por bootstrap de identidades e IC da diferença pareada (comitê, rodada 3), no E2 (embeddings da placa,
galeria LFW de 1.665).

O ic_bootstrap.py reamostra fotos; aqui as sondas genuínas são reamostradas por **identidade** (bootstrap em
grupos: as fotos de uma pessoa entram ou saem juntas). As impostoras já são uma foto por identidade, então a
reamostragem delas é a mesma. Em cada reamostragem, todos os esquemas usam os mesmos índices, o que dá o IC da
**diferença pareada** de DIR@FPIR1% em relação ao float32.

Também mede o efeito de calibrar o limiar nas mesmas impostoras que medem o FPIR: em 200 divisões aleatórias das
impostoras ao meio, o limiar de FPIR 1% é calculado numa metade e o DIR e o FPIR são medidos com ele na outra.
[código próprio]

Uso: .venv/bin/python scripts/ic_identidade.py
Saída: resultados/ic_identidade.md e .csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from rnap import protocolo as P  # noqa: E402
from rnap import turboquant as T  # noqa: E402

B = 1000
DIVISOES = 200


def main():
    ev = np.load(RAIZ / "dados" / "embeddings" / "placa_mbf.npz")
    emb, nomes, fotos = T.normalizar(ev["emb"].astype(np.float64)), ev["nome"], ev["foto"]
    sp = P.montar_split(nomes, fotos)
    G, Qg, Qi = emb[sp.galeria], emb[sp.genuinas], emb[sp.impostoras]
    dim = 512
    esquemas = [("float32", lambda x: x, False),
                ("TQ-mse-3b cos", lambda x: T.TurboQuant(dim, 3, "mse").reconstruir(x), True),
                ("TQ-mse-4b cos", lambda x: T.TurboQuant(dim, 4, "mse").reconstruir(x), True),
                ("TQ-prod-1b ip", lambda x: T.TurboQuant(dim, 1, "prod").reconstruir(x), False)]
    pont = {}
    for nome, f, renorm in esquemas:
        Gq = f(G)
        if renorm:
            Gq = T.normalizar(Gq)
        sg, ig = P.top1(Qg, Gq)
        si, _ = P.top1(Qi, Gq)
        pont[nome] = (sp.id_galeria[ig] == sp.id_genuinas, sg, si)

    rng = np.random.default_rng(0)
    ids, grupo = np.unique(sp.id_genuinas, return_inverse=True)
    membros = [np.flatnonzero(grupo == g) for g in range(len(ids))]
    amostras = []
    for _ in range(B):
        esc = rng.integers(0, len(ids), len(ids))
        amostras.append((np.concatenate([membros[g] for g in esc]), rng.integers(0, len(Qi), len(Qi))))

    def dir_fpir1(c, s, i):
        t1 = np.quantile(i, 0.99)
        return (c & (s > t1)).mean()

    boot = {n: np.array([dir_fpir1(c[a], s[a], i[b]) for a, b in amostras]) for n, (c, s, i) in pont.items()}
    ic = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))  # noqa: E731

    meio = len(Qi) // 2
    dividir = [rng.permutation(len(Qi)) for _ in range(DIVISOES)]
    linhas = []
    for nome, (c, s, i) in pont.items():
        d_cal, f_cal = [], []
        for p in dividir:
            a, b = p[:meio], p[meio:]
            t1 = np.quantile(i[a], 0.99)
            d_cal.append((c & (s > t1)).mean())
            f_cal.append((i[b] > t1).mean())
        dif = boot[nome] - boot["float32"]
        linhas.append({"esquema": nome, "dir": dir_fpir1(c, s, i), "ic": ic(boot[nome]),
                       "dif": float(dir_fpir1(c, s, i) - dir_fpir1(*pont["float32"])), "dif_ic": ic(dif),
                       "dir_holdout": float(np.mean(d_cal)), "fpir_holdout": float(np.mean(f_cal)),
                       "fpir_holdout_ic": ic(f_cal)})
        l = linhas[-1]
        print(f"{nome:14s} DIR {l['dir']:.4f} [{l['ic'][0]:.4f}; {l['ic'][1]:.4f}] | dif {l['dif']:+.4f} "
              f"[{l['dif_ic'][0]:+.4f}; {l['dif_ic'][1]:+.4f}] | FPIR fora da calibração {l['fpir_holdout']:.4f}",
              flush=True)

    with open(RAIZ / "resultados" / "ic_identidade.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["esquema", "dir_fpir1", "ic_inf", "ic_sup", "dif_float32", "dif_ic_inf", "dif_ic_sup",
                    "dir_holdout", "fpir_holdout", "fpir_holdout_ic_inf", "fpir_holdout_ic_sup"])
        for l in linhas:
            w.writerow([l["esquema"], l["dir"], *l["ic"], l["dif"], *l["dif_ic"], l["dir_holdout"],
                        l["fpir_holdout"], *l["fpir_holdout_ic"]])
    with open(RAIZ / "resultados" / "ic_identidade.md", "w") as fh:
        fh.write(f"# IC 95% por bootstrap de identidades ({B} reamostragens; {len(ids)} identidades genuínas, "
                 f"{len(Qi)} impostoras) e diferença pareada contra o float32\n\n"
                 "Limiar recalibrado (FPIR 1%) recalculado em cada reamostragem. \"Fora da calibração\": limiar em "
                 f"metade das impostoras, medido na outra metade ({DIVISOES} divisões).\n\n"
                 "| Esquema | DIR@FPIR1% [IC 95%] | Diferença vs float32 [IC 95%] | DIR fora da calibração | "
                 "FPIR fora da calibração [IC] |\n|---|---|---|---|---|\n")
        for l in linhas:
            fh.write(f"| {l['esquema']} | {l['dir']:.3f} [{l['ic'][0]:.3f}; {l['ic'][1]:.3f}] | "
                     f"{l['dif']:+.3f} [{l['dif_ic'][0]:+.3f}; {l['dif_ic'][1]:+.3f}] | {l['dir_holdout']:.3f} | "
                     f"{100 * l['fpir_holdout']:.2f}% [{100 * l['fpir_holdout_ic'][0]:.2f}; "
                     f"{100 * l['fpir_holdout_ic'][1]:.2f}] |\n")


if __name__ == "__main__":
    main()
