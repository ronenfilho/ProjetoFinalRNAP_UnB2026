"""Protocolo de identificação em conjunto aberto no LFW (mesmo desenho da avaliação do porteiro).

[código próprio]

- Galeria: 1ª foto (ordem alfabética) de cada identidade com >= 2 fotos (1.680 identidades).
- Sondas genuínas: demais fotos dessas identidades.
- Sondas impostoras: fotos das identidades com uma única foto (nunca cadastradas).

Para um limiar t sobre a similaridade do mais próximo (top-1):
  DIR(t)  = fração de genuínas com top-1 correto e similaridade >= t   (taxa de identificação)
  FPIR(t) = fração de impostoras com similaridade >= t                (falso aceite)
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Split:
    galeria: np.ndarray      # índices no conjunto de embeddings
    genuinas: np.ndarray
    impostoras: np.ndarray
    id_galeria: np.ndarray   # identidade de cada item da galeria (string)
    id_genuinas: np.ndarray


def montar_split(nomes, fotos):
    ordem = np.lexsort((fotos, nomes))  # por identidade, depois por foto
    nomes_o = nomes[ordem]
    _, ini, cont = np.unique(nomes_o, return_index=True, return_counts=True)
    gal, gen, imp = [], [], []
    for i, c in zip(ini, cont):
        idx = ordem[i:i + c]
        if c >= 2:
            gal.append(idx[0])
            gen.extend(idx[1:])
        else:
            imp.append(idx[0])
    gal, gen, imp = map(np.array, (gal, gen, imp))
    return Split(gal, gen, imp, nomes[gal], nomes[gen])


def top1(consultas, galeria, lote=2048):
    """Similaridade (produto interno) e índice do mais próximo na galeria (em lotes, para galerias grandes)."""
    sims, idx = [], []
    for i in range(0, len(consultas), lote):
        s = consultas[i:i + lote] @ galeria.T
        j = s.argmax(axis=1)
        sims.append(s[np.arange(len(s)), j])
        idx.append(j)
    return np.concatenate(sims), np.concatenate(idx)


@dataclass
class Resultado:
    rank1: float
    t_fpir1: float           # limiar que dá FPIR = 1% neste esquema
    dir_fpir1: float         # DIR nesse limiar (recalibrado)
    dir_t: float             # DIR no limiar fixo de referência
    fpir_t: float            # FPIR no limiar fixo de referência

    def linha(self):
        return (f"rank-1 {self.rank1:.4f} | t@FPIR1% {self.t_fpir1:.4f} | DIR@FPIR1% {self.dir_fpir1:.4f} | "
                f"DIR@t {self.dir_t:.4f} | FPIR@t {self.fpir_t:.4f}")


def avaliar(sim_gen, idx_gen, sim_imp, split, t_ref):
    correto = split.id_galeria[idx_gen] == split.id_genuinas
    t1 = float(np.quantile(sim_imp, 0.99))
    return Resultado(
        rank1=float(correto.mean()),
        t_fpir1=t1,
        dir_fpir1=float((correto & (sim_gen > t1)).mean()),
        dir_t=float((correto & (sim_gen >= t_ref)).mean()),
        fpir_t=float((sim_imp >= t_ref).mean()),
    )


def curva(sim_gen, idx_gen, sim_imp, split, limiares):
    correto = split.id_galeria[idx_gen] == split.id_genuinas
    dir_ = np.array([(correto & (sim_gen >= t)).mean() for t in limiares])
    fpir = np.array([(sim_imp >= t).mean() for t in limiares])
    return dir_, fpir
