"""Kernel probabilístico KS2 para teste de limiar de ângulo (Lu, Xiao e Ishikawa, ICLR 2026) e a linha de base SimHash.

[implementação própria a partir do artigo (arXiv 2505.20274, Eq. (3) e Algs. 1 e 2); o código C++ oficial
(github.com/KejingLu-810/KS) não foi usado]

KS2(q, v) = <Hq, Z_S(Hv)> / A_S(Hv)
  H      rotação aleatória fixa (d x d)
  S      configuração de m pontos por nível, em L níveis de dimensão d' = d/L (estilo PQ), normas 1/sqrt(L)
  Z_S(x) ponto de S com maior produto interno com x (por nível); A_S(x) = <x, Z_S(x)> ("ângulo de referência")
Indexação: cada cadastro guarda L índices (log2 m bits cada) e A (fp16). Consulta: tabela T[l, j] = <(Hq)_l, u_j^l>,
e a estimativa custa L consultas à tabela e uma divisão por item, contra d multiplicações do produto interno exato.
Lemma 4.3: KS2 é "sensível a ângulo" (como LSH): se <q, v> >= cos θ, P[KS2 >= cos θ] >= 0,5.

Configurações de S:
  pol  (Alg. 2) cruzes-politopo rotacionados (2d' vértices cada), escolhendo entre R sorteios o de maior J~(S, N)
  sym  (Alg. 1) m/2 pontos aleatórios e seus antípodas

Linha de base (projeção gaussiana, citada no artigo): SimHash com b bits, ângulo estimado por pi * Hamming / b.
"""

import math

import numpy as np

from .turboquant import rotacao


def _cruz_politopo_rotacionado(dl, rng):
    h = rotacao(dl, int(rng.integers(1 << 31)))
    return np.concatenate([h, -h])  # 2d' vértices


def config_pol(dl, m, R=20, n_amostra=20000, seed=0):
    rng = np.random.default_rng(seed)
    amostra = rng.standard_normal((n_amostra, dl))
    amostra /= np.linalg.norm(amostra, axis=1, keepdims=True)
    melhor, j_melhor = None, -1
    for _ in range(R):
        partes, n = [], 0
        while n < m:
            p = _cruz_politopo_rotacionado(dl, rng)
            if n + len(p) > m:  # completa com pares antípodas do próximo politopo
                falta = (m - n) // 2
                p = np.concatenate([p[:falta], p[dl:dl + falta]])
            partes.append(p)
            n += len(p)
        s = np.concatenate(partes)
        j = (amostra @ s.T).max(axis=1).mean()  # J~(S, N): cosseno médio do ângulo de referência
        if j > j_melhor:
            melhor, j_melhor = s, j
    return melhor, j_melhor


def config_sym(dl, m, seed=0):
    g = np.random.default_rng(seed).standard_normal((m // 2, dl))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return np.concatenate([g, -g])


class KS2:
    def __init__(self, d, L, m, config="pol", seed=0):
        assert d % L == 0
        self.d, self.L, self.m, self.dl = d, L, m, d // L
        self.h = rotacao(d, seed + 7)
        rng = np.random.default_rng(seed + 11)
        if config == "pol":
            base, self.J = config_pol(self.dl, m, seed=seed)
            # cada nível usa a configuração base girada por uma rotação própria (Alg. 2, passos 9-11)
            self.S = np.stack([base @ rotacao(self.dl, int(rng.integers(1 << 31))).T for _ in range(L)])
        else:
            self.S = np.stack([config_sym(self.dl, m, seed=int(rng.integers(1 << 31))) for _ in range(L)])
            self.J = None
        self.S /= math.sqrt(L)  # normas 1/sqrt(L): o vetor concatenado Z_S tem norma 1

    def bytes_por_vetor(self):
        return math.ceil(self.L * math.log2(self.m) / 8) + 2  # índices + A em fp16

    def _blocos(self, x):
        return (x @ self.h.T).reshape(len(x), self.L, self.dl)

    def indexar(self, V):
        """Códigos (L índices) e A de cada cadastro."""
        b = self._blocos(V)
        prod = np.einsum("nld,lmd->nlm", b, self.S)
        idx = prod.argmax(axis=2)
        A = np.take_along_axis(prod, idx[..., None], axis=2)[..., 0].sum(axis=1)
        return idx.astype(np.uint16), np.float16(A).astype(np.float64)

    def estimar(self, Q, idx, A):
        """KS2(q, v) para todas as consultas x todos os cadastros: [nq, n]."""
        T = np.einsum("qld,lmd->qlm", self._blocos(Q), self.S)  # tabela por consulta
        est = np.zeros((len(Q), len(idx)))
        for l in range(self.L):
            est += T[:, l, :][:, idx[:, l]]
        return est / A[None, :]


class SimHash:
    def __init__(self, d, bits, seed=0):
        self.bits = bits
        self.w = np.random.default_rng(seed + 3).standard_normal((bits, d))

    def bytes_por_vetor(self):
        return self.bits // 8

    def indexar(self, V):
        return (V @ self.w.T) > 0

    def estimar(self, Q, cod_v):
        cq = (Q @ self.w.T) > 0
        ham = _ham_lotes(cq, cod_v)
        return np.cos(np.pi * ham / self.bits)


def _ham_lotes(cq, cv, lote=64):
    out = np.empty((len(cq), len(cv)))
    a = cv.astype(np.float32)
    for i in range(0, len(cq), lote):
        b = cq[i:i + lote].astype(np.float32)
        # Hamming = |b| + |a| - 2 b·a
        out[i:i + lote] = b.sum(1)[:, None] + a.sum(1)[None, :] - 2 * b @ a.T
    return out
