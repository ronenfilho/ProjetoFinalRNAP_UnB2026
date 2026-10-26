"""TurboQuant (Zandieh et al., ICLR 2026) para embeddings unitários, mais as linhas de base de comparação.

[implementação própria a partir da descrição do artigo; não há código oficial usado aqui]

TurboQuant-mse (b bits por dimensão):
  1. rotação aleatória ortogonal fixa Pi (y = Pi x). Para x na esfera unitária de dimensão d, cada coordenada de y
     segue a densidade f(y) ∝ (1 - y^2)^((d-3)/2) em [-1, 1] (concentrada, ~N(0, 1/d)), quase independente das demais;
  2. quantizador escalar de Lloyd-Max ótimo para essa densidade, com 2^b níveis, aplicado coordenada a coordenada;
  3. reconstrução x~ = Pi^T c[idx].
  Minimiza o erro quadrático, mas encolhe a norma: o produto interno estimado fica enviesado para baixo.

TurboQuant-prod (b bits): (b-1) bits de TurboQuant-mse + 1 bit de QJL no resíduo r = x - x~_mse:
  guarda sign(S r) (S gaussiana d x d fixa) e ||r||; reconstrói x~_qjl = sqrt(pi/2)/d * ||r|| * S^T sign(S r).
  O estimador <q, x~_mse + x~_qjl> é não enviesado para o produto interno.

A busca é assimétrica: a consulta fica em precisão cheia e só a galeria é comprimida.
"""

import math

import numpy as np


def lloyd_max_esfera(d, bits, iters=200, grade=200_001):
    """Centróides de Lloyd-Max para a densidade de uma coordenada de um vetor uniforme na esfera S^{d-1}."""
    y = np.linspace(-1, 1, grade)
    logf = (d - 3) / 2 * np.log1p(-np.clip(y * y, 0, 1 - 1e-12))
    f = np.exp(logf - logf.max())
    k = 2 ** bits
    # inicialização pelos quantis
    cdf = np.cumsum(f)
    cdf /= cdf[-1]
    c = np.interp((np.arange(k) + 0.5) / k, cdf, y)
    for _ in range(iters):
        fronteiras = (c[:-1] + c[1:]) / 2
        cel = np.searchsorted(fronteiras, y)
        massa = np.bincount(cel, weights=f, minlength=k)
        soma = np.bincount(cel, weights=f * y, minlength=k)
        novo = soma / np.maximum(massa, 1e-300)
        if np.allclose(novo, c, atol=1e-10):
            break
        c = novo
    return c


def rotacao(d, seed):
    g = np.random.default_rng(seed).standard_normal((d, d))
    q, r = np.linalg.qr(g)
    return q * np.sign(np.diag(r))


def hadamard(d):
    """Matriz de Walsh-Hadamard normalizada (d potência de 2)."""
    h = np.array([[1.0]])
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


def sinais_hadamard(d, seed, n=3):
    """Vetores de sinais (+1/-1) da rotação de Hadamard randomizada; os mesmos usados no firmware."""
    rng = np.random.default_rng(seed + 101)
    return rng.choice([-1.0, 1.0], size=(n, d))


def rotacao_hadamard(d, seed):
    """Rotação ortogonal estruturada H D3 H D2 H D1: no microcontrolador custa 3 FWHT (d log d somas) e guarda só
    3 x d sinais, em vez de uma matriz densa d x d (1 MiB em float32 para d = 512)."""
    h, s = hadamard(d), sinais_hadamard(d, seed)
    m = np.eye(d)
    for i in range(3):
        m = h @ (s[i][:, None] * m)
    return m


class TurboQuant:
    def __init__(self, d, bits, modo="mse", seed=0, rot="densa"):
        assert modo in ("mse", "prod") and rot in ("densa", "hadamard")
        self.d, self.bits, self.modo = d, bits, modo
        self.pi = rotacao(d, seed) if rot == "densa" else rotacao_hadamard(d, seed)
        self.bits_mse = bits if modo == "mse" else bits - 1
        self.centroides = lloyd_max_esfera(d, self.bits_mse) if self.bits_mse > 0 else None
        if modo == "prod":
            self.s = np.random.default_rng(seed + 1).standard_normal((d, d))

    def bytes_por_vetor(self):
        return math.ceil(self.bits * self.d / 8) + (2 if self.modo == "prod" else 0)  # + ||r|| em fp16

    def _mse(self, x):
        if self.centroides is None:
            return np.zeros_like(x)
        y = x @ self.pi.T
        fronteiras = (self.centroides[:-1] + self.centroides[1:]) / 2
        idx = np.searchsorted(fronteiras, y)
        return self.centroides[idx] @ self.pi

    def codigos(self, x):
        """Índices dos centróides por coordenada girada (o que a galeria guarda), uint8 [n, d]."""
        y = x.astype(np.float64) @ self.pi.T
        fronteiras = (self.centroides[:-1] + self.centroides[1:]) / 2
        return np.searchsorted(fronteiras, y).astype(np.uint8)

    def reconstruir(self, x):
        """Quantiza e reconstrói (o que a galeria efetivamente guarda, já decodificado para pontuar)."""
        x = x.astype(np.float64)
        xm = self._mse(x)
        if self.modo == "mse":
            return xm
        r = x - xm
        gama = np.float16(np.linalg.norm(r, axis=1, keepdims=True)).astype(np.float64)
        sinais = np.sign(r @ self.s.T)
        sinais[sinais == 0] = 1
        return xm + math.sqrt(math.pi / 2) / self.d * gama * (sinais @ self.s)


# ---------- linhas de base ----------

def int8_por_vetor(x):
    """int8 simétrico por vetor (escala = max|x|/127). Na placa a saída da rede já é int8: este é o 'sem perda'."""
    esc = np.abs(x).max(axis=1, keepdims=True) / 127
    return np.round(x / esc) * esc


def sq_uniforme(x, bits):
    """Quantização escalar uniforme ingênua, sem rotação: faixa global [-m, m] com m = max|x|, 2^b níveis."""
    m = np.abs(x).max()
    k = 2 ** bits
    passo = 2 * m / k
    idx = np.clip(np.floor((x + m) / passo), 0, k - 1)
    return -m + (idx + 0.5) * passo


def sinal(x):
    """1 bit por dimensão sem rotação (sign hashing), reconstruído como sign(x)/sqrt(d)."""
    s = np.sign(x)
    s[s == 0] = 1
    return s / math.sqrt(x.shape[1])


def normalizar(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)
