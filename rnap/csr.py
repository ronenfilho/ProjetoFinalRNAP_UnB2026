"""Cabeça de representação esparsa no estilo CSR/CSRv2 (Guo et al., ICLR 2026) sobre embeddings faciais congelados.

[implementação própria a partir da descrição do artigo; o código oficial (github.com/Y-Research-SBU/CSRv2) não foi
copiado. Adaptação declarada: a rede base (MobileFaceNet int8 da placa) fica CONGELADA, só a cabeça é treinada,
porque o modelo embarcado não pode ser reajustado.]

Arquitetura (autoencoder esparso TopK):
  z  = TopK( ReLU( W_enc (x - b_pre) + b_enc ), k )     h neurônios latentes, só k ativos
  x^ = W_dec z + b_pre
A galeria guarda só os k pares (índice, valor) de z; a busca usa o cosseno entre códigos esparsos.

Perdas (CSR + CSRv2):
  - reconstrução com k e com 4k ativos (a de 4k com peso 1/8), como no CSR;
  - AuxK: neurônios "mortos" (sem ativar há muitos passos) reconstroem o resíduo, para reativá-los;
  - contrastiva supervisionada (SupCon) sobre os códigos z normalizados, com a identidade como rótulo (CSRv2);
  - k-annealing (CSRv2): k começa grande e cai geometricamente até o alvo, estabilizando a esparsidade.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def topk_ativacao(pre, k):
    v, i = pre.topk(k, dim=-1)
    return torch.zeros_like(pre).scatter_(-1, i, F.relu(v))


class CabecaCSR(nn.Module):
    def __init__(self, d=512, h=2048):
        super().__init__()
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.enc = nn.Linear(d, h)
        self.dec = nn.Linear(h, d, bias=False)
        with torch.no_grad():  # inicialização amarrada (decoder = encoder transposto), comum em SAEs TopK
            w = torch.randn(h, d)
            w /= w.norm(dim=1, keepdim=True)
            self.enc.weight.copy_(w)
            self.dec.weight.copy_(w.T)
            self.enc.bias.zero_()

    def pre(self, x):
        return self.enc(x - self.b_pre)

    def codificar(self, x, k):
        return topk_ativacao(self.pre(x), k)

    def decodificar(self, z):
        return self.dec(z) + self.b_pre


def supcon(z, y, temp=0.07):
    """Contrastiva supervisionada (Khosla et al., 2020) sobre códigos normalizados."""
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temp
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = (y[:, None] == y[None, :]) & ~eye
    sim = sim.masked_fill(eye, -1e9)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    npos = pos.sum(1)
    ok = npos > 0
    return -((logp * pos).sum(1)[ok] / npos[ok]).mean()


def amostrador_pk(rotulos, p, k_por_id, rng):
    """Lotes com P identidades x K fotos (só identidades com >= 2 fotos), para a SupCon ter positivos."""
    por_id = {}
    for i, r in enumerate(rotulos):
        por_id.setdefault(r, []).append(i)
    ids = [r for r, v in por_id.items() if len(v) >= 2]
    while True:
        escolhidos = rng.choice(len(ids), size=min(p, len(ids)), replace=False)
        lote = []
        for j in escolhidos:
            v = por_id[ids[j]]
            lote.extend(rng.choice(v, size=min(k_por_id, len(v)), replace=False))
        yield np.array(lote)


def treinar(x, rotulos, k_alvo, h=2048, passos=3000, p=64, k_por_id=4, lr=1e-3, beta_supcon=1.0,
            alfa_aux=1 / 32, k0=128, frac_anneal=0.6, seed=0, device="cpu", log=None):
    """Treina a cabeça. x: float32 [N, d] (normalizados); rotulos: identidade de cada linha."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    modelo = CabecaCSR(d, h).to(device)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    X = torch.tensor(x, dtype=torch.float32, device=device)
    _, y_int = np.unique(rotulos, return_inverse=True)
    Y = torch.tensor(y_int, device=device)
    passos_sem_ativar = torch.zeros(h, device=device)
    gerador = amostrador_pk(rotulos, p, k_por_id, rng)
    t_anneal = int(passos * frac_anneal)
    for t in range(passos):
        # k-annealing geométrico de k0 até k_alvo
        if t < t_anneal and k0 > k_alvo:
            k = max(k_alvo, round(k0 * (k_alvo / k0) ** (t / t_anneal)))
        else:
            k = k_alvo
        idx = torch.tensor(next(gerador), device=device)
        xb, yb = X[idx], Y[idx]
        pre = modelo.pre(xb)
        z = topk_ativacao(pre, k)
        z4 = topk_ativacao(pre, min(4 * k, h))
        rec = F.mse_loss(modelo.decodificar(z), xb)
        rec4 = F.mse_loss(modelo.decodificar(z4), xb)
        # AuxK: neurônios sem ativar há > 200 passos tentam explicar o resíduo
        passos_sem_ativar += 1
        passos_sem_ativar[(z > 0).any(0)] = 0
        mortos = passos_sem_ativar > 200
        aux = torch.zeros((), device=device)
        if mortos.any():
            kaux = min(2 * k, int(mortos.sum()))
            pre_m = pre.masked_fill(~mortos, -1e9)
            za = topk_ativacao(pre_m, kaux)
            residuo = (xb - modelo.decodificar(z)).detach()
            aux = F.mse_loss(modelo.dec(za), residuo)
        con = supcon(z, yb)
        perda = rec + rec4 / 8 + alfa_aux * aux + beta_supcon * con
        opt.zero_grad()
        perda.backward()
        opt.step()
        with torch.no_grad():  # colunas do decoder com norma unitária (padrão em SAEs)
            modelo.dec.weight /= modelo.dec.weight.norm(dim=0, keepdim=True).clamp_min(1e-8)
        if log and (t % 500 == 0 or t == passos - 1):
            log(f"    passo {t:5d} k={k:3d} rec {rec.item():.5f} supcon {con.item():.3f} "
                f"mortos {int(mortos.sum())}/{h}")
    modelo.eval()
    return modelo


def codigos_int8(modelo, x, k, device="cpu"):
    """Códigos esparsos da galeria/consulta com os valores ativos quantizados em int8 por vetor (o que se guarda)."""
    with torch.no_grad():
        z = modelo.codificar(torch.tensor(x, dtype=torch.float32, device=device), k).cpu().numpy()
    esc = z.max(axis=1, keepdims=True) / 127
    esc[esc == 0] = 1
    return np.round(z / esc) * esc


def bytes_por_vetor(k, h):
    """k índices (ceil(log2 h) bits, arredondado para bytes inteiros) + k valores int8 + escala fp16."""
    return k * (math.ceil(math.log2(h) / 8) + 1) + 2
