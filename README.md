# ProjetoFinalRNAP_UnB2026

Projeto final de **Redes Neurais e Aprendizado Profundo** (PPGI0034/PPMEC0070, UnB, 2026/2) — Ronen R. S. Filho.

**Galerias biométricas comprimidas na borda:** quantização e esparsificação de embeddings faciais para
identificação em conjunto aberto em microcontroladores (ESP32-S3).

Pergunta: até que ponto embeddings faciais podem ser comprimidos (TurboQuant, cabeça esparsa no estilo CSRv2)
mantendo a taxa de identificação (DIR) com no máximo 1% de falso aceite (FPIR) no LFW, e quanto isso amplia a
galeria e acelera a busca num ESP32-S3 (com o filtro de ângulo KS2)?

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `rnap/protocolo.py` | Protocolo de identificação em conjunto aberto no LFW (galeria, sondas genuínas e impostoras, DIR/FPIR) |
| `rnap/turboquant.py` | TurboQuant-mse/prod (implementação própria a partir do artigo) e linhas de base (int8, SQ uniforme, sinal) |
| `rnap/csr.py` | Cabeça esparsa TopK no estilo CSR/CSRv2 (reconstrução, AuxK, SupCon, k-annealing) sobre o backbone congelado |
| `rnap/ks2.py` | Kernel KS2 de teste de limiar de ângulo (cruzes-politopo/antípodas) e a linha de base SimHash |
| `resultados/` | Tabelas (`.md`/`.csv`), logs e `figuras/` de todos os experimentos |

O firmware usado na coleta dos embeddings e na bancada da placa (`coleta_serial.cpp`, `bancada.cpp`,
`galeria_tq.cpp`) fica no repositório do protótipo do porteiro, `ronenfilho/ppmec0166-porteiro-iot`
(`firmware/s3-porteiro/main/`). Ele é citado só como referência: todos os resultados do artigo podem ser
conferidos a partir das tabelas e logs em `resultados/`. Commits do firmware citados no artigo:

| Commit | Papel |
|---|---|
| `3128c10` | Medição da capacidade da galeria em float32 no firmware (1.279 cadastros) |
| `b77b0ef` | Rota de coleta de embeddings pela USB (E0) |
| `b0c418c` | Bancada no ESP32-S3: correção, varredura e capacidade (E5) |
| `ec91b16` | Busca completa na placa e capacidade com a memória fixa de cada formato (E5b) |
| `9a3d531` | Galeria TurboQuant 4 bits com rotação de Hadamard integrada ao firmware |

## Experimentos e scripts

| Exp. | O que mede | Script | Resultado |
|---|---|---|---|
| E0 | Embeddings do LFW extraídos no ESP32-S3 pela USB (e da DigiFace-1M para treino/distratores) | `scripts/extrair_embeddings_placa.py` | `dados/embeddings/` (fora do git) |
| — | Backbone de referência no PC (MobileFaceNet do InsightFace) | `scripts/extrair_embeddings_insightface.py` | idem |
| E1/E2 | Linha de base e compressão da galeria (TurboQuant, int8, SQ, sinal) | `scripts/e2_turboquant.py` | `resultados/e2_*.md` |
| E2 | Ablação da rotação (densa × Hadamard × sem rotação) | `scripts/e2_ablacao_rotacao.py` | `resultados/e2_ablacao_rotacao.md` |
| E3 | Cabeça esparsa CSR: validação cruzada por identidade, DigiFace + LFW, varredura do peso da SupCon | `scripts/e3_csr.py`, `scripts/e3b_csr_digiface.py`, `scripts/e3_diagnostico_*.py` | `resultados/e3*.md`, `e3_*.log` |
| E4 | Escala da galeria com distratores e pré-filtro KS2 × SimHash | `scripts/e4_escala_filtro.py` | `resultados/e4_*.md` |
| E5 | Bancada na placa: correção, varredura por formato | `scripts/e5_bancada_placa.py` | `resultados/e5_placa.md` |
| E5b | Busca completa na placa (rotação + tabela KS2 + filtro + exata TQ-4b) e capacidade com sobrecarga fixa | `scripts/e5b_pipeline_placa.py`, `scripts/e5b_decisoes.py` | `resultados/e5b_placa.md` |
| — | Intervalos de confiança de 95% (bootstrap por foto) | `scripts/ic_bootstrap.py` | `resultados/ic_bootstrap.md` |
| — | IC 95% por identidade, diferença pareada e FPIR fora da calibração | `scripts/ic_identidade.py` | `resultados/ic_identidade.md` |
| — | Figuras (inclui a do deslocamento do limiar, `fig_e3_delta_t`) | `scripts/figuras_e2.py`, `scripts/figuras_e3_e4_e5.py` | `resultados/figuras/` |
| — | Parâmetros do TurboQuant para o firmware (sinais da Hadamard e centroides) | `scripts/gerar_parametros_firmware.py` | cabeçalho C |

## Reprodução

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt   # versões usadas nos experimentos (Python 3.12)
.venv/bin/python scripts/extrair_embeddings_insightface.py        # backbone de referência (sem placa)
.venv/bin/python scripts/extrair_embeddings_placa.py               # placa na USB, firmware do porteiro
.venv/bin/python scripts/extrair_embeddings_placa.py --pasta dados/digiface --saida placa_digiface --amostra 30000 --margem 224
.venv/bin/python scripts/e2_turboquant.py --emb placa_mbf
.venv/bin/python scripts/e3_csr.py --emb placa_mbf --folds 5 --passos 5000 --ks 16,32,64 --extra placa_digiface
.venv/bin/python scripts/e4_escala_filtro.py
.venv/bin/python scripts/e5b_pipeline_placa.py && .venv/bin/python scripts/e5b_decisoes.py
.venv/bin/python scripts/e2_ablacao_rotacao.py
.venv/bin/python scripts/ic_bootstrap.py && .venv/bin/python scripts/ic_identidade.py
.venv/bin/python scripts/figuras_e2.py && .venv/bin/python scripts/figuras_e3_e4_e5.py
```

Os scripts que falam com a placa usam `--porta /dev/cu.usbmodem2101` por padrão; a porta muda por máquina.

### Dados

Nenhum dado é versionado. Estrutura esperada em `dados/`:

```
dados/lfw/<Pessoa>/<Pessoa>_0001.jpg                 # LFW original, 13.233 fotos
dados/digiface/<identidade>/<n>.png                   # DigiFace-1M, parte de 5 fotos por identidade
dados/embeddings/*.npz                                # gerado pelos extratores (emb, nome, foto)
```

- **LFW:** `lfw.tgz` do espelho no figshare usado pelo scikit-learn
  (<https://ndownloader.figshare.com/files/5976018>), extraído em `dados/lfw/`.
- **DigiFace-1M:** <https://github.com/microsoft/DigiFace1M>, arquivos da parte de 5 fotos por identidade
  (`subjects_100000-133332_5_imgs_*.zip`), extraídos em `dados/digiface/`; os scripts sorteiam 6.000 identidades.

Os embeddings ficam em `dados/` e **não são versionados** (dados biométricos derivados). A DigiFace-1M é usada sob a
licença de pesquisa não comercial da Microsoft (R-UDA).

## Referências (ICLR 2026)

- ZANDIEH, A. et al. TurboQuant: online vector quantization with near-optimal distortion rate. ICLR, 2026.
- GUO, L. et al. CSRv2: unlocking ultra-sparse embeddings. ICLR, 2026.
- LU, K.; XIAO, C.; ISHIKAWA, Y. Probabilistic kernel function for fast angle testing. ICLR, 2026.
