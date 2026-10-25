# E5b — busca completa na placa e capacidade com sobrecarga fixa

Galeria de 5000 cadastros (LFW + distratores DigiFace), 300 consultas reais, tau = 0.3917.

## Correção

- top-1 do pipeline na placa = top-1 do mesmo pipeline no PC: 100.0%
- sobreviventes do filtro iguais aos do PC: 100.0% (média de 1.7 de 5000)
- top-1 com filtro = top-1 da varredura exaustiva TQ-4b na placa: 56.3%
- maior diferença de similaridade placa x PC: 8.13e-07

## Tempo por consulta na placa (mediana, ms)

| Etapa | ms |
|---|---|
| rotação da consulta (512x512) | 12.2 |
| tabela KS2 da consulta | 8.1 |
| filtro KS2 (5000 cadastros) | 6.2 |
| etapa exata TQ-4b (sobreviventes) | 0.0 |
| **total com filtro** | 26.6 |
| **varredura exaustiva TQ-4b (rotação + todos)** | 113.8 |

## Capacidade (PSRAM livre, modelos carregados, reserva de 1,5 MB, sobrecarga fixa alocada)

| Formato | Sobrecarga fixa | Cadastros | Ganho |
|---|---|---|---|
| float32 | — | 1856 | 1.0× |
| int8 | — | 7308 | 3.9× |
| tq4 | rotação 1 MiB | 10752 | 5.8× |
| tq4+ks2 | rotação 1 MiB + tabelas KS2 512 KiB | 7616 | 4.1× |

## Concordância de decisão (aceitar + identidade, limiar t_ref = 0.4413)

- decisão com filtro KS2 = decisão da varredura exaustiva TQ-4b: 100.0% de 300 consultas (141 genuínas, 159 impostoras)
- aceitos: 129 com filtro x 129 na exaustiva
- o "top-1 igual ao exaustivo" mais baixo vem das consultas em que o filtro não deixa ninguém passar (rejeição direta), nas quais o top-1 exaustivo também ficaria abaixo do limiar
