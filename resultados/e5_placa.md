# E5 — bancada no ESP32-S3

## Correção (TurboQuant 4 bits, galeria LFW de 1.665)

- top-1 igual ao do computador: 100.0% de 300 consultas
- maior diferença de similaridade: 7.20e-07
- rotação da consulta: 12.2 ms; varredura de 1.665: 33.8 ms

## Varredura (µs por 1.000 cadastros)

| N | float32 | int8 | TQ 4 bits | KS2 |
|---|---|---|---|---|
| 1000 | 23901 | 20022 | 26753 | 1247 |
| 2000 | não coube | 19957 | 26738 | 1185 |
| 4000 | não coube | 19946 | 26739 | 1334 |
| 6000 | não coube | não coube | 26764 | 1332 |

## Capacidade real (cadastros na PSRAM livre, com os modelos carregados)

| Formato | Cadastros |
|---|---|
| float32 | 1344 |
| int8 | 5292 |
| tq4 | 10752 |
| tq4+ks2 | 9408 |
