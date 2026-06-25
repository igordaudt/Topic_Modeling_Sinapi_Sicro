# Tarefa 1 — Exploração do Dataset SINAPI

**Dataset:** `sinapi_texto_jan26.tsv`  
**Script:** `tarefa1_eda_sinapi.py`  
**Modelo de embeddings:** —  
**Data de execução:** 2026-06-25

---

## 1. Características Gerais

| Métrica | Valor |
|---|---|
| Documentos (após filtragem) | **4.851** |
| Documentos descartados (< 5 chars) | 0 |
| Total de tokens | **96.899** |
| Vocabulário único (tokens distintos) | **3.860** |
| Total de caracteres | **430.371** |

> **Pré-processamento aplicado:** lowercase, normalização de espaços (`\n`, `\t`, `\r` → espaço), remoção de espaços múltiplos. Sem remoção de stop words nesta etapa.

---

## 2. Distribuição por Comprimento (Caracteres)

| Estatística | Valor |
|---|---|
| Contagem | 4.851 |
| Média | 88,7 |
| Desvio-padrão | 41,4 |
| Mínimo | 6 |
| Q1 (25%) | 61 |
| Mediana (50%) | 78 |
| Q3 (75%) | 111 |
| Máximo | 311 |

- Documentos com ≤ 30 caracteres: **2,6%** do corpus

---

## 3. Distribuição por Comprimento (Tokens)

| Estatística | Valor |
|---|---|
| Contagem | 4.851 |
| Média | 20,0 |
| Desvio-padrão | 9,2 |
| Mínimo | 1 |
| Q1 (25%) | 14 |
| Mediana (50%) | 18 |
| Q3 (75%) | 24 |
| Máximo | 74 |

---

## 4. Exemplos Extremos

### Documentos mais curtos (por nº de caracteres)

| Código | Chars | Descrição |
|---|---|---|
| 13 | 6 | estopa |
| 11427 | 13 | polvora negra |
| 4222 | 14 | gasolina comum |
| 5330 | 14 | diluente epoxi |
| 2762 | 15 | estopim simples |

### Documentos mais longos (por nº de caracteres)

| Código | Chars | Descrição (truncada) |
|---|---|---|
| 43265 | 311 | luminaria solar led externa, tipo arandela de parede, em aluminio, 16 leds... |
| 40659 | 296 | janela de 6 folhas de correr em madeira cedrinho/angelim comercial/curupixa/c... |
| 40661 | 283 | janela de 6 folhas de correr em madeira pinus/eucalipto/tauari/virola ou equi... |
| 40660 | 280 | janela de 6 folhas de correr em madeira imbuia/cedro arana/cedro rosa ou equi... |
| 39490 | 270 | kit porta pronta de madeira, folha media (nbr 15930) de 600 x 2100 mm ou 700... |

---

## 5. Visualizações Geradas

Arquivo: `tarefa1_distribuicao.png`

- **Histograma de caracteres** — com marcadores de média e mediana
- **Histograma de tokens** — com marcadores de média e mediana
- **Boxplot comparativo** — distribuição de caracteres vs. tokens
- **CDF acumulada** — percentis P25, P50, P75 e P90 de caracteres por documento

---

## 6. Observações

- O corpus SINAPI é composto por descrições técnicas curtas (mediana de 78 chars / 18 tokens), diferente de corpora textuais típicos (artigos, notícias) usados no notebook de referência (20 Newsgroups, com textos muito mais longos).
- A baixa variância no tamanho dos documentos (desvio-padrão = 41 chars) e o vocabulário reduzido (3.860 tokens únicos para 4.851 documentos) indicam que o domínio é altamente especializado e repetitivo — favorável para clusterização por similaridade semântica.
- Apenas 2,6% dos documentos têm ≤ 30 caracteres, portanto a filtragem mínima tem impacto negligenciável.
