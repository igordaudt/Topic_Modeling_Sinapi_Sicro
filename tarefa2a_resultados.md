# Tarefa 2 — Experimento (a): Variação de `min_topic_size` no BERTopic

**Dataset:** `sinapi_texto_jan26.tsv`  
**Script:** `tarefa2a_min_topic_size.py`  
**Modelo de embeddings:** `paraphrase-multilingual-MiniLM-L12-v2` (SBERT multilingue)  
**Shape dos embeddings:** (4.851, 384)  
**Data de execução:** 2026-06-25

---

## 1. Configuração do Experimento

**Variável explorada:** `min_topic_size` — número mínimo de documentos que um cluster precisa ter para ser considerado um tópico. Documentos em clusters menores que esse limiar são marcados como outliers (tópico `-1`).

**Valores testados:** 5, 20, 50

**Demais parâmetros:** padrão do BERTopic (`calculate_probabilities=False`)  
**Pré-processamento:** idêntico à Tarefa 1 (lowercase, normalização de espaços)

---

## 2. Tabela Comparativa

| `min_topic_size` | Tópicos | Outliers (tópico -1) | % Outliers | Média docs/tópico | Tempo (s) |
|---|---|---|---|---|---|
| **5** | 351 | 414 | 8,5% | 12,6 | 27,4 |
| **20** | 82 | 768 | 15,8% | 49,8 | 2,6 |
| **50** | 23 | 1.657 | 34,2% | 138,9 | 2,5 |

---

## 3. Top-10 Tópicos por Experimento

### `min_topic_size = 5` (351 tópicos)

| Tópico | Docs | Palavras representativas |
|---|---|---|
| 0 | 57 | hp, operacional, maximo, peso, potencia, sobre |
| 1 | 51 | pedra, granito, cm2, equivalentes, outros, frete |
| 2 | 48 | vidro, incolor, colocacao, temperado, liso, la |
| 3 | 41 | cega, condulete, aluminio, roscavel, lr, tampa |
| 4 | 39 | encargos, complementares, familia, coletado, epi |
| 5 | 35 | zincado, soberba, chata, fenda, parafuso, bola |
| 6 | 34 | tinta, premium, acrilica, esmalte, sintetico, latex |
| 7 | 34 | vergalhao, ca50, ca25, cortado, transferencia, dobrado |
| 8 | 32 | fbk, 6136, estrutural, mpa, bloco, 19 |
| 9 | 32 | maquina, fechadura, inox, chave, incluindo, testa |

### `min_topic_size = 20` (82 tópicos)

| Tópico | Docs | Palavras representativas |
|---|---|---|
| 0 | 192 | tela, aco, galvanizada, malha, soldada, chapa |
| 1 | 192 | pex, torneira, quentefria, inst, conexao, plastico |
| 2 | 188 | tubo, corrugado, caixa, encaixe, esgoto, passagem |
| 3 | 170 | potencia, hp, kg, motor, capacidade, cv |
| 4 | 141 | mensalista, horista, auxiliar, ajudante, tecnico, obra |
| 5 | 130 | agua, te, quente, predial, soldavel, cpvc |
| 6 | 112 | concreto, armado, pocos, septicas, fossas, sumidouros |
| 7 | 103 | 250v, 10a, montado, modulo, conjunto, modulos |
| 8 | 84 | valvula, bronze, retencao, pn16, nbr5648, crivos |
| 9 | 74 | fita, rolo, 120, adesiva, cimenticia, regua |

### `min_topic_size = 50` (23 tópicos)

| Tópico | Docs | Palavras representativas |
|---|---|---|
| 0 | 569 | mm, aco, diametro, cm, em, comprimento |
| 1 | 228 | agua, predial, soldavel, pvc, fria, cpvc |
| 2 | 217 | tensao, tripolar, cabo, corrente, 250v, categoria |
| 3 | 207 | potencia, hp, kg, motor, capacidade, cv |
| 4 | 192 | ferro, bsp, galvanizado, rosca, reducao, de |
| 5 | 189 | pex, torneira, inst, quentefria, conexao, plastico |
| 6 | 172 | tubo, caixa, esgoto, encaixe, corrugado, dimensoes |
| 7 | 142 | mensalista, horista, auxiliar, ajudante, tecnico, obra |
| 8 | 139 | vidro, lampada, luminaria, sem, led, e27 |
| 9 | 132 | incendio, mangueira, bombeamento, engate, costura, rapido |

---

## 4. Visualizações Geradas

Arquivo: `tarefa2a_comparacao.png`

- **Nº de tópicos encontrados** por valor de `min_topic_size` (barras)
- **% de outliers** por valor de `min_topic_size` (barras)
- **Média de docs/tópico** por valor de `min_topic_size` (barras)
- **Distribuição do tamanho dos tópicos** (rank × contagem) — um gráfico por experimento

---

## 5. Análise e Conclusões

### `min_topic_size = 5` — alta granularidade
- 351 tópicos muito específicos, cada um com ~13 documentos em média.
- Os tópicos refletem categorias bastante detalhadas do catálogo (ex: tipo de vidro, tipo de vergalhão, tipo de condulete).
- Menor taxa de outliers (8,5%), mas difícil de interpretar em escala: 351 tópicos é excessivo para análise humana.
- Tempo de execução significativamente maior (27,4s) pelo custo do HDBSCAN com clusters pequenos.

### `min_topic_size = 20` — equilíbrio
- 82 tópicos com grupos semanticamente coerentes e reconhecíveis como famílias do SINAPI (tubulações, elétrica, mão de obra, estrutura de concreto).
- Outliers moderados (15,8%) — aceitável para um corpus de descrições curtas e técnicas.
- Tempo de execução rápido (2,6s após embeddings).
- **Configuração recomendada** para este corpus.

### `min_topic_size = 50` — baixa granularidade
- Apenas 23 tópicos muito abrangentes. O maior tópico (569 docs) agrega itens com medidas (`mm`, `cm`, `diametro`) de categorias distintas — perda de especificidade.
- Alta taxa de outliers (34,2%): 1 em cada 3 documentos não é atribuído a nenhum tópico.
- Inadequado para um catálogo técnico onde distinções finas têm valor operacional.

### Trade-off identificado

```
min_topic_size menor  →  mais tópicos  →  menos outliers  →  mais granular  →  mais tempo
min_topic_size maior  →  menos tópicos →  mais outliers   →  mais genérico  →  mais rápido
```

Para o SINAPI, o `min_topic_size=20` oferece o melhor equilíbrio entre interpretabilidade e cobertura do corpus.
