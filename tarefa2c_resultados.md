# Tarefa 2 — Experimento (c): Diferentes Abordagens de Pré-processamento

**Dataset:** `sinapi_texto_jan26.tsv`  
**Script:** `tarefa2c_preprocessing.py`  
**Modelo de embeddings:** `paraphrase-multilingual-MiniLM-L12-v2` (cache `sinapi_embeddings.npy`)  
**Data de execução:** 2026-06-25

---

## 1. Design do Experimento

**Variável explorada:** abordagem de pré-processamento do texto antes da extração de palavras-chave (c-TF-IDF).

**Controle de fairness — o que permanece IDÊNTICO nos 3 experimentos:**
- Embeddings cacheados (`sinapi_embeddings.npy`)
- Algoritmo de clustering: HDBSCAN com `min_cluster_size=20`
- Redução de dimensionalidade: UMAP com `random_state=42`

Consequência: clustering, número de tópicos e outliers são **idênticos** entre os experimentos. A diferença observada é **exclusivamente** na qualidade das palavras-chave geradas pelo c-TF-IDF.

**O que varia:**

| Experimento | Limpeza do texto | CountVectorizer |
|---|---|---|
| **Baseline** | Lowercase + normalização de espaços | Padrão (unigrama, `min_df=2`) |
| **+ Stop Words PT** | Baseline + remoção de stop words PT (NLTK, 207 palavras) | `stop_words=SW_PT`, `min_df=2` |
| **+ Custom + Bigramas** | Baseline + stop PT + stop words domínio SINAPI + remove números puros + remove tokens de 1 char | `stop_words=SW_PT∪SW_SINAPI`, `ngram_range=(1,2)`, `min_df=3` |

**Stop words customizadas SINAPI (SW_SINAPI) incluem:**
- Preposições/artigos: `para, com, em, de, do, da, dos, das, no, na, ...`
- Verbos genéricos de fornecimento: `fornecimento, instalacao, execucao, colocacao, aplicacao, montagem, ...`
- Adjetivos genéricos: `tipo, simples, completo, equivalente, outros, inclusive, exceto, ...`

**Métricas de qualidade das palavras-chave (calculadas sobre o top-10 de todos os tópicos):**

| Métrica | O que mede | Direção desejada |
|---|---|---|
| **Contaminação** | % de top-10 palavras que são stop words ou números puros | Minimizar |
| **Comprimento médio** | Nº médio de chars nas top-5 palavras (palavras de conteúdo são mais longas) | Maximizar |
| **Diversidade** | Proporção de palavras únicas no top-5 entre todos os tópicos | Maximizar |

---

## 2. Tabela Comparativa

| Experimento | Tópicos | Outliers | % Outliers | Diversidade | Compr. médio | Contaminação | Tempo (s) |
|---|---|---|---|---|---|---|---|
| **Baseline** | 86 | 864 | 17,8% | 0,751 | 6,21 chars | **15,5%** | 23,9 |
| **+ Stop Words PT** | 86 | 864 | 17,8% | 0,756 | 6,30 chars | 13,5% | 5,9 |
| **+ Custom + Bigramas** | 86 | 864 | 17,8% | **0,781** | **8,11 chars** | **3,3%** | 6,3 |

> Tópicos e outliers idênticos confirmam que o clustering não foi afetado — apenas a representação textual mudou.

---

## 3. Top-10 Tópicos por Experimento

### Baseline

| Tópico | Docs | Palavras representativas |
|---|---|---|
| T0 | 173 | potencia, kg, motor, capacidade, peso, cv, sobre |
| T1 | 154 | mensalista, horista, auxiliar, obra, civil, carpinteiro, obras |
| T2 | 143 | agua, predial, cpvc, quente, soldavel, te, fria |
| T3 | 142 | caixa, corrugado, passagem, coletora, dimensoes, parede, drywall |
| T4 | 106 | concreto, armado, fundo, 050, interno, elemento, altura |
| T5 | 105 | fita, rolo, espessura, piso, nas, duas, plastica |
| T6 | 105 | galvanizada, tela, arame, aco, galvanizado, malha, num |
| T7 | 103 | torneira, lavatorio, louca, plastico, boia, sifao, convencional |
| T8 | 74 | luva, fria, predial, agua, soldavel, correr, cpvc |
| T9 | 72 | madeira, marco, equivalente, dobradicas, pronta, 2100, regiao |

### + Stop Words PT

| Tópico | Docs | Palavras representativas |
|---|---|---|
| T0 | 173 | potencia, kg, motor, cv, capacidade, peso, sobre |
| T1 | 154 | mensalista, horista, auxiliar, obra, civil, carpinteiro, obras |
| T2 | 143 | cpvc, predial, agua, quente, soldavel, fria, reducao |
| T3 | 142 | corrugado, caixa, passagem, coletora, dimensoes, parede, drywall |
| T4 | 106 | concreto, armado, fundo, 050, interno, elemento, modelo |
| T5 | 105 | fita, rolo, espessura, piso, duas, plastica, faces |
| T6 | 105 | galvanizada, tela, arame, bwg, malha, corte, galvanizado |
| T7 | 103 | torneira, lavatorio, louca, plastico, boia, sifao, convencional |
| T8 | 74 | luva, fria, predial, agua, correr, soldavel, cpvc |
| T9 | 72 | madeira, marco, equivalente, dobradicas, pronta, 2100, eucalipto |

### + Custom + Bigramas

| Tópico | Docs | Palavras representativas |
|---|---|---|
| T0 | 173 | potencia, kg, cv, capacidade, peso, **potencia cv**, inclui |
| T1 | 154 | mensalista, horista, auxiliar, civil, **horista auxiliar**, argamassa, pintor |
| T2 | 143 | **mm agua**, cpvc, predial, **agua quente**, agua, **reducao pvc**, quente |
| T3 | 142 | corrugado, caixa, **coletora esgoto**, **rede coletora**, coletora, dimensoes, parede |
| T4 | 106 | concreto, armado, **concreto armado**, fundo, 10, interno, altura |
| T5 | 105 | fita, rolo, **espessura mm**, espessura, piso, **duas faces**, duas |
| T6 | 105 | galvanizada, **aco galvanizado**, tela, arame, malha, **mm diametro**, **comprimento mm** |
| T7 | 103 | torneira, lavatorio, louca, plastico, **louca branca**, convencional, haste |
| T8 | 74 | **predial luva**, luva, **fria predial**, **agua fria**, fria, predial, agua |
| T9 | 72 | madeira, pronta, regiao, kit, folha, capa, nucleo |

> Bigramas destacados em **negrito**: expressões compostas que emergem apenas com `ngram_range=(1,2)`.

---

## 4. Visualizações Geradas

Arquivo: `tarefa2c_preprocessing.png`

- **Nº de tópicos** — idêntico nos 3 (confirma isolamento da variável)
- **Contaminação por stop words/números** — redução progressiva
- **Comprimento médio das top-5 palavras** — aumento com pré-processamento
- **Diversidade do vocabulário** — melhora com pré-processamento
- **% de outliers** — idêntico nos 3
- **Distribuição de tamanho dos tópicos** — curva sobreposta dos 3 experimentos

---

## 5. Análise e Conclusões

### Efeito da remoção de stop words PT (Exp 1 → 2)

A remoção de stop words PT reduziu a contaminação de **15,5% para 13,5%** e aumentou marginalmente o comprimento médio (6,21 → 6,30 chars). O impacto foi modesto porque as stop words PT de fato já apareciam pouco nas top-10 palavras — o c-TF-IDF já as penaliza por sua alta frequência global. O ganho mais concreto é o surgimento de palavras mais discriminativas: no T2, `te` (de "te de redução") é substituído por `reducao`, mais informativo.

### Efeito do pré-processamento customizado + bigramas (Exp 2 → 3)

Este experimento produziu as maiores mudanças:

- **Contaminação**: de 13,5% para **3,3%** — redução de 4x. Palavras como `nas`, `num`, `sobre`, `das` desaparecem completamente das palavras-chave.
- **Comprimento médio**: de 6,30 para **8,11 chars** — indicador de que palavras de conteúdo técnico (mais longas) dominam as representações.
- **Diversidade**: de 0,756 para **0,781** — tópicos mais distintos entre si.
- **Bigramas**: emergência de expressões compostas altamente informativas para o domínio SINAPI:
  - `concreto armado` (T4) — expressão técnica indivisível
  - `agua quente` vs `agua fria` (T2 e T8) — distinção que unigrama não captura
  - `coletora esgoto`, `rede coletora` (T3) — especificidade de sistema de esgoto
  - `horista auxiliar`, `louca branca`, `aco galvanizado` — pares técnicos recorrentes

### Trade-off identificado

O Exp 3 introduz mais riscos: bigramas muito específicos podem fragmentar tópicos ou criar palavras-chave que parecem redundantes (`agua quente` + `agua fria` + `mm agua` no T2 indicam possível sobreposição semântica). A escolha de `min_df=3` ajuda, mas ajuste adicional pode ser necessário.

### Conclusão

**O pré-processamento customizado com bigramas (Exp 3) gera as palavras-chave de maior qualidade** para o corpus SINAPI: menos ruído, maior especificidade técnica e expressões compostas que refletem melhor a linguagem do setor de construção civil. Para uso em produção, recomenda-se refinar a lista `SW_SINAPI` iterativamente com base nas palavras-chave emergentes de cada rodada.

---

## 6. Referências dos Scripts

| Tarefa | Script | Resultados |
|---|---|---|
| 2a — `min_topic_size` | `tarefa2a_min_topic_size.py` | `tarefa2a_resultados.md` |
| 2b — clustering | `tarefa2b_clustering.py` | `tarefa2b_resultados.md` |
| 2c — pré-processamento | `tarefa2c_preprocessing.py` | `tarefa2c_resultados.md` (este arquivo) |
