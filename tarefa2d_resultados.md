# Tarefa 2 — Experimento (d): BERTopic vs LDA vs NMF

**Dataset:** `sinapi_texto_jan26.tsv`  
**Script:** `tarefa2d_bertopic_vs_lda_nmf.py`  
**Modelo de embeddings:** `paraphrase-multilingual-MiniLM-L12-v2` (cache `sinapi_embeddings.npy`)  
**Data de execução:** 2026-06-25

---

## 1. Configuração do Experimento

**Métodos comparados:**

| Método | Paradigma | Base representacional | Nº de tópicos |
|---|---|---|---|
| **BERTopic** | Clustering denso | Embeddings contextuais (SBERT) + UMAP + HDBSCAN + c-TF-IDF | 86 (automático) |
| **LDA** | Modelo probabilístico | Bag-of-words (CountVectorizer) | 50 (fixo) |
| **NMF** | Fatoração de matrizes | TF-IDF (TfidfVectorizer) | 50 (fixo) |

**Pré-processamento:** idêntico ao melhor resultado da Tarefa 2c — remoção de stop words PT + customizadas SINAPI + tokens numéricos puros.  
**Vocabulário compartilhado para NPMI:** 1.605 termos (CountVectorizer, `min_df=3`, `max_df=0.95`).

**Métricas:**

| Métrica | Descrição | Direção |
|---|---|---|
| **NPMI** | Normalized PMI médio entre pares de top-10 palavras no corpus próprio (≡ C_UCI) | Maximizar |
| **Diversidade** | Proporção de palavras únicas no top-10 entre todos os tópicos | Maximizar |
| **Perplexidade** | Verossimilhança do modelo LDA nos dados de treino (apenas LDA) | Minimizar |
| **Outliers** | Documentos não atribuídos a nenhum tópico (apenas BERTopic/HDBSCAN) | — |

> **Nota sobre NPMI:** gensim não compila no Python 3.14 (C extension incompatível). A implementação manual usa a mesma fórmula: `NPMI(wi, wj) = PMI(wi, wj) / -log(P(wi, wj))`, média sobre todos os pares do top-10 de cada tópico. Equivalente ao `coherence='c_uci'` do gensim.

---

## 2. Tabela Comparativa

| Método | Tópicos | Outliers | % Outliers | NPMI | Diversidade | Tempo (s) |
|---|---|---|---|---|---|---|
| **BERTopic** | 86 | 864 | 17,8% | 0,2676 | 0,6535 | 28,2 |
| **LDA** | 50 | 0 | 0,0% | **-0,0853** | **0,9320** | 64,2 |
| **NMF** | 50 | 0 | 0,0% | **0,3218** | 0,7000 | **2,5** |

---

## 3. Top-10 Tópicos por Método

### BERTopic (86 tópicos — exibe os 10 maiores)

| Tópico | Docs | Palavras representativas |
|---|---|---|
| T0 | 173 | potencia, kg, cv, capacidade, peso, **potencia cv**, inclui |
| T1 | 154 | mensalista, horista, auxiliar, civil, **horista auxiliar**, argamassa, pintor |
| T2 | 143 | **mm agua**, cpvc, predial, **agua quente**, agua, **reducao pvc**, quente |
| T3 | 142 | corrugado, caixa, **coletora esgoto**, **rede coletora**, coletora, dimensoes, parede |
| T4 | 106 | concreto, armado, **concreto armado**, fundo, 10, interno, altura |
| T5 | 105 | fita, rolo, **espessura mm**, espessura, piso, **duas faces**, duas |
| T6 | 105 | galvanizada, **aco galvanizado**, tela, arame, malha, **mm diametro**, comprimento mm |
| T7 | 103 | torneira, lavatorio, louca, plastico, **louca branca**, convencional, haste |
| T8 | 74 | **predial luva**, luva, **fria predial**, **agua fria**, fria, predial, agua |
| T9 | 72 | madeira, pronta, regiao, kit, folha, capa, nucleo |

> Bigramas em **negrito**: emergem da configuração `ngram_range=(1,2)` da Tarefa 2c.

### LDA — n_topics=50 (10 de maior peso no corpus)

| Tópico | Peso | Palavras representativas |
|---|---|---|
| T42 | 323,1 | rosca, ferro, galvanizado, reducao, bsp, luva, bucha |
| T14 | 318,7 | graus, agua, mm, soldavel, predial, curva, joelho |
| T6  | 291,5 | mm, diametro, espessura, metalico, piso, dimensoes, ponta |
| T10 | 279,5 | mm, dn, tubo, nbr, esgoto, agua, predial |
| T18 | 262,6 | aco, galvanizado, comprimento, carbono, diametro, branca, zincado |
| T37 | 210,4 | pvc, flexivel, cabo, mm2, cobre, antichama, bwf |
| T7  | 178,5 | tampa, eletroduto, cor, m2, telha, roscavel, condulete |
| T11 | 166,4 | cm, 10, virola, regiao, madeira, 60, angelim |
| T28 | 159,3 | anel, concreto, cm, bloco, vedacao, estrutural, mpa |
| T8  | 137,5 | mm, chapa, eletrocalha, solda, 16, haste, suporte |

### NMF — n_components=50 (10 de maior peso no corpus)

| Tópico | Peso | Palavras representativas |
|---|---|---|
| T1  | 64,1 | ferro, bsp, galvanizado, rosca, niple, reducao, femea |
| T20 | 31,7 | mensalista, operador, auxiliar, ajudante, pintor, tecnico, motorista |
| T15 | 31,2 | reducao, bucha, rosca, longa, aluminio, nylon, curta |
| T36 | 30,1 | potencia, capacidade, inclui, hp, m3, motor, cv |
| T49 | 29,4 | vidro, incolor, liso, reservatorio, litros, fibra, temperado |
| T35 | 27,5 | vedacao, ceramico, vazado, tijolo, furos, bloco, alvenaria |
| T8  | 26,6 | bwf, antichama, isolacao, cobre, mm2, condutor, pvc |
| T41 | 25,3 | kg, tubo, costura, schedule, nbr, carbono, classe |
| T43 | 25,0 | polido, prego, cabeca, aco, inox, 11, maquina |
| T14 | 25,0 | luva, roscavel, rigido, correr, pvc, eletroduto, predial |

---

## 4. Visualizações Geradas

Arquivo: `tarefa2d_bertopic_vs_lda_nmf.png`

- **Coerência NPMI** por método (barras)
- **Diversidade de tópicos** por método (barras)
- **Nº de tópicos** por método (barras)
- **Tempo de execução** por método (barras)
- **Distribuição de tamanho dos tópicos BERTopic** (barras por rank)
- **Peso relativo por tópico** LDA vs NMF (curvas sobrepostas)

---

## 5. Análise e Conclusões

### Coerência NPMI — NMF > BERTopic >> LDA

```
NMF      :  0.3218  ← melhor
BERTopic :  0.2676
LDA      : -0.0853  ← único com NPMI negativo
```

O NPMI **negativo do LDA** indica que as palavras dentro de cada tópico co-ocorrem **menos** do que seria esperado ao acaso — resultado característico de LDA aplicado a textos curtos. Com apenas 18 tokens por documento em média, não há co-ocorrência suficiente para estimar as distribuições palavra-documento com precisão. O LDA pressupõe documentos longos para sua inferência variacional convergir bem.

O **NMF supera o BERTopic em NPMI** porque a fatoração TF-IDF captura diretamente palavras que co-ocorrem nos mesmos itens do catálogo, sem a penalidade dos 17,8% de outliers do HDBSCAN.

### Diversidade — LDA > NMF > BERTopic

```
LDA      :  0.9320  ← mais diverso
NMF      :  0.7000
BERTopic :  0.6535  ← menos diverso
```

A alta diversidade do LDA (0,93) é parcialmente um artefato de tópicos ruidosos: quando os tópicos são incoerentes (NPMI -0,08), as palavras aparecem de forma mais aleatória, inflando artificialmente a diversidade. A diversidade do BERTopic (0,65) é menor porque os tópicos são compactos e específicos — muitas palavras altamente discriminativas se repetem entre tópicos vizinhos (ex: `agua`, `predial` aparecem em T2 e T8).

### Qualidade qualitativa dos tópicos

| Critério | BERTopic | NMF | LDA |
|---|---|---|---|
| Especificidade técnica | Alta (`louca branca`, `aco galvanizado`) | Média | Baixa (`mm` domina vários tópicos) |
| Bigramas informativos | Sim (`concreto armado`, `agua quente`) | Não | Não |
| Separação semântica | Boa (T2 = instalação hídrica quente; T8 = luva fria) | Razoável | Fraca (T14 mistura `agua` com `graus` e `curva`) |
| Tópicos genéricos/ruidosos | Poucos (17,8% viram outlier) | Alguns | Muitos (`mm` aparece em T6, T10, T8) |

### Tempo de execução

- **NMF é o mais rápido** (2,5s) — solução fechada via SVD.
- **BERTopic** demora 28s (dominado por UMAP+HDBSCAN; embeddings já estavam cacheados).
- **LDA é o mais lento** (64s) — algoritmo iterativo de inferência variacional.

### Trade-offs e recomendações

| Cenário | Recomendação |
|---|---|
| Exploração rápida, sem GPU, textos curtos | **NMF** (rápido, NPMI razoável, sem configuração complexa) |
| Máxima qualidade semântica, tópicos interpretáveis | **BERTopic** (bigramas, separação fina, detecta automaticamente k) |
| Análise probabilística / inferência bayesiana | **LDA** (desde que os textos sejam longos o suficiente — **não recomendado para SINAPI**) |

**Conclusão geral:** Para o corpus SINAPI (descrições técnicas curtas em português), **BERTopic e NMF superam LDA** de forma clara. BERTopic produz os tópicos semanticamente mais ricos graças aos embeddings contextuais e bigramas, enquanto NMF é uma alternativa sólida e muito mais rápida quando embeddings não estão disponíveis ou o ambiente não suporta transformers.

---

## 6. Referências dos Scripts

| Tarefa | Script | Resultados |
|---|---|---|
| 2a — `min_topic_size` | `tarefa2a_min_topic_size.py` | `tarefa2a_resultados.md` |
| 2b — clustering | `tarefa2b_clustering.py` | `tarefa2b_resultados.md` |
| 2c — pré-processamento | `tarefa2c_preprocessing.py` | `tarefa2c_resultados.md` |
| 2d — BERTopic vs LDA vs NMF | `tarefa2d_bertopic_vs_lda_nmf.py` | `tarefa2d_resultados.md` (este arquivo) |
