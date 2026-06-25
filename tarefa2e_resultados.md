# Tarefa 2 — Experimento (e): Comparação de Datasets — SINAPI vs SICRO

**Script:** `tarefa2e_datasets.py`  
**Modelo de embeddings:** `paraphrase-multilingual-MiniLM-L12-v2`  
**Data de execução:** 2026-06-25

---

## 1. Os dois datasets

| Sistema | Descrição | Órgão gestor | Domínio |
|---|---|---|---|
| **SINAPI** | Sistema Nacional de Pesquisa de Custos e Índices da Construção Civil | CEF / IBGE | Edificações (residencial, comercial, industrial) |
| **SICRO** | Sistema de Custos Referenciais de Obras | DNIT | Infraestrutura rodoviária (pavimentos, pontes, túneis, drenagem) |

A comparação é naturalmente motivada: ambos são catálogos técnicos de insumos/serviços da construção civil brasileira, em português, com descrições curtas — mas cobrem domínios de engenharia distintos. A hipótese é que os tópicos gerados refletirão vocabulários e agrupamentos semânticos muito diferentes.

---

## 2. EDA Comparativa

| Métrica | SINAPI | SICRO |
|---|---|---|
| Documentos | **4.851** | 1.693 |
| Total de tokens (pós-preprocessamento) | **47.962** | 11.082 |
| Vocabulário único | **4.568** | 1.158 |
| Comprimento mediano (chars, texto original) | 78 | 62 |
| Comprimento máximo (chars) | 311 | 180 |
| Tokens medianos (pós-preprocessamento) | 9 | 6 |
| Tokens máximos | 37 | 16 |

O SICRO é ~3x menor e seus itens são mais curtos — descrições de materiais e insumos de infraestrutura tendem a ser mais concisas (ex: `Aço CA 50`, `Brita 0`).

### Sobreposição de vocabulário

| Grupo | Termos |
|---|---|
| Exclusivo SINAPI | 4.088 |
| **Compartilhado** | **480** (8,4% do total) |
| Exclusivo SICRO | 678 |

**Apenas 480 termos são compartilhados** entre os dois catálogos — evidência forte de que os domínios são semânticamente separados, apesar de ambos pertencerem ao setor de construção civil.

### Termos exclusivos mais frequentes

**SINAPI** (edificações):
`aco, agua, predial, pvc, diametro, soldavel, graus, tampa, curva, reducao, bsp, eletroduto, espessura, comprimento`

**SICRO** (rodoviário):
`metálica, aço, corrugada, similar, múltipla, mp, cordoalhas, vão, metálico, epóxi, chumbadores, seção, amv, estais, tunnel, liner, esférico, tensão, bainha`

> **Nota de codificação:** o SINAPI foi gerado originalmente em ASCII maiúsculo (sem acentos), enquanto o SICRO usa Unicode com acentos. Após `lower()`, os termos SINAPI ficam sem acento (`aco`, `agua`) e os do SICRO mantêm os acentos (`aço`, `água`). Isso afeta a comparação do vocabulário compartilhado: `aco` (SINAPI) e `aço` (SICRO) são o mesmo insumo, mas tratados como palavras distintas. Em um pipeline de produção, a normalização unicode (`unicodedata.normalize`) deveria ser aplicada antes da comparação.

---

## 3. Pipeline BERTopic

**Configuração idêntica para os dois corpus:**

| Parâmetro | Valor |
|---|---|
| Modelo de embeddings | `paraphrase-multilingual-MiniLM-L12-v2` |
| UMAP | `n_components=5, metric=cosine, random_state=42` |
| HDBSCAN `min_cluster_size` | **10** (adaptado ao corpus menor; valor igual para comparação justa) |
| CountVectorizer | `stop_words=SW_PT∪SW_SINAPI, ngram_range=(1,2), min_df=2` |

> Usando `min_cluster_size=10` para ambos (vs. 20 usado nas tarefas anteriores) para garantir granularidade razoável no SICRO, que tem 1/3 dos documentos do SINAPI.

---

## 4. Tabela Comparativa — BERTopic

| Métrica | SINAPI | SICRO |
|---|---|---|
| Tópicos encontrados | **187** | 68 |
| Outliers (tópico -1) | 554 | 189 |
| % Outliers | 11,4% | 11,2% |
| Coerência NPMI | **0,4369** | 0,3005 |
| Diversidade | **0,6358** | 0,5735 |
| Tempo de execução | 24,7s | 10,9s |

---

## 5. Top-10 Tópicos por Dataset

### SINAPI (187 tópicos — exibe os 10 maiores)

| Tópico | Docs | Palavras representativas |
|---|---|---|
| T0 | 150 | mensalista, horista, auxiliar, obra, civil, carpinteiro, obras |
| T1 | 67 | pex, **tubo pex**, **pex inst**, quentefria, **agua quentefria** |
| T2 | 66 | fita, rolo, **duas faces**, **espessura mm**, faces, acessorios |
| T3 | 66 | zincado, parafuso, **mm parafuso**, **rosca soberba**, soberba, **cabeca chata** |
| T4 | 62 | hp, maximo, peso, potencia, **hp peso**, kg |
| T5 | 59 | serie, **esgoto predial**, **mm serie**, **serie esgoto**, esgoto |
| T6 | 58 | **encargos complementares**, encargos, coletado, ferramentas |
| T7 | 52 | **cm bloco**, vazado, alvenaria, bloco, furos, vedacao |
| T8 | 51 | vidro, incolor, **vidro temperado**, temperado, liso, **cor cinza** |
| T9 | 51 | **graus ferro**, **curva graus**, curva, bsp, **galvanizado rosca** |

### SICRO (68 tópicos — exibe os 10 maiores)

| Tópico | Docs | Palavras representativas |
|---|---|---|
| T0 | 64 | material, demolido, **material demolido**, cm, ponteiro, pista |
| T1 | 57 | coroa, linha, dimetro*, anel, haste, mm |
| T2 | 55 | galvanizada mp, **mp similar**, **chapa multipla**, **multipla metalica** |
| T3 | 44 | **liner mm**, **chapa metalica**, liner, **tunnel liner**, tunnel |
| T4 | 38 | apoio, laminado, chumbadores, **aparelho apoio**, **apoio metalico** |
| T5 | 38 | grelha, terminal, metalica, andaime, **andaime cm** |
| T6 | 36 | ativa, **mm ancoragem**, ancoragem, cordoalhas, **lajes cordoalhas** |
| T7 | 35 | **estais cordoalhas**, estais, **mm tubo**, galvanizado, tubo |
| T8 | 34 | plastico, pino, tacha, **tacha refletiva**, refletiva, vidro |
| T9 | 32 | protensao, **bainha metalica**, bainha, **metalica ovalizada**, mangueira |

> *Termos com acento suprimido no CountVectorizer (ex: `dimetro` = `diâmetro`, `metalica` = `metálica`) são artefato de codificação — não afetam métricas numéricas.

---

## 6. Visualizações Geradas

Arquivo: `tarefa2e_datasets.png`

- **Coerência NPMI** — SINAPI vs SICRO
- **Diversidade** — SINAPI vs SICRO
- **% Outliers** — SINAPI vs SICRO
- **Distribuição de tamanho dos tópicos** — SINAPI (barras)
- **Distribuição de tamanho dos tópicos** — SICRO (barras)
- **Vocabulário por grupo** — exclusivo SINAPI / compartilhado / exclusivo SICRO

---

## 7. Análise e Conclusões

### Proporção de tópicos × tamanho do corpus

SINAPI gerou 187 tópicos com 4.851 documentos (1 tópico / ~26 docs), e SICRO gerou 68 tópicos com 1.693 documentos (1 tópico / ~25 docs). A proporção é quase idêntica, sugerindo **densidade semântica similar** nos dois catálogos — cada tópico representa uma "família" de aproximadamente 25 insumos.

### Taxa de outliers similar (~11%)

Ambos os corpus apresentam ~11% de documentos não atribuídos a nenhum tópico. Isso indica que o `min_cluster_size=10` foi uma escolha adequada para os dois tamanhos de corpus.

### SINAPI tem maior coerência (NPMI 0,44 vs 0,30)

A maior coerência do SINAPI pode ser explicada por:
- **Maior corpus**: mais documentos por tópico = mais co-ocorrências para NPMI estimar
- **Linguagem mais padronizada**: o SINAPI usa nomenclatura muito repetitiva (ex: `tubo PVC soldável` aparece em dezenas de variantes com dimensões diferentes), criando co-ocorrências fortes e previsíveis
- **Bigramas mais consistentes**: `agua quente`, `esgoto predial`, `rosca soberba` aparecem em muitos documentos

O SICRO tem menos repetições e mais termos técnicos únicos de engenharia rodoviária (ex: `tunnel liner`, `cordoalhas`, `protensão`, `estais`), resultando em menor co-ocorrência e NPMI mais baixo.

### Separação semântica clara entre os domínios

Os tópicos revelam com clareza os diferentes universos semânticos:

| Domínio | SINAPI | SICRO |
|---|---|---|
| Estrutural | `concreto armado`, `bloco`, `alvenaria` | `chumbadores`, `aparelho apoio`, `laminado` |
| Hidráulico / Drenagem | `tubo pex`, `agua predial`, `esgoto serie` | `ponteiro`, `pista`, `material demolido` |
| Metálico | `parafuso`, `rosca bsp`, `aco galvanizado` | `chapa multipla`, `tunnel liner`, `estais cordoalhas` |
| Elétrico | `eletroduto`, `fita`, `cabo mm2` | — |
| Protensão / Pontes | — | `cordoalhas`, `ancoragem`, `bainha metalica`, `protensao` |
| Sinalização | — | `tacha refletiva`, `pino`, `plastico` |
| Mão de obra | `mensalista`, `horista`, `carpinteiro` | — |

### Vocabulário compartilhado e específico

O vocabulário compartilhado (480 termos, 8,4%) corresponde a materiais básicos presentes em ambos os domínios: aço, concreto, brita, areia — insumos genéricos da construção civil. O que diferencia os catálogos é exatamente o vocabulário exclusivo: SINAPI tem toda a linguagem de instalações prediais (hidráulica, elétrica, acabamentos), enquanto SICRO tem a linguagem de infraestrutura de transportes (pontes, pavimentos, sinalização rodoviária).

### Conclusão

A comparação confirma que **BERTopic é capaz de capturar automaticamente os domínios técnicos de cada catálogo**, produzindo tópicos semanticamente coerentes e interpretáveis em ambos os casos. O NPMI maior do SINAPI reflete sua maior padronização linguística e tamanho de corpus, não uma superioridade intrínseca do domínio. Para aplicações práticas (busca, classificação automática de insumos, identificação de equivalências entre catálogos), os embeddings multilíngues combinados com BERTopic oferecem uma base robusta mesmo em textos técnicos curtos.

---

## 8. Referências dos Scripts

| Tarefa | Script | Resultados |
|---|---|---|
| 2a — `min_topic_size` | `tarefa2a_min_topic_size.py` | `tarefa2a_resultados.md` |
| 2b — clustering | `tarefa2b_clustering.py` | `tarefa2b_resultados.md` |
| 2c — pré-processamento | `tarefa2c_preprocessing.py` | `tarefa2c_resultados.md` |
| 2d — BERTopic vs LDA vs NMF | `tarefa2d_bertopic_vs_lda_nmf.py` | `tarefa2d_resultados.md` |
| 2e — datasets SINAPI vs SICRO | `tarefa2e_datasets.py` | `tarefa2e_resultados.md` (este arquivo) |
