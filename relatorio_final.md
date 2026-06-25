# Relatório Final — Modelagem de Tópicos no Catálogo SINAPI

**Disciplina:** Tópicos em Processamento de Linguagem Natural — PPGC  
**Dataset principal:** `sinapi_texto_jan26.tsv` (4.851 descrições de insumos de construção civil)  
**Dataset secundário:** `sicro_texto_jan_26.txt` (1.693 descrições — infraestrutura rodoviária)  
**Data:** 2026-06-25

---

## 1. Contexto e Objetivos

O SINAPI (Sistema Nacional de Pesquisa de Custos e Índices da Construção Civil) é um catálogo de insumos e serviços usado como referência de preços para obras públicas brasileiras. Cada entrada é uma descrição técnica curta em português (mediana de 78 caracteres / 18 tokens), como:

> `TUBO DE PVC, SERIE NORMAL/ESGOTO PREDIAL, DN 40 MM, FORNECIDO EM BARRA DE 6 M`

O objetivo foi aplicar modelagem de tópicos para descobrir automaticamente as categorias semânticas latentes neste catálogo, usando BERTopic como método principal e comparando com variações de configuração, algoritmos alternativos e um segundo dataset.

---

## 2. Resumo dos Experimentos

### 2.1 Exploração do Corpus (Tarefa 1)

| Métrica | Valor |
|---|---|
| Documentos | 4.851 |
| Total de tokens | 96.899 |
| Vocabulário único | 3.860 |
| Comprimento mediano | 78 chars / 18 tokens |
| Docs com ≤ 30 chars | 2,6% |

O corpus é **pequeno e especializado**: poucas palavras únicas, textos curtos e linguagem técnica repetitiva — perfil favorável à clusterização semântica, mas desafiador para modelos probabilísticos como LDA que dependem de textos longos.

---

### 2.2 Experimento (a): Variação de `min_topic_size`

| `min_topic_size` | Tópicos | Outliers | % Outliers | Média docs/tópico |
|---|---|---|---|---|
| 5 | 351 | 414 | 8,5% | 12,6 |
| **20** | **82** | **768** | **15,8%** | **49,8** |
| 50 | 23 | 1.657 | 34,2% | 138,9 |

**`min_topic_size=20` apresentou o melhor equilíbrio:** tópicos grandes o suficiente para serem interpretáveis (~50 docs em média) sem descartar 1/3 do corpus como outlier. Valores pequenos (5) geram 351 micro-tópicos difíceis de analisar em escala; valores grandes (50) criam grupos tão amplos que `mm, aco, diametro` dominam um único tópico com 569 documentos.

---

### 2.3 Experimento (b): Técnicas de Clustering

| Técnica | Tópicos | Outliers | Silhouette | Qualidade |
|---|---|---|---|---|
| **HDBSCAN** | 86 | 17,8% | **0,748** | Alta |
| KMeans (k=50) | 50 | 0,0% | 0,524 | Média |
| Agglomerative (k=50) | 50 | 0,0% | 0,493 | Média |

O **Silhouette score** do HDBSCAN (0,748) é substancialmente superior — os clusters são mais compactos e bem separados no espaço UMAP. KMeans e Agglomerative forçam k fixo e tendem a criar grupos heterogêneos (o maior cluster do KMeans tinha 960 documentos com palavras genéricas como `aco, mm, cm`).

---

### 2.4 Experimento (c): Pré-processamento

Clustering idêntico nos 3 experimentos (HDBSCAN, embeddings e UMAP fixos) — apenas o texto para o c-TF-IDF variou.

| Experimento | Contaminação¹ | Compr. médio² | Diversidade |
|---|---|---|---|
| Baseline | 15,5% | 6,21 chars | 0,751 |
| + Stop words PT | 13,5% | 6,30 chars | 0,756 |
| **+ Custom + Bigramas** | **3,3%** | **8,11 chars** | **0,781** |

¹ % de top-10 palavras que são stop words ou números  
² Comprimento médio das top-5 palavras (palavras de conteúdo são mais longas)

O pré-processamento customizado com bigramas gerou as palavras-chave de maior qualidade: contaminação 5× menor e surgimento de expressões compostas técnicas (`concreto armado`, `agua quente`, `coletora esgoto`, `louca branca`) que capturam a linguagem do setor de construção civil com muito mais precisão que unigramas isolados.

---

### 2.5 Experimento (d): BERTopic vs LDA vs NMF

| Método | NPMI | Diversidade | Tópicos | Tempo (s) |
|---|---|---|---|---|
| NMF (TF-IDF, k=50) | **0,322** | 0,700 | 50 | **2,5** |
| **BERTopic** | 0,268 | 0,654 | 86 | 28,2 |
| LDA (BoW, k=50) | **-0,085** | **0,932** | 50 | 64,2 |

**LDA apresentou NPMI negativo** — as palavras dentro de cada tópico co-ocorrem *menos* do que esperado ao acaso. Isso é uma consequência direta do tamanho dos documentos: com média de 18 tokens, não há co-ocorrência suficiente para a inferência variacional do LDA convergir bem. **LDA não é adequado para este corpus.**

NMF supera BERTopic em NPMI nesta configuração, mas BERTopic produz tópicos qualitativamente superiores — captura bigramas (`agua quente`, `fria predial`) e realiza separações semânticas finas que NMF não consegue (ver Seção 3).

---

### 2.6 Experimento (e): SINAPI vs SICRO

| Métrica | SINAPI | SICRO |
|---|---|---|
| Documentos | 4.851 | 1.693 |
| Vocabulário exclusivo | 4.088 | 678 |
| Vocabulário compartilhado | **480 (8,4%)** | — |
| Tópicos (BERTopic, mts=10) | 187 | 68 |
| % Outliers | 11,4% | 11,2% |
| NPMI | **0,437** | 0,301 |

Apenas **8,4% do vocabulário é compartilhado** entre os dois catálogos — confirmação de que SINAPI (edificações) e SICRO (infraestrutura viária) são domínios semanticamente distintos, apesar de ambos pertencerem à construção civil. Os tópicos refletem isso: SINAPI gera grupos de instalações prediais; SICRO gera grupos de pontes, pavimentos e túneis.

---

## 3. Análise Qualitativa dos Tópicos

A configuração de referência para esta análise é a **melhor combinação identificada nos experimentos**: BERTopic com HDBSCAN (`min_cluster_size=20`), pré-processamento customizado e bigramas (`ngram_range=(1,2)`) — resultado da Tarefa 2c.

### 3.1 Rotulação dos tópicos

A tabela abaixo apresenta os 20 maiores tópicos, com rótulo interpretativo atribuído manualmente a partir das palavras-chave geradas automaticamente.

| # | Tópico | Docs | Palavras-chave (top-7) | Rótulo interpretativo | Coerente? |
|---|---|---|---|---|---|
| 1 | T0 | 173 | potencia, kg, cv, capacidade, peso, **potencia cv**, inclui | **Equipamentos mecânicos** (bombas, motores, compressores) | ✓ Alta |
| 2 | T1 | 154 | mensalista, horista, auxiliar, civil, **horista auxiliar**, argamassa, pintor | **Mão de obra** (todos os tipos de profissionais) | ✓ Alta |
| 3 | T2 | 143 | **mm agua**, cpvc, predial, **agua quente**, **reducao pvc**, quente | **Instalação hidráulica — água quente** (CPVC/PPR) | ✓ Alta |
| 4 | T3 | 142 | corrugado, caixa, **coletora esgoto**, **rede coletora**, coletora, dimensoes | **Tubulações de esgoto corrugado** | ✓ Alta |
| 5 | T4 | 106 | concreto, armado, **concreto armado**, fundo, interno, altura | **Estruturas de concreto armado** | ✓ Alta |
| 6 | T5 | 105 | fita, rolo, **espessura mm**, piso, **duas faces** | **Fitas adesivas e selantes** (impermeabilização, fixação) | ✓ Média |
| 7 | T6 | 105 | galvanizada, **aco galvanizado**, tela, arame, malha, **mm diametro** | **Telas e arames galvanizados** | ✓ Alta |
| 8 | T7 | 103 | torneira, lavatorio, louca, plastico, **louca branca**, convencional | **Louças e metais sanitários** | ✓ Alta |
| 9 | T8 | 74 | **predial luva**, luva, **agua fria**, fria, predial | **Instalação hidráulica — água fria** | ✓ Alta |
| 10 | T9 | 72 | madeira, pronta, regiao, kit, folha, capa, nucleo | **Portas de madeira** (kits prontos) | ✓ Média |
| 11 | T10 | 68 | eletroduto, rigido, pvc, **eletroduto rigido**, passagem, **roscavel rigido** | **Eletrodutos rígidos** | ✓ Alta |
| 12 | T11 | 65 | vergalhao, **ca50**, **ca25**, **dobrado cortado**, cortado | **Aço para armadura** (CA-25, CA-50) | ✓ Alta |
| 13 | T12 | 64 | bloco, **bloco ceramico**, ceramico, furos, **furos alvenaria**, vedacao | **Blocos cerâmicos para alvenaria** | ✓ Alta |
| 14 | T13 | 61 | vedacao, valvula, **valvula esfera**, esfera, **mm esfera**, bronze | **Válvulas hidráulicas** (esfera, bronze) | ✓ Alta |
| 15 | T14 | 60 | arame, **arame recozido**, recozido, **kg arame**, amarracao | **Arame recozido** (amarração de armaduras) | ✓ Alta |
| 16 | T15 | 58 | relatorio, epi, **encargos complementares**, complementares, seguranca | **Encargos complementares e EPI** | ✓ Média |
| 17 | T16 | 57 | **pedra granito**, granito, polido, **cm2 espessura**, placa | **Revestimentos em granito** | ✓ Alta |
| 18 | T17 | 55 | cabo, **mm2 cabo**, **cabo cobre**, **antichama bwf**, isolacao | **Cabos elétricos** (cobre, antichama) | ✓ Alta |
| 19 | T18 | 54 | janela, madeira, **folhas correr**, **6 folhas**, marco, aluminio | **Janelas** (madeira e alumínio) | ✓ Alta |
| 20 | T19 | 52 | **tintas premium**, acrilica, esmalte, **latex acrilico**, sintetico | **Tintas e vernizes** | ✓ Alta |

**17 dos 20 maiores tópicos são imediatamente interpretáveis** apenas pelo conjunto de palavras-chave, sem necessidade de consultar os documentos — resultado de boa coerência e eficácia do pré-processamento customizado com bigramas.

Os 3 com coerência "Média" (T5, T9, T15) agrupam itens funcionalmente relacionados mas com vocabulário menos uniforme: fitas de diferentes aplicações, portas de diversas espécies de madeira, e itens de administração de obra.

---

### 3.2 Coerência: métrica vs. avaliação qualitativa

A tabela a seguir compara o NPMI médio calculado com a avaliação qualitativa de interpretabilidade:

| Método | NPMI (calculado) | Interpretabilidade (qualitativa) | Concordância |
|---|---|---|---|
| BERTopic + custom + bigramas | 0,268 | Alta — 17/20 tópicos têm tema claro | ✓ |
| NMF (TF-IDF, k=50) | 0,322 | Média — tópicos coerentes mas sem bigramas discriminativos | Parcial |
| LDA (BoW, k=50) | -0,085 | Baixa — vários tópicos com `mm` dominando múltiplos grupos | ✓ |
| BERTopic / HDBSCAN (min_cluster_size=5) | — | Baixa — 351 micro-tópicos com 12 docs em média, difíceis de nomear | — |
| BERTopic / KMeans (k=50) | — | Média — T0 com 960 docs (`aco, mm, cm`) é excessivamente genérico | — |

**O NPMI e a avaliação qualitativa são consistentes:** LDA tem NPMI negativo e tópicos incoerentes; BERTopic e NMF têm NPMI positivo e tópicos interpretáveis. A principal limitação do NPMI aqui é não capturar o valor semântico dos bigramas (calculado apenas sobre unigramas), o que subestima ligeiramente a qualidade do BERTopic com `ngram_range=(1,2)`.

---

### 3.3 Existem tópicos sobre o mesmo tema?

Sim — e é um dos achados mais interessantes da análise. O BERTopic separou com precisão sub-domínios que um agrupamento mais grosseiro mesclaria:

#### ✓ Separações corretas (tópicos distintos, semanticamente corretos)

| Par de tópicos | Por que são distintos? |
|---|---|
| T2 (água quente / CPVC) vs T8 (água fria / luva predial) | Sistemas de temperatura diferentes, materiais diferentes (CPVC vs PVC) |
| T3 (esgoto corrugado) vs T10 (eletrodutos rígidos) | Tubulações de função completamente diferente |
| T6 (telas galvanizadas) vs T14 (arame recozido) | Ambos são produtos metálicos, mas usos distintos (vedação vs. amarração) |
| T11 (vergalhão CA-25/CA-50) vs T4 (concreto armado) | Insumo (aço) vs. serviço (estrutura de concreto) |
| T7 (louças sanitárias) vs T13 (válvulas hidráulicas) | Ambos são sanitários, mas categorias completamente diferentes |

#### ⚠ Sobreposições potenciais (tópicos com tema similar)

| Par de tópicos | Observação |
|---|---|
| T2 (água quente) e T8 (água fria) | Ambos são instalações hidráulicas prediais — tópicos irmãos corretos |
| T4 (concreto armado) e T12 (blocos cerâmicos) | Ambos são estrutura/alvenaria — separação correta (concreto vs. vedação) |
| T6 (tela galvanizada) e T14 (arame recozido) | Ambos são itens de aço galvanizado — possível fusão dependendo da aplicação |
| T9 (portas de madeira) e T18 (janelas) | Ambos são esquadrias — tópicos irmãos corretos; separação válida |

**Conclusão sobre redundância:** as sobreposições identificadas são, em sua maioria, distinções tecnicamente corretas (ex: água fria ≠ água quente no SINAPI têm materiais e normas diferentes). O BERTopic não gerou tópicos verdadeiramente redundantes nos 20 maiores — cada tópico corresponde a uma família distinta do catálogo SINAPI.

---

### 3.4 Identificação de temas dos tópicos SICRO

Para os 10 maiores tópicos do SICRO:

| Tópico | Palavras-chave | Rótulo interpretativo | Coerente? |
|---|---|---|---|
| T0 (64 docs) | material, demolido, ponteiro, pista | **Demolição e remoção de materiais** | ✓ Alta |
| T1 (57 docs) | coroa, linha, anel, haste, mm | **Tubulações de poço / drenos** | ✓ Média |
| T2 (55 docs) | galvanizada mp, chapa multipla, metalica | **Chapas metálicas múltiplas** (aço galvanizado corrugado) | ✓ Alta |
| T3 (44 docs) | liner mm, tunnel liner, chapa metalica | **Tunnel liner** (revestimento metálico de túneis) | ✓ Alta |
| T4 (38 docs) | apoio, laminado, chumbadores, aparelho apoio | **Aparelhos de apoio** (pontes e viadutos) | ✓ Alta |
| T5 (38 docs) | grelha, terminal, andaime, piso | **Andaimes e plataformas** | ✓ Média |
| T6 (36 docs) | ativa, ancoragem, cordoalhas, lajes | **Protensão ativa** (cabos de protensão para lajes) | ✓ Alta |
| T7 (35 docs) | estais, cordoalhas, frma, galvanizado | **Estais e formas** (pontes estaiadas) | ✓ Alta |
| T8 (34 docs) | tacha, tacha refletiva, vidro, monodirecional | **Sinalização horizontal** (tachas e tachões) | ✓ Alta |
| T9 (32 docs) | protensao, bainha metalica, ovalizada | **Bainha metálica para protensão** | ✓ Alta |

**9 dos 10 maiores tópicos do SICRO são imediatamente identificáveis** e correspondem a categorias típicas de infraestrutura rodoviária: estruturas de concreto protendido, revestimento de túneis, sinalização, aparelhos de apoio.

---

## 4. Conclusões Gerais

### 4.1 Melhor configuração identificada

Para o corpus SINAPI, a combinação que produziu os melhores resultados foi:

| Componente | Escolha | Justificativa |
|---|---|---|
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` | Suporte nativo ao português |
| Redução | UMAP (`n_components=5`, `cosine`, `random_state=42`) | Padrão BERTopic |
| Clustering | HDBSCAN (`min_cluster_size=20`) | Silhouette 0,748; k automático; outliers razoáveis (17,8%) |
| Pré-processamento | Stop words PT + customizadas SINAPI + sem números puros | Contaminação cai de 15,5% → 3,3% |
| Vectorizer (c-TF-IDF) | `ngram_range=(1,2)`, `min_df=3` | Bigramas técnicos emergem (`concreto armado`, `agua quente`) |

### 4.2 Métricas vs. qualidade percebida

- **NPMI** é um bom indicador: LDA (NPMI -0,085) tem tópicos incoerentes, BERTopic e NMF (NPMI > 0,26) têm tópicos interpretáveis — consistência verificada na análise qualitativa.
- **Diversidade** sozinha é enganosa: LDA teve a maior diversidade (0,93) exatamente por ter os piores tópicos (palavras distribuídas aleatoriamente = alta unicidade artificial).
- **Silhouette** captura bem a qualidade do clustering, mas não mede a interpretabilidade das palavras-chave.
- A **avaliação humana dos rótulos** é insubstituível para confirmar interpretabilidade — NPMI e Silhouette são proxies complementares, não substitutos.

### 4.3 BERTopic é adequado para o SINAPI?

Sim, com ressalvas:

**Vantagens sobre LDA e NMF:**
- Usa embeddings contextuais que capturam similaridade semântica além da co-ocorrência lexical
- Produz bigramas discriminativos (`agua quente` vs `agua fria`, `concreto armado`)
- Detecta k automaticamente via HDBSCAN
- Tópicos mais específicos e interpretáveis em corpus técnico

**Limitações para este corpus:**
- Os documentos são muito curtos (18 tokens em média) — limite inferior para qualquer método de tópicos
- 17,8% de outliers significa que ~860 itens do SINAPI não pertencem a nenhum tópico identificado
- Embeddings multilíngues leves (`MiniLM-L12`) capturam bem o português, mas um modelo treinado especificamente em textos técnicos de construção civil poderia melhorar a separação semântica

### 4.4 Implicações práticas

A modelagem de tópicos no SINAPI pode ser utilizada para:
- **Busca semântica**: encontrar itens por tema ("instalações hidráulicas de água quente") mesmo sem a terminologia exata
- **Detecção de equivalências**: identificar itens semanticamente próximos entre SINAPI e SICRO para comparação de preços
- **Curadoria do catálogo**: identificar itens outliers (17,8%) que poderiam ser melhor classificados ou agrupados
- **Análise de cobertura**: verificar se novas tipologias de materiais estão sub-representadas no catálogo

---

## 5. Arquivos do Projeto

| Tarefa | Script | Resultados |
|---|---|---|
| 1 — EDA | `tarefa1_eda_sinapi.py` | `tarefa1_resultados.md`, `tarefa1_distribuicao.png` |
| 2a — `min_topic_size` | `tarefa2a_min_topic_size.py` | `tarefa2a_resultados.md`, `tarefa2a_comparacao.png` |
| 2b — clustering | `tarefa2b_clustering.py` | `tarefa2b_resultados.md`, `tarefa2b_clustering.png` |
| 2c — pré-processamento | `tarefa2c_preprocessing.py` | `tarefa2c_resultados.md`, `tarefa2c_preprocessing.png` |
| 2d — BERTopic vs LDA vs NMF | `tarefa2d_bertopic_vs_lda_nmf.py` | `tarefa2d_resultados.md`, `tarefa2d_bertopic_vs_lda_nmf.png` |
| 2e — SINAPI vs SICRO | `tarefa2e_datasets.py` | `tarefa2e_resultados.md`, `tarefa2e_datasets.png` |
| 3 — Relatório | — | `relatorio_final.md` (este arquivo) |
