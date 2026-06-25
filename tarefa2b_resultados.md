# Tarefa 2 — Experimento (b): Diferentes Técnicas de Clustering no BERTopic

**Dataset:** `sinapi_texto_jan26.tsv`  
**Script:** `tarefa2b_clustering.py`  
**Modelo de embeddings:** `paraphrase-multilingual-MiniLM-L12-v2` (cache `sinapi_embeddings.npy`)  
**Data de execução:** 2026-06-25

---

## 1. Configuração do Experimento

**Variável explorada:** algoritmo de clustering usado internamente pelo BERTopic.

**Técnicas comparadas:**

| Técnica | Tipo | Parâmetros-chave | Outliers? |
|---|---|---|---|
| **HDBSCAN** | Baseado em densidade | `min_cluster_size=20` | Sim (tópico -1) |
| **KMeans** | Centroide | `n_clusters=50`, `n_init=10` | Não |
| **AgglomerativeClustering** | Hierárquico (Ward) | `n_clusters=50` | Não |

**Controle de fairness:**
- Mesmos embeddings cacheados para todos os experimentos
- Mesma redução UMAP (`n_components=5`, `metric=cosine`, `random_state=42`) instanciada com os mesmos parâmetros para cada experimento
- `n_clusters=50` para KMeans e Agglomerative — valor próximo ao resultado automático do HDBSCAN na Tarefa 2a (`min_topic_size=20` → 82 tópicos)
- **Silhouette score** calculado no espaço UMAP-5d, excluindo outliers (tópico -1) para não penalizar artificialmente o HDBSCAN

---

## 2. Tabela Comparativa

| Técnica | Tópicos | Outliers | % Outliers | Média docs/tópico | Silhouette | Tempo (s) |
|---|---|---|---|---|---|---|
| **HDBSCAN** | 86 | 864 | 17,8% | 46,4 | **0,7477** | 6,0 |
| **KMeans** | 50 | 0 | 0,0% | 97,0 | 0,5242 | 8,4 |
| **Agglomerative** | 50 | 0 | 0,0% | 97,0 | 0,4931 | 6,3 |

---

## 3. Top-10 Tópicos por Técnica

### HDBSCAN (86 tópicos)

| Tópico | Docs | Palavras representativas |
|---|---|---|
| 0 | 173 | potencia, hp, kg, motor, capacidade, peso |
| 1 | 154 | mensalista, horista, ajudante, auxiliar, tecnico, obra |
| 2 | 143 | agua, predial, cpvc, quente, soldavel, te |
| 3 | 142 | caixa, corrugado, passagem, dimensoes, coletora, parede |
| 4 | 106 | concreto, armado, pocos, fossas, sumidouros, septicas |
| 5 | 105 | fita, rolo, espessura, piso, nas, duas |
| 6 | 105 | galvanizada, tela, arame, aco, m16, galvanizado |
| 7 | 103 | torneira, lavatorio, louca, balao, plastico, chuveiro |
| 8 | 74 | luva, fria, predial, agua, soldavel, correr |
| 9 | 72 | madeira, marco, alizares, equivalente, dobradicas, pronta |

### KMeans — n_clusters=50

| Tópico | Docs | Palavras representativas |
|---|---|---|
| 0 | 960 | aco, mm, cm, em, com, de |
| 1 | 434 | cm, concreto, ceramico, vazado, tijolo, armado |
| 2 | 295 | mensalista, horista, coletado, complementares, encargos, familia |
| 3 | 273 | potencia, hp, kg, motor, capacidade, peso |
| 4 | 221 | bwfb, antichama, cabo, isolacao, mm2, tripolar |
| 5 | 218 | agua, predial, soldavel, quente, fria, cpvc |
| 6 | 206 | pex, torneira, inst, quentefria, conexao, plastico |
| 7 | 168 | equivalente, madeira, regiao, da, 2100, folha |
| 8 | 159 | ferro, bsp, galvanizado, rosca, cotovelo, niple |
| 9 | 142 | caixa, corrugado, dimensoes, passagem, coletora, parede |

### AgglomerativeClustering — n_clusters=50 (Ward)

| Tópico | Docs | Palavras representativas |
|---|---|---|
| 0 | 524 | aco, chapa, mm, comprimento, diametro, parafuso |
| 1 | 473 | cm, tipo, aluminio, cega, em, com |
| 2 | 395 | concreto, cm, ceramico, vazado, tijolo, armado |
| 3 | 273 | potencia, hp, kg, motor, capacidade, peso |
| 4 | 246 | agua, quente, predial, soldavel, ppr, fria |
| 5 | 242 | mensalista, horista, coletado, complementares, encargos, familia |
| 6 | 238 | pex, torneira, inst, quentefria, conexao, plastico |
| 7 | 221 | bwfb, antichama, cabo, isolacao, mm2, tripolar |
| 8 | 208 | caixa, pvc, corrugado, luva, dimensoes, passagem |
| 9 | 159 | ferro, bsp, galvanizado, rosca, cotovelo, niple |

---

## 4. Visualizações Geradas

Arquivo: `tarefa2b_clustering.png`

- **Nº de tópicos** por técnica (barras)
- **% de outliers** por técnica (barras)
- **Silhouette score** por técnica (barras)
- **Distribuição do tamanho dos tópicos** (rank × contagem) — um gráfico por técnica

---

## 5. Análise e Conclusões

### HDBSCAN — melhor qualidade de cluster (Silhouette = 0,748)

- Único método que detecta automaticamente o número de tópicos (86) sem que o usuário precise especificar `k`.
- Silhouette score muito superior (0,748 vs 0,524 e 0,493), indicando clusters mais compactos e bem separados no espaço UMAP.
- Tópicos altamente específicos e coerentes: `torneira, lavatorio, louca, balao` (louças sanitárias); `galvanizada, tela, arame` (telas metálicas); `caixa, corrugado, passagem` (infraestrutura elétrica).
- Custo: 17,8% de outliers — documentos que não pertencem a nenhum cluster denso.

### KMeans — cobertura total, menor coerência

- Todos os 4.851 documentos são atribuídos (0% outliers).
- O tópico 0 agrega **960 documentos** em torno de palavras genéricas (`aco, mm, cm`), indicando que o centroide captura documentos heterogêneos. Problema típico do KMeans em espaços de alta dimensão com clusters de forma irregular.
- Silhouette = 0,524: clusters mais difusos, fronteiras menos nítidas.
- Pode ser útil quando cobertura total é prioritária (ex: classificação exaustiva do catálogo).

### AgglomerativeClustering — similar ao KMeans, ligeiramente inferior

- Mesma ausência de outliers e mesmo `n_clusters=50`.
- Silhouette = 0,493 — o mais baixo dos três, mas próximo do KMeans.
- Os maiores tópicos (524 e 473 docs) são ainda mais genéricos que no KMeans.
- A linkage Ward minimiza a variância intra-cluster, mas a estrutura hierárquica não se adapta tão bem a clusters de tamanhos muito desiguais como os do SINAPI.

### Comparação direta das palavras-chave

Tópicos que aparecem nos três métodos de forma coerente (bom sinal de robustez):

| Semântica | HDBSCAN | KMeans | Agglomerative |
|---|---|---|---|
| Equipamentos mecânicos | `potencia, hp, motor` | `potencia, hp, motor` | `potencia, hp, motor` |
| Mão de obra | `mensalista, horista` | `mensalista, horista` | `mensalista, horista` |
| Instalações hidráulicas | `agua, predial, cpvc` | `agua, predial, soldavel` | `agua, quente, predial` |
| Elétrica | — | `bwfb, cabo, mm2` | `bwfb, cabo, mm2` |
| Tubulações | `caixa, corrugado` | `caixa, corrugado` | `caixa, pvc, corrugado` |

### Conclusão

**HDBSCAN é o método mais adequado** para o corpus SINAPI:
- Silhouette substancialmente superior (0,748 vs ~0,51), evidenciando clusters mais coesos.
- Tópicos semanticamente mais específicos e interpretáveis.
- Número automático de tópicos elimina a necessidade de escolher `k` a priori.
- O custo de 17,8% de outliers é aceitável — esses itens provavelmente representam categorias isoladas do catálogo sem vizinhança densa.

KMeans e Agglomerative têm vantagem apenas se cobertura total (sem outliers) for obrigatória, sendo necessário, nesse caso, escolher `k` com cuidado via métricas como elbow ou silhouette sobre diferentes valores de `n_clusters`.

---

## 6. Referências dos Scripts

| Tarefa | Script | Resultados |
|---|---|---|
| 2a — `min_topic_size` | `tarefa2a_min_topic_size.py` | `tarefa2a_resultados.md` |
| 2b — clustering | `tarefa2b_clustering.py` | `tarefa2b_resultados.md` (este arquivo) |
