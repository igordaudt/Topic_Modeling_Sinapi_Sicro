"""
Tarefa 2 - Experimento (b): Diferentes tecnicas de clustering no BERTopic
Modelagem de Topicos - PPGC

Tecnicas comparadas:
  1. HDBSCAN          (padrao do BERTopic, densidade, n_topicos automatico)
  2. KMeans           (centroide, n_clusters fixo, sem outliers)
  3. AgglomerativeClustering  (hierarquico, n_clusters fixo, sem outliers)

Controle de fairness:
  - Mesmos embeddings (cache sinapi_embeddings.npy)
  - Mesma reducao UMAP (random_state=42, params identicos)
  - KMeans e Agglomerative usam n_clusters=50 (valor aproximado do
    numero de topicos encontrado com HDBSCAN/min_topic_size=20 na tarefa 2a)
"""

import os
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from hdbscan import HDBSCAN
from umap import UMAP
from bertopic import BERTopic

# ---------------------------------------------------------------------------
# Configuracao
# ---------------------------------------------------------------------------
ARQUIVO_TSV  = os.path.join(os.path.dirname(__file__), "sinapi_texto_jan26.tsv")
CACHE_EMB    = os.path.join(os.path.dirname(__file__), "sinapi_embeddings.npy")
CACHE_DOCS   = os.path.join(os.path.dirname(__file__), "sinapi_docs.csv")
OUTPUT_PNG   = os.path.join(os.path.dirname(__file__), "tarefa2b_clustering.png")

N_CLUSTERS   = 50    # k para KMeans e Agglomerative
MTS_HDBSCAN  = 20   # min_topic_size do HDBSCAN (melhor resultado da tarefa 2a)
RANDOM_STATE = 42

# Params UMAP compartilhados entre todos os experimentos
UMAP_PARAMS = dict(
    n_neighbors=15,
    n_components=5,
    metric="cosine",
    min_dist=0.0,
    random_state=RANDOM_STATE,
)

# ---------------------------------------------------------------------------
# 1. Carregar dados e embeddings
# ---------------------------------------------------------------------------
print("=" * 65)
print("Tarefa 2b - Experimento: Tecnicas de Clustering no BERTopic")
print("=" * 65)

df   = pd.read_csv(CACHE_DOCS)
docs = list(df["texto_limpo"])
embeddings = np.load(CACHE_EMB, allow_pickle=True)
print(f"\nDocumentos : {len(docs):,}")
print(f"Embeddings : {embeddings.shape}")

# ---------------------------------------------------------------------------
# 2. Reduzir com UMAP uma unica vez (base para silhouette e referencia justa)
# ---------------------------------------------------------------------------
print("\nReduzindo com UMAP (random_state=42)...")
t0 = time.time()
umap_shared = UMAP(**UMAP_PARAMS)
umap_embeddings = umap_shared.fit_transform(embeddings)
print(f"  Shape UMAP : {umap_embeddings.shape}  ({time.time()-t0:.1f}s)")

# ---------------------------------------------------------------------------
# 3. Definir experimentos
# ---------------------------------------------------------------------------
experimentos = [
    {
        "nome":  "HDBSCAN",
        "label": f"HDBSCAN\n(min_cluster_size={MTS_HDBSCAN})",
        "cor":   "#2196F3",
        "clustering_model": HDBSCAN(
            min_cluster_size=MTS_HDBSCAN,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        ),
    },
    {
        "nome":  "KMeans",
        "label": f"KMeans\n(n_clusters={N_CLUSTERS})",
        "cor":   "#4CAF50",
        "clustering_model": KMeans(
            n_clusters=N_CLUSTERS,
            random_state=RANDOM_STATE,
            n_init=10,
        ),
    },
    {
        "nome":  "Agglomerative",
        "label": f"Agglomerative\n(n_clusters={N_CLUSTERS}, ward)",
        "cor":   "#FF5722",
        "clustering_model": AgglomerativeClustering(
            n_clusters=N_CLUSTERS,
        ),
    },
]

# ---------------------------------------------------------------------------
# 4. Rodar cada experimento
# ---------------------------------------------------------------------------
print(f"\n[Rodando {len(experimentos)} experimentos...]\n" + "-" * 65)

resultados = []

for exp in experimentos:
    nome = exp["nome"]
    print(f"\n  >> {nome}")

    umap_model = UMAP(**UMAP_PARAMS)  # nova instancia, mesmos params/seed

    t0 = time.time()
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=exp["clustering_model"],
        verbose=False,
        calculate_probabilities=False,
    )
    topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)
    elapsed = time.time() - t0

    info = topic_model.get_topic_info()
    n_topicos  = len(info) - 1 if -1 in info["Topic"].values else len(info)
    n_outliers = int(info.loc[info["Topic"] == -1, "Count"].values[0]) \
                 if -1 in info["Topic"].values else 0
    pct_out    = n_outliers / len(docs) * 100
    media_docs = info[info["Topic"] != -1]["Count"].mean()

    # Silhouette score sobre reducao UMAP compartilhada
    # Exclui outliers (-1) para nao penalizar artificialmente o HDBSCAN
    mask = np.array(topics) != -1
    if mask.sum() > 1 and len(set(np.array(topics)[mask])) > 1:
        sil = silhouette_score(
            umap_embeddings[mask],
            np.array(topics)[mask],
            sample_size=2000,
            random_state=RANDOM_STATE,
        )
    else:
        sil = float("nan")

    res = {
        "nome":        nome,
        "n_topicos":   n_topicos,
        "n_outliers":  n_outliers,
        "pct_outlier": pct_out,
        "media_docs":  media_docs,
        "silhouette":  sil,
        "elapsed_s":   elapsed,
        "info":        info,
        "topics":      topics,
        "model":       topic_model,
        "label":       exp["label"],
        "cor":         exp["cor"],
    }
    resultados.append(res)

    print(f"     Topicos encontrados : {n_topicos}")
    print(f"     Outliers (topic -1) : {n_outliers}  ({pct_out:.1f}%)")
    print(f"     Media docs/topico   : {media_docs:.1f}")
    print(f"     Silhouette score    : {sil:.4f}")
    print(f"     Tempo total         : {elapsed:.1f}s")

    top5 = info[info["Topic"] != -1].head(5)
    print("     Top-5 topicos:")
    for _, row in top5.iterrows():
        palavras = ", ".join(row["Representation"][:5])
        print(f"       T{int(row['Topic']):<3} ({int(row['Count']):>4} docs)  [{palavras}]")

# ---------------------------------------------------------------------------
# 5. Tabela comparativa
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("RESUMO COMPARATIVO")
print("=" * 65)
df_res = pd.DataFrame([
    {k: v for k, v in r.items() if k not in ("info","topics","model","label","cor")}
    for r in resultados
])
print(df_res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ---------------------------------------------------------------------------
# 6. Visualizacoes
# ---------------------------------------------------------------------------
labels = [r["label"] for r in resultados]
cores  = [r["cor"]   for r in resultados]

fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    "BERTopic no SINAPI - Comparativo de Tecnicas de Clustering",
    fontsize=14, fontweight="bold",
)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)

def bar_chart(ax, valores, titulo, ylabel, fmt="{:.0f}", anotacao=None):
    bars = ax.bar(labels, valores, color=cores, edgecolor="white")
    for bar, v in zip(bars, valores):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(valores) * 0.02,
            fmt.format(v) if not (isinstance(v, float) and np.isnan(v)) else "N/A",
            ha="center", va="bottom", fontsize=9,
        )
    ax.set_title(titulo)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(v for v in valores if not (isinstance(v, float) and np.isnan(v))) * 1.18)
    ax.tick_params(axis="x", labelsize=8)
    if anotacao:
        ax.annotate(anotacao, xy=(0.5, -0.18), xycoords="axes fraction",
                    ha="center", fontsize=7, color="gray")

# (A) N de topicos
bar_chart(fig.add_subplot(gs[0, 0]),
          [r["n_topicos"] for r in resultados],
          "N de topicos encontrados", "Topicos")

# (B) % outliers
bar_chart(fig.add_subplot(gs[0, 1]),
          [r["pct_outlier"] for r in resultados],
          "% de outliers (topico -1)", "% documentos", fmt="{:.1f}%",
          anotacao="KMeans/Agglomerative nao produzem outliers")

# (C) Silhouette score
ax_c = fig.add_subplot(gs[0, 2])
sil_vals = [r["silhouette"] for r in resultados]
bars = ax_c.bar(labels, sil_vals, color=cores, edgecolor="white")
for bar, v in zip(bars, sil_vals):
    ax_c.text(bar.get_x() + bar.get_width()/2,
              bar.get_height() + 0.002,
              f"{v:.4f}", ha="center", va="bottom", fontsize=9)
ax_c.set_title("Silhouette Score\n(UMAP-5d, excluindo outliers)")
ax_c.set_ylabel("Score")
ax_c.set_ylim(0, max(sil_vals) * 1.20)
ax_c.tick_params(axis="x", labelsize=8)

# (D/E/F) Distribuicao de tamanhos de topicos
for i, res in enumerate(resultados):
    ax = fig.add_subplot(gs[1, i])
    info_pos = res["info"][res["info"]["Topic"] != -1].copy()
    contagens = sorted(info_pos["Count"].tolist(), reverse=True)
    ax.bar(range(len(contagens)), contagens,
           color=res["cor"], edgecolor="white", linewidth=0.3)
    ax.set_title(f"{res['nome']}: distribuicao topicos\n"
                 f"({res['n_topicos']} topicos, {res['pct_outlier']:.1f}% outliers)")
    ax.set_xlabel("Topico (rank por tamanho)")
    ax.set_ylabel("N de documentos")

plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nGrafico salvo em: {OUTPUT_PNG}")
plt.show()

# ---------------------------------------------------------------------------
# 7. Top-10 palavras por metodo
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("TOP PALAVRAS POR TOPICO (top-10 de cada metodo)")
print("=" * 65)
for res in resultados:
    print(f"\n  [ {res['nome']} ]")
    top10 = res["info"][res["info"]["Topic"] != -1].head(10)
    for _, row in top10.iterrows():
        palavras = ", ".join(row["Representation"][:6])
        print(f"    T{int(row['Topic']):<3} ({int(row['Count']):>4} docs)  {palavras}")

print("\n" + "=" * 65)
print("Experimento concluido.")
print("=" * 65)
