"""
Tarefa 2 - Experimento (a): Variar hiperparametro min_topic_size no BERTopic
Modelagem de Topicos - PPGC

Pipeline:
  1. Carrega e pre-processa o dataset SINAPI
  2. Gera embeddings com modelo multilingue (cache em disco)
  3. Roda BERTopic com diferentes valores de min_topic_size
  4. Compara resultados: n_topicos, outliers, distribuicao, top words
"""

import os
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic

# ---------------------------------------------------------------------------
# Configuracao
# ---------------------------------------------------------------------------
ARQUIVO_TSV = os.path.join(os.path.dirname(__file__), "sinapi_texto_jan26.tsv")
CACHE_EMB   = os.path.join(os.path.dirname(__file__), "sinapi_embeddings.npy")
CACHE_DOCS  = os.path.join(os.path.dirname(__file__), "sinapi_docs.csv")
OUTPUT_PNG  = os.path.join(os.path.dirname(__file__), "tarefa2a_comparacao.png")

# Modelo multilingue (suporta portugues; compacto para rodar em CPU)
MODELO_SBERT = "paraphrase-multilingual-MiniLM-L12-v2"

# Experimentos: valores de min_topic_size a comparar
EXPERIMENTOS = [5, 20, 50]

MIN_CHARS = 5   # filtro minimo de documento

# ---------------------------------------------------------------------------
# 1. Pre-processamento
# ---------------------------------------------------------------------------
def preprocess(texto: str) -> str:
    texto = str(texto)
    texto = texto.replace("\n", " ").replace("\t", " ").replace("\r", " ")
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip().lower()

print("=" * 65)
print("Tarefa 2a - Experimento: min_topic_size no BERTopic")
print("=" * 65)

if os.path.exists(CACHE_DOCS):
    print("\n[cache] Lendo documentos pre-processados do cache...")
    df = pd.read_csv(CACHE_DOCS)
    docs = list(df["texto_limpo"])
else:
    print("\n[1/3] Carregando dataset SINAPI...")
    df = pd.read_csv(ARQUIVO_TSV, sep="\t", dtype=str, encoding="latin-1")
    df["texto_limpo"] = df["descricao"].apply(preprocess)
    df = df[df["texto_limpo"].str.len() >= MIN_CHARS].copy()
    df.reset_index(drop=True, inplace=True)
    df.to_csv(CACHE_DOCS, index=False)
    docs = list(df["texto_limpo"])

print(f"  Documentos: {len(docs):,}")

# ---------------------------------------------------------------------------
# 2. Embeddings (cache em disco — mesmo padrao do notebook de referencia)
# ---------------------------------------------------------------------------
if os.path.exists(CACHE_EMB):
    print(f"\n[cache] Carregando embeddings de '{CACHE_EMB}'...")
    embeddings = np.load(CACHE_EMB, allow_pickle=True)
else:
    print(f"\n[2/3] Gerando embeddings com '{MODELO_SBERT}'...")
    t0 = time.time()
    sentence_model = SentenceTransformer(MODELO_SBERT)
    embeddings = sentence_model.encode(docs, show_progress_bar=True)
    np.save(CACHE_EMB, embeddings, allow_pickle=True)
    print(f"  Embeddings gerados em {time.time()-t0:.1f}s  shape={embeddings.shape}")

print(f"  Shape dos embeddings: {embeddings.shape}")

# ---------------------------------------------------------------------------
# 3. Experimentos com diferentes min_topic_size
# ---------------------------------------------------------------------------
print(f"\n[3/3] Rodando {len(EXPERIMENTOS)} experimentos...")
print("-" * 65)

resultados = []

for mts in EXPERIMENTOS:
    print(f"\n  >> min_topic_size = {mts}")
    t0 = time.time()

    topic_model = BERTopic(
        min_topic_size=mts,
        verbose=False,
        calculate_probabilities=False,
    )
    topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)

    elapsed = time.time() - t0
    info = topic_model.get_topic_info()

    n_topicos   = len(info) - 1                        # exclui topico -1
    n_outliers  = int(info.loc[info["Topic"] == -1, "Count"].values[0]) if -1 in info["Topic"].values else 0
    pct_outlier = n_outliers / len(docs) * 100
    media_docs  = info[info["Topic"] != -1]["Count"].mean()

    resultados.append({
        "min_topic_size": mts,
        "n_topicos":      n_topicos,
        "n_outliers":     n_outliers,
        "pct_outlier":    pct_outlier,
        "media_docs_por_topico": media_docs,
        "elapsed_s":      elapsed,
        "info":           info,
        "topics":         topics,
        "model":          topic_model,
    })

    print(f"     Topicos encontrados : {n_topicos}")
    print(f"     Outliers (topic -1) : {n_outliers}  ({pct_outlier:.1f}%)")
    print(f"     Media docs/topico   : {media_docs:.1f}")
    print(f"     Tempo               : {elapsed:.1f}s")

    # Top-5 topicos
    top5 = info[info["Topic"] != -1].head(5)
    print("     Top-5 topicos:")
    for _, row in top5.iterrows():
        palavras = ", ".join(row["Representation"][:5])
        print(f"       Topico {int(row['Topic']):>3}  ({int(row['Count'])} docs)  [{palavras}]")

# ---------------------------------------------------------------------------
# 4. Tabela comparativa
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("RESUMO COMPARATIVO")
print("=" * 65)
df_res = pd.DataFrame([{k: v for k, v in r.items() if k not in ("info","topics","model")}
                        for r in resultados])
print(df_res.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

# ---------------------------------------------------------------------------
# 5. Visualizacoes comparativas
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    "BERTopic no SINAPI - Comparativo de min_topic_size",
    fontsize=14, fontweight="bold"
)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

cores = ["#2196F3", "#4CAF50", "#FF5722"]
labels_exp = [f"mts={r['min_topic_size']}" for r in resultados]

# (A) Numero de topicos vs min_topic_size
ax_a = fig.add_subplot(gs[0, 0])
valores_nt = [r["n_topicos"] for r in resultados]
bars = ax_a.bar(labels_exp, valores_nt, color=cores, edgecolor="white")
ax_a.bar_label(bars, padding=3, fontsize=9)
ax_a.set_title("N de topicos encontrados")
ax_a.set_ylabel("Topicos")
ax_a.set_ylim(0, max(valores_nt) * 1.15)

# (B) Percentual de outliers
ax_b = fig.add_subplot(gs[0, 1])
valores_out = [r["pct_outlier"] for r in resultados]
bars = ax_b.bar(labels_exp, valores_out, color=cores, edgecolor="white")
ax_b.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
ax_b.set_title("% de outliers (topico -1)")
ax_b.set_ylabel("% de documentos")
ax_b.set_ylim(0, max(valores_out) * 1.20 + 5)

# (C) Media de docs por topico
ax_c = fig.add_subplot(gs[0, 2])
valores_med = [r["media_docs_por_topico"] for r in resultados]
bars = ax_c.bar(labels_exp, valores_med, color=cores, edgecolor="white")
ax_c.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
ax_c.set_title("Media de docs por topico")
ax_c.set_ylabel("Documentos")
ax_c.set_ylim(0, max(valores_med) * 1.20)

# (D/E/F) Distribuicao dos tamanhos de topicos (um por experimento)
for i, res in enumerate(resultados):
    ax = fig.add_subplot(gs[1, i])
    info_sem_neg = res["info"][res["info"]["Topic"] != -1].copy()
    contagens = sorted(info_sem_neg["Count"].tolist(), reverse=True)
    ax.bar(range(len(contagens)), contagens, color=cores[i], edgecolor="white", linewidth=0.3)
    ax.set_title(f"mts={res['min_topic_size']}: dist. topicos\n"
                 f"({res['n_topicos']} topicos, {res['pct_outlier']:.1f}% outliers)")
    ax.set_xlabel("Topico (rank por tamanho)")
    ax.set_ylabel("N de documentos")

plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nGrafico salvo em: {OUTPUT_PNG}")
plt.show()

# ---------------------------------------------------------------------------
# 6. Palavras representativas por experimento (texto)
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("TOP PALAVRAS POR TOPICO (top-10 topicos de cada experimento)")
print("=" * 65)
for res in resultados:
    mts = res["min_topic_size"]
    print(f"\n  [ min_topic_size = {mts} ]")
    info_top = res["info"][res["info"]["Topic"] != -1].head(10)
    for _, row in info_top.iterrows():
        palavras = ", ".join(row["Representation"][:6])
        print(f"    Topico {int(row['Topic']):>3}  ({int(row['Count']):>4} docs)  {palavras}")

print("\n" + "=" * 65)
print("Experimento concluido.")
print("=" * 65)
