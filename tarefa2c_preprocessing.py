"""
Tarefa 2 - Experimento (c): Diferentes abordagens de pre-processamento
Modelagem de Topicos - PPGC

Design experimental:
  - Clustering e embeddings IDENTICOS em todos os experimentos
    (mesmos embeddings cacheados + HDBSCAN min_cluster_size=20 + UMAP fixo)
  - Varia APENAS o texto que alimenta o CountVectorizer (c-TF-IDF)
  - Efeito medido: qualidade das palavras-chave de cada topico

Experimentos:
  1. Baseline     : lowercase + normalizacao de espacos (idem tarefa 1)
  2. + Stop words : Exp1 + remocao de stop words PT (NLTK)
  3. + Custom     : Exp2 + remocao de numeros puros + stop words
                    customizadas do dominio SINAPI + bigramas no vectorizer

Metricas de qualidade dos topicos:
  - Diversidade  : proporcao de palavras unicas no top-5 entre todos os topicos
  - Comprimento  : comprimento medio das palavras-chave (conteudo > funcao)
  - Contaminacao : % de top-10 palavras que sao stop words ou numeros
"""

import os
import re
import time

import nltk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from hdbscan import HDBSCAN
from umap import UMAP
from bertopic import BERTopic

nltk.download("stopwords", quiet=True)

# ---------------------------------------------------------------------------
# Configuracao
# ---------------------------------------------------------------------------
ARQUIVO_TSV  = os.path.join(os.path.dirname(__file__), "sinapi_texto_jan26.tsv")
CACHE_EMB    = os.path.join(os.path.dirname(__file__), "sinapi_embeddings.npy")
OUTPUT_PNG   = os.path.join(os.path.dirname(__file__), "tarefa2c_preprocessing.png")

MTS          = 20
RANDOM_STATE = 42
UMAP_PARAMS  = dict(n_neighbors=15, n_components=5, metric="cosine",
                    min_dist=0.0, random_state=RANDOM_STATE)

# Stop words Portuguese (NLTK) + correcao de encoding
SW_PT = set(stopwords.words("portuguese"))
# Adiciona variantes sem acentos que aparecem apos lowercase em ASCII
SW_PT.update({"a", "e", "o", "as", "os", "um", "uma", "uns", "umas",
               "ao", "aos", "la", "so", "ha", "ja", "mas", "ou", "se"})

# Stop words customizadas para o dominio SINAPI
# Palavras muito frequentes em descricoes tecnicas que nao discriminam topicos
SW_SINAPI = {
    # preposicoes / artigos tecnicos
    "para", "com", "em", "de", "do", "da", "dos", "das", "no", "na",
    "nos", "nas", "por", "ate", "sem", "sob", "sobre", "entre",
    # verbos genericos de fornecimento
    "fornecimento", "instalacao", "execucao", "colocacao", "aplicacao",
    "assentamento", "fixacao", "montagem",
    # adjetivos genericos
    "tipo", "simples", "duplo", "dupla", "normal", "padrao", "especial",
    "completo", "completa", "incluindo", "inclusive", "exceto",
    "equivalente", "equivalentes", "outros", "outras",
    # conjuncoes / adverbios
    "ou", "nao", "ate", "mais", "menos", "cada",
}

# ---------------------------------------------------------------------------
# Funcoes de pre-processamento
# ---------------------------------------------------------------------------
def preprocess_base(texto: str) -> str:
    """Exp1: apenas lowercase + normalizacao de espacos."""
    texto = str(texto).replace("\n", " ").replace("\t", " ").replace("\r", " ")
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip().lower()

def preprocess_stopwords(texto: str) -> str:
    """Exp2: base + remocao de stop words PT."""
    texto = preprocess_base(texto)
    tokens = texto.split()
    tokens = [t for t in tokens if t not in SW_PT]
    return " ".join(tokens)

def preprocess_custom(texto: str) -> str:
    """Exp3: base + stop words PT + stop words SINAPI + remove numeros puros."""
    texto = preprocess_base(texto)
    tokens = texto.split()
    all_sw = SW_PT | SW_SINAPI
    tokens = [
        t for t in tokens
        if t not in all_sw
        and not re.fullmatch(r"[\d,./\-]+", t)   # remove tokens puramente numericos
        and len(t) > 1                            # remove tokens de 1 char
    ]
    return " ".join(tokens)

# ---------------------------------------------------------------------------
# 1. Carregar dados e embeddings
# ---------------------------------------------------------------------------
print("=" * 65)
print("Tarefa 2c - Experimento: Abordagens de Pre-processamento")
print("=" * 65)

df_raw = pd.read_csv(ARQUIVO_TSV, sep="\t", dtype=str, encoding="latin-1")
df_raw = df_raw[df_raw["descricao"].notna()].copy()
df_raw.reset_index(drop=True, inplace=True)

embeddings = np.load(CACHE_EMB, allow_pickle=True)
print(f"\nDocumentos : {len(df_raw):,}")
print(f"Embeddings : {embeddings.shape}")

# Aplica os tres pre-processamentos
df_raw["docs_base"] = df_raw["descricao"].apply(preprocess_base)
df_raw["docs_sw"]   = df_raw["descricao"].apply(preprocess_stopwords)
df_raw["docs_cust"] = df_raw["descricao"].apply(preprocess_custom)

# Filtra documentos vazios apos pre-processamento (mais agressivo no exp3)
mask = (
    (df_raw["docs_base"].str.len() >= 3) &
    (df_raw["docs_sw"].str.len()   >= 3) &
    (df_raw["docs_cust"].str.len() >= 3)
)
df_raw = df_raw[mask].copy()
df_raw.reset_index(drop=True, inplace=True)
emb = embeddings[df_raw.index.values] if len(df_raw) < len(embeddings) else embeddings
print(f"Documentos apos filtro (todos validos nos 3 exps): {len(df_raw):,}")

# ---------------------------------------------------------------------------
# 2. Definir experimentos
# ---------------------------------------------------------------------------
SW_PT_LIST = list(SW_PT)

experimentos = [
    {
        "nome":       "Baseline",
        "descricao":  "Lowercase + normalizacao espacos",
        "cor":        "#2196F3",
        "docs_col":   "docs_base",
        "vectorizer": CountVectorizer(min_df=2),
    },
    {
        "nome":       "+ Stop Words PT",
        "descricao":  "Baseline + remocao stop words PT (NLTK)",
        "cor":        "#4CAF50",
        "docs_col":   "docs_sw",
        "vectorizer": CountVectorizer(stop_words=SW_PT_LIST, min_df=2),
    },
    {
        "nome":       "+ Custom + Bigramas",
        "descricao":  "Baseline + stop PT + custom SINAPI + sem numeros + bigramas",
        "cor":        "#FF5722",
        "docs_col":   "docs_cust",
        "vectorizer": CountVectorizer(
            stop_words=list(SW_PT | SW_SINAPI),
            ngram_range=(1, 2),
            min_df=3,
        ),
    },
]

# ---------------------------------------------------------------------------
# 3. Metricas de qualidade
# ---------------------------------------------------------------------------
all_sw_for_metric = SW_PT | SW_SINAPI

def calc_metricas(info: pd.DataFrame) -> dict:
    """Calcula diversidade, comprimento medio e contaminacao das top palavras."""
    info_pos = info[info["Topic"] != -1]
    if info_pos.empty:
        return {"diversidade": 0, "compr_medio": 0, "contaminacao": 0}

    all_top5, all_top10 = [], []
    for _, row in info_pos.iterrows():
        words = row["Representation"]
        all_top5.extend(words[:5])
        all_top10.extend(words[:10])

    # Diversidade: palavras unicas / total de palavras no top-5
    diversidade = len(set(all_top5)) / len(all_top5) if all_top5 else 0

    # Comprimento medio das top-5 palavras
    comp_vals = [len(w) for w in all_top5 if w.strip()]
    compr_medio = np.mean(comp_vals) if comp_vals else 0

    # Contaminacao: % top-10 que sao stop words ou numeros puros
    cont_count = sum(
        1 for w in all_top10
        if w in all_sw_for_metric or re.fullmatch(r"[\d,./\-]+", w)
    )
    contaminacao = cont_count / len(all_top10) * 100 if all_top10 else 0

    return {
        "diversidade":   diversidade,
        "compr_medio":   compr_medio,
        "contaminacao":  contaminacao,
    }

# ---------------------------------------------------------------------------
# 4. Rodar experimentos
# ---------------------------------------------------------------------------
print(f"\n[Rodando {len(experimentos)} experimentos...]\n" + "-" * 65)

resultados = []

for exp in experimentos:
    nome  = exp["nome"]
    docs  = list(df_raw[exp["docs_col"]])
    print(f"\n  >> {nome}  ({exp['descricao']})")
    print(f"     Exemplo doc[0]: {docs[0][:80]}")

    umap_model = UMAP(**UMAP_PARAMS)
    hdbscan_model = HDBSCAN(
        min_cluster_size=MTS,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    t0 = time.time()
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=exp["vectorizer"],
        verbose=False,
        calculate_probabilities=False,
    )
    topics, _ = topic_model.fit_transform(docs, embeddings=emb)
    elapsed = time.time() - t0

    info = topic_model.get_topic_info()
    n_topicos  = len(info) - 1 if -1 in info["Topic"].values else len(info)
    n_outliers = int(info.loc[info["Topic"] == -1, "Count"].values[0]) \
                 if -1 in info["Topic"].values else 0
    pct_out    = n_outliers / len(docs) * 100
    media_docs = info[info["Topic"] != -1]["Count"].mean()
    metricas   = calc_metricas(info)

    print(f"     Topicos       : {n_topicos}")
    print(f"     Outliers      : {n_outliers} ({pct_out:.1f}%)")
    print(f"     Diversidade   : {metricas['diversidade']:.4f}")
    print(f"     Compr. medio  : {metricas['compr_medio']:.2f} chars")
    print(f"     Contaminacao  : {metricas['contaminacao']:.1f}%")
    print(f"     Tempo         : {elapsed:.1f}s")

    top5 = info[info["Topic"] != -1].head(5)
    print("     Top-5 topicos:")
    for _, row in top5.iterrows():
        palavras = ", ".join(row["Representation"][:6])
        print(f"       T{int(row['Topic']):<3} ({int(row['Count']):>4} docs)  [{palavras}]")

    resultados.append({
        "nome":          nome,
        "descricao":     exp["descricao"],
        "n_topicos":     n_topicos,
        "n_outliers":    n_outliers,
        "pct_outlier":   pct_out,
        "media_docs":    media_docs,
        "diversidade":   metricas["diversidade"],
        "compr_medio":   metricas["compr_medio"],
        "contaminacao":  metricas["contaminacao"],
        "elapsed_s":     elapsed,
        "info":          info,
        "topics":        topics,
        "cor":           exp["cor"],
    })

# ---------------------------------------------------------------------------
# 5. Tabela comparativa
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("RESUMO COMPARATIVO")
print("=" * 65)
df_res = pd.DataFrame([
    {k: v for k, v in r.items() if k not in ("info","topics")}
    for r in resultados
])
cols_print = ["nome", "n_topicos", "n_outliers", "pct_outlier",
              "diversidade", "compr_medio", "contaminacao", "elapsed_s"]
print(df_res[cols_print].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ---------------------------------------------------------------------------
# 6. Visualizacoes
# ---------------------------------------------------------------------------
labels = [r["nome"] for r in resultados]
cores  = [r["cor"]  for r in resultados]

fig = plt.figure(figsize=(16, 12))
fig.suptitle("BERTopic no SINAPI - Comparativo de Pre-processamento",
             fontsize=14, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)

def bar_plot(ax, values, titulo, ylabel, fmt="{:.0f}", note=None):
    bars = ax.bar(labels, values, color=cores, edgecolor="white")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(values)*0.02,
                fmt.format(v), ha="center", va="bottom", fontsize=9)
    ax.set_title(titulo)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.20)
    ax.tick_params(axis="x", labelsize=7)
    if note:
        ax.annotate(note, xy=(0.5, -0.18), xycoords="axes fraction",
                    ha="center", fontsize=7, color="gray")

bar_plot(fig.add_subplot(gs[0, 0]),
         [r["n_topicos"] for r in resultados],
         "N de topicos", "Topicos")

bar_plot(fig.add_subplot(gs[0, 1]),
         [r["contaminacao"] for r in resultados],
         "Contaminacao por stop words/numeros\n(top-10 palavras)", "% palavras",
         fmt="{:.1f}%",
         note="Menor = palavras-chave mais limpas")

bar_plot(fig.add_subplot(gs[0, 2]),
         [r["compr_medio"] for r in resultados],
         "Comprimento medio das top-5 palavras", "Chars",
         fmt="{:.2f}",
         note="Maior = mais palavras de conteudo")

bar_plot(fig.add_subplot(gs[1, 0]),
         [r["diversidade"] for r in resultados],
         "Diversidade do vocabulario\n(top-5 palavras)", "Unicidade",
         fmt="{:.4f}",
         note="Maior = menos repeticao entre topicos")

bar_plot(fig.add_subplot(gs[1, 1]),
         [r["pct_outlier"] for r in resultados],
         "% Outliers (topico -1)", "% documentos",
         fmt="{:.1f}%")

# Distribuicao de tamanhos - apenas exp3 para comparar com baseline
ax_comp = fig.add_subplot(gs[1, 2])
for res in resultados:
    info_pos = res["info"][res["info"]["Topic"] != -1]
    contagens = sorted(info_pos["Count"].tolist(), reverse=True)
    ax_comp.plot(range(len(contagens)), contagens,
                 color=res["cor"], linewidth=1.5, label=res["nome"])
ax_comp.set_title("Distribuicao de tamanho dos topicos\n(por rank)")
ax_comp.set_xlabel("Rank do topico")
ax_comp.set_ylabel("N de documentos")
ax_comp.legend(fontsize=7)

plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nGrafico salvo em: {OUTPUT_PNG}")
plt.show()

# ---------------------------------------------------------------------------
# 7. Top-10 topicos por experimento
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("TOP PALAVRAS POR TOPICO (top-10 de cada experimento)")
print("=" * 65)
for res in resultados:
    print(f"\n  [ {res['nome']} ]")
    top10 = res["info"][res["info"]["Topic"] != -1].head(10)
    for _, row in top10.iterrows():
        palavras = ", ".join(row["Representation"][:7])
        print(f"    T{int(row['Topic']):<3} ({int(row['Count']):>4} docs)  {palavras}")

print("\n" + "=" * 65)
print("Experimento concluido.")
print("=" * 65)
