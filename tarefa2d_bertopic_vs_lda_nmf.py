"""
Tarefa 2 - Experimento (d): BERTopic vs LDA vs NMF
Modelagem de Topicos - PPGC

Metodos comparados:
  1. BERTopic  - embeddings SBERT + UMAP + HDBSCAN + c-TF-IDF
                 (melhor config das tarefas 2a/2b/2c)
  2. LDA       - Latent Dirichlet Allocation (sklearn), bag-of-words
  3. NMF       - Non-negative Matrix Factorization (sklearn), TF-IDF

Coerencia: NPMI (Normalized PMI) calculado manualmente sobre o proprio
  corpus -- equivalente ao C_UCI do gensim, sem dependencia externa.
  NPMI(wi, wj) = PMI(wi,wj) / -log( P(wi,wj) )  ; media sobre pares do top-10

Diversidade: proporcao de palavras unicas no top-10 entre todos os topicos.

LDA e NMF usam n_topics = 50 (valor pratico para este corpus;
BERTopic encontra naturalmente 86 topicos, diferenca discutida na analise).
"""

import os, re, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from hdbscan import HDBSCAN
from umap import UMAP
from bertopic import BERTopic
import nltk
from nltk.corpus import stopwords

warnings.filterwarnings("ignore")
nltk.download("stopwords", quiet=True)

# ---------------------------------------------------------------------------
# Configuracao
# ---------------------------------------------------------------------------
CACHE_EMB   = os.path.join(os.path.dirname(__file__), "sinapi_embeddings.npy")
ARQUIVO_TSV = os.path.join(os.path.dirname(__file__), "sinapi_texto_jan26.tsv")
OUTPUT_PNG  = os.path.join(os.path.dirname(__file__), "tarefa2d_bertopic_vs_lda_nmf.png")

N_TOPICS    = 50        # k para LDA e NMF
MTS         = 20        # min_cluster_size BERTopic
RANDOM_STATE = 42
TOP_N       = 10        # palavras por topico para metricas

UMAP_PARAMS = dict(n_neighbors=15, n_components=5, metric="cosine",
                   min_dist=0.0, random_state=RANDOM_STATE)

# Stop words
SW_PT = set(stopwords.words("portuguese"))
SW_PT.update({"a","e","o","as","os","um","uma","la","so","ha","ja","mas","ou","se"})
SW_SINAPI = {
    "para","com","em","de","do","da","dos","das","no","na","nos","nas",
    "por","ate","sem","sob","sobre","entre","ao","aos",
    "fornecimento","instalacao","execucao","colocacao","aplicacao",
    "assentamento","fixacao","montagem",
    "tipo","simples","duplo","dupla","normal","padrao","especial",
    "completo","completa","incluindo","inclusive","exceto",
    "equivalente","equivalentes","outros","outras","ou","nao","mais","menos","cada",
}
ALL_SW = list(SW_PT | SW_SINAPI)

# ---------------------------------------------------------------------------
# 1. Pre-processamento (identico ao melhor resultado da tarefa 2c)
# ---------------------------------------------------------------------------
def preprocess(texto):
    t = str(texto).replace("\n"," ").replace("\t"," ").replace("\r"," ")
    t = re.sub(r"\s+", " ", t).strip().lower()
    tokens = [w for w in t.split()
              if w not in (SW_PT | SW_SINAPI)
              and not re.fullmatch(r"[\d,./\-]+", w)
              and len(w) > 1]
    return " ".join(tokens)

print("=" * 65)
print("Tarefa 2d - BERTopic vs LDA vs NMF")
print("=" * 65)

df = pd.read_csv(ARQUIVO_TSV, sep="\t", dtype=str, encoding="latin-1")
df["doc"] = df["descricao"].apply(preprocess)
df = df[df["doc"].str.len() >= 3].copy().reset_index(drop=True)
docs = list(df["doc"])
embeddings = np.load(CACHE_EMB, allow_pickle=True)
print(f"\nDocumentos : {len(docs):,}")
print(f"Embeddings : {embeddings.shape}")

# ---------------------------------------------------------------------------
# 2. Vocabulario compartilhado (para NPMI e LDA/NMF)
# ---------------------------------------------------------------------------
cv_shared = CountVectorizer(
    stop_words=ALL_SW, min_df=3, max_df=0.95, binary=True
)
dtm_bin = cv_shared.fit_transform(docs)          # (n_docs, n_vocab) binaria
vocab   = cv_shared.get_feature_names_out()
word2idx = {w: i for i, w in enumerate(vocab)}

print(f"Vocabulario compartilhado: {len(vocab):,} termos")

# ---------------------------------------------------------------------------
# 3. Metrica: NPMI coherence
# ---------------------------------------------------------------------------
def npmi_coherence(topics_words: list[list[str]], dtm_bin, word2idx: dict,
                   n_docs: int, top_n: int = TOP_N, eps: float = 1e-10) -> float:
    """
    Calcula coerencia media NPMI sobre os top_n unigrams de cada topico.
    Usa a matriz DTM binaria (presenca/ausencia) do corpus proprio.
    """
    scores = []
    for words in topics_words:
        # filtra apenas unigrams presentes no vocabulario
        valid = [w for w in words[:top_n] if w in word2idx and " " not in w]
        if len(valid) < 2:
            continue
        topic_score = []
        for i in range(len(valid)):
            wi = word2idx[valid[i]]
            p_wi = dtm_bin[:, wi].sum() / n_docs
            for j in range(i + 1, len(valid)):
                wj = word2idx[valid[j]]
                p_wj = dtm_bin[:, wj].sum() / n_docs
                # co-ocorrencia: ambas presentes no mesmo documento
                p_wij = dtm_bin[:, wi].multiply(dtm_bin[:, wj]).sum() / n_docs
                p_wij = max(p_wij, eps)
                pmi  = np.log(p_wij / (p_wi * p_wj + eps))
                npmi = pmi / (-np.log(p_wij + eps))
                topic_score.append(npmi)
        if topic_score:
            scores.append(np.mean(topic_score))
    return float(np.mean(scores)) if scores else 0.0

def diversity(topics_words: list[list[str]], top_n: int = TOP_N) -> float:
    all_w = [w for tw in topics_words for w in tw[:top_n]]
    return len(set(all_w)) / len(all_w) if all_w else 0.0

# ---------------------------------------------------------------------------
# 4. Experimento A — BERTopic
# ---------------------------------------------------------------------------
print("\n[1/3] BERTopic (HDBSCAN + UMAP + c-TF-IDF custom)...")
t0 = time.time()
topic_model = BERTopic(
    umap_model=UMAP(**UMAP_PARAMS),
    hdbscan_model=HDBSCAN(min_cluster_size=MTS, metric="euclidean",
                          cluster_selection_method="eom", prediction_data=True),
    vectorizer_model=CountVectorizer(stop_words=ALL_SW, ngram_range=(1,2), min_df=3),
    verbose=False, calculate_probabilities=False,
)
topics_bert, _ = topic_model.fit_transform(docs, embeddings=embeddings)
elapsed_bert = time.time() - t0

info_bert = topic_model.get_topic_info()
n_top_bert  = len(info_bert) - 1 if -1 in info_bert["Topic"].values else len(info_bert)
n_out_bert  = int(info_bert.loc[info_bert["Topic"]==-1,"Count"].values[0]) \
              if -1 in info_bert["Topic"].values else 0
pct_out_bert = n_out_bert / len(docs) * 100

# extrair top words (unigrams e bigramas): para NPMI usar somente unigrams
bert_words_all = [
    info_bert.loc[info_bert["Topic"]==t, "Representation"].values[0]
    for t in sorted(info_bert[info_bert["Topic"]!=-1]["Topic"].tolist())
]
bert_words_uni = [[w for w in tw if " " not in w] for tw in bert_words_all]

coh_bert = npmi_coherence(bert_words_uni, dtm_bin, word2idx, len(docs))
div_bert = diversity(bert_words_all)

print(f"  Topicos   : {n_top_bert}  |  Outliers: {n_out_bert} ({pct_out_bert:.1f}%)")
print(f"  Coerencia NPMI : {coh_bert:.4f}")
print(f"  Diversidade    : {div_bert:.4f}")
print(f"  Tempo          : {elapsed_bert:.1f}s")

# ---------------------------------------------------------------------------
# 5. Experimento B — LDA (sklearn)
# ---------------------------------------------------------------------------
print(f"\n[2/3] LDA (n_topics={N_TOPICS}, sklearn)...")
cv_lda = CountVectorizer(stop_words=ALL_SW, min_df=3, max_df=0.95)
dtm_lda = cv_lda.fit_transform(docs)
vocab_lda = cv_lda.get_feature_names_out()

t0 = time.time()
lda = LatentDirichletAllocation(
    n_components=N_TOPICS,
    random_state=RANDOM_STATE,
    learning_method="online",
    max_iter=30,
    n_jobs=-1,
)
lda.fit(dtm_lda)
elapsed_lda = time.time() - t0

# perplexidade
perp_lda = lda.perplexity(dtm_lda)

# top words por topico
lda_words = []
for comp in lda.components_:
    top_idx = comp.argsort()[:-TOP_N-1:-1]
    lda_words.append([vocab_lda[i] for i in top_idx])

# coerencia e diversidade (usa vocab compartilhado)
coh_lda = npmi_coherence(lda_words, dtm_bin, word2idx, len(docs))
div_lda = diversity(lda_words)

print(f"  Topicos   : {N_TOPICS}  |  Outliers: 0 (0.0%)")
print(f"  Perplexidade   : {perp_lda:.1f}")
print(f"  Coerencia NPMI : {coh_lda:.4f}")
print(f"  Diversidade    : {div_lda:.4f}")
print(f"  Tempo          : {elapsed_lda:.1f}s")

# ---------------------------------------------------------------------------
# 6. Experimento C — NMF (sklearn)
# ---------------------------------------------------------------------------
print(f"\n[3/3] NMF (n_components={N_TOPICS}, TF-IDF)...")
tfidf = TfidfVectorizer(stop_words=ALL_SW, min_df=3, max_df=0.95)
dtm_tfidf = tfidf.fit_transform(docs)
vocab_nmf = tfidf.get_feature_names_out()

t0 = time.time()
nmf = NMF(
    n_components=N_TOPICS,
    random_state=RANDOM_STATE,
    init="nndsvd",
    max_iter=300,
)
nmf.fit(dtm_tfidf)
elapsed_nmf = time.time() - t0

nmf_words = []
for comp in nmf.components_:
    top_idx = comp.argsort()[:-TOP_N-1:-1]
    nmf_words.append([vocab_nmf[i] for i in top_idx])

coh_nmf = npmi_coherence(nmf_words, dtm_bin, word2idx, len(docs))
div_nmf = diversity(nmf_words)

print(f"  Topicos   : {N_TOPICS}  |  Outliers: 0 (0.0%)")
print(f"  Coerencia NPMI : {coh_nmf:.4f}")
print(f"  Diversidade    : {div_nmf:.4f}")
print(f"  Tempo          : {elapsed_nmf:.1f}s")

# ---------------------------------------------------------------------------
# 7. Tabela comparativa
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("RESUMO COMPARATIVO")
print("=" * 65)
df_res = pd.DataFrame([
    {"Metodo":"BERTopic", "N_topicos":n_top_bert, "Outliers":n_out_bert,
     "Pct_out":pct_out_bert, "NPMI":coh_bert, "Diversidade":div_bert,
     "Tempo_s":elapsed_bert},
    {"Metodo":"LDA",      "N_topicos":N_TOPICS,   "Outliers":0,
     "Pct_out":0.0,       "NPMI":coh_lda,  "Diversidade":div_lda,
     "Tempo_s":elapsed_lda},
    {"Metodo":"NMF",      "N_topicos":N_TOPICS,   "Outliers":0,
     "Pct_out":0.0,       "NPMI":coh_nmf,  "Diversidade":div_nmf,
     "Tempo_s":elapsed_nmf},
])
print(df_res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ---------------------------------------------------------------------------
# 8. Top-10 topicos de cada metodo
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("TOP PALAVRAS POR TOPICO (top-10 maiores de cada metodo)")
print("=" * 65)

# BERTopic
print("\n  [ BERTopic ]")
top10_bert = info_bert[info_bert["Topic"]!=-1].head(10)
for _, row in top10_bert.iterrows():
    palavras = ", ".join(row["Representation"][:7])
    print(f"    T{int(row['Topic']):<3} ({int(row['Count']):>4} docs)  {palavras}")

# LDA — ordena por peso total do topico
print("\n  [ LDA ]")
topic_weights_lda = lda.transform(dtm_lda)       # (n_docs, n_topics)
topic_sizes_lda   = topic_weights_lda.sum(axis=0)
order_lda = topic_sizes_lda.argsort()[::-1]
for rank, t in enumerate(order_lda[:10]):
    palavras = ", ".join(lda_words[t][:7])
    peso = topic_sizes_lda[t]
    print(f"    T{t:<3} (peso {peso:6.1f})  {palavras}")

# NMF — ordena por peso total do topico
print("\n  [ NMF ]")
topic_weights_nmf = nmf.transform(dtm_tfidf)
topic_sizes_nmf   = topic_weights_nmf.sum(axis=0)
order_nmf = topic_sizes_nmf.argsort()[::-1]
for rank, t in enumerate(order_nmf[:10]):
    palavras = ", ".join(nmf_words[t][:7])
    peso = topic_sizes_nmf[t]
    print(f"    T{t:<3} (peso {peso:6.1f})  {palavras}")

# ---------------------------------------------------------------------------
# 9. Visualizacoes
# ---------------------------------------------------------------------------
metodos = ["BERTopic", "LDA", "NMF"]
cores   = ["#2196F3", "#FF9800", "#9C27B0"]
npmi_v  = [coh_bert, coh_lda, coh_nmf]
div_v   = [div_bert, div_lda, div_nmf]
ntop_v  = [n_top_bert, N_TOPICS, N_TOPICS]
tempo_v = [elapsed_bert, elapsed_lda, elapsed_nmf]

fig = plt.figure(figsize=(16, 10))
fig.suptitle("BERTopic vs LDA vs NMF no SINAPI", fontsize=14, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.40)

def bplot(ax, vals, titulo, ylabel, fmt="{:.4f}", note=None):
    bars = ax.bar(metodos, vals, color=cores, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(vals)*0.02,
                fmt.format(v), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(titulo, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(vals)*1.22)
    if note:
        ax.annotate(note, xy=(0.5,-0.18), xycoords="axes fraction",
                    ha="center", fontsize=7, color="gray")

bplot(fig.add_subplot(gs[0,0]), npmi_v,
      "Coerencia NPMI\n(maior = melhor)", "NPMI", note="top-10 unigrams, corpus proprio")

bplot(fig.add_subplot(gs[0,1]), div_v,
      "Diversidade de topicos\n(maior = melhor)", "Proporcao unica", fmt="{:.4f}")

bplot(fig.add_subplot(gs[0,2]), ntop_v,
      "N de topicos gerados", "Topicos", fmt="{:.0f}",
      note="BERTopic: automatico; LDA/NMF: fixo k=50")

bplot(fig.add_subplot(gs[1,0]), tempo_v,
      "Tempo de execucao (s)\n(apos embeddings)", "Segundos", fmt="{:.1f}s")

# Distribuicao de tamanho BERTopic
ax_b = fig.add_subplot(gs[1,1])
contagens_bert = sorted(
    info_bert[info_bert["Topic"]!=-1]["Count"].tolist(), reverse=True)
ax_b.bar(range(len(contagens_bert)), contagens_bert,
         color="#2196F3", edgecolor="white", linewidth=0.2)
ax_b.set_title("BERTopic: distribuicao topicos", fontsize=10)
ax_b.set_xlabel("Rank")
ax_b.set_ylabel("N docs")

# Distribuicao peso LDA vs NMF (normalizado)
ax_c = fig.add_subplot(gs[1,2])
lda_sorted = sorted(topic_sizes_lda / topic_sizes_lda.sum(), reverse=True)
nmf_sorted = sorted(topic_sizes_nmf / topic_sizes_nmf.sum(), reverse=True)
ax_c.plot(range(N_TOPICS), lda_sorted, color="#FF9800", linewidth=1.5, label="LDA")
ax_c.plot(range(N_TOPICS), nmf_sorted, color="#9C27B0", linewidth=1.5, label="NMF")
ax_c.set_title("LDA vs NMF: peso relativo\npor topico (rank)", fontsize=10)
ax_c.set_xlabel("Rank do topico")
ax_c.set_ylabel("Peso normalizado")
ax_c.legend()

plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nGrafico salvo em: {OUTPUT_PNG}")
plt.show()

print("\n" + "=" * 65)
print("Experimento concluido.")
print("=" * 65)
