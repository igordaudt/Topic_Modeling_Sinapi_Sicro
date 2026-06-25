"""
Tarefa 2 - Experimento (e): Comparar datasets SINAPI vs SICRO
Modelagem de Topicos - PPGC

SINAPI: Sistema Nacional de Pesquisa de Custos e Indices da Construcao Civil
  -> construcao de edificacoes (CEF/IBGE)  |  4.851 itens
SICRO:  Sistema de Custos Referenciais de Obras
  -> infraestrutura rodoviaria (DNIT)       |  1.693 itens

Mesma pipeline BERTopic (melhor config das tarefas 2a-2c):
  - Embeddings: paraphrase-multilingual-MiniLM-L12-v2
  - HDBSCAN min_cluster_size=10 (adaptado ao corpus menor do SICRO)
  - Custom preprocessing + bigramas (melhor de 2c)
  - UMAP random_state=42

Metricas comparadas:
  - Estatisticas basicas do corpus (EDA)
  - N de topicos, outliers
  - Coerencia NPMI (top-10 unigrams, corpus proprio)
  - Diversidade de vocabulario
  - Analise qualitativa dos topicos e sobreposicao de vocabulario
"""

import os, re, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from hdbscan import HDBSCAN
from umap import UMAP
from bertopic import BERTopic
import nltk
from nltk.corpus import stopwords

warnings.filterwarnings("ignore")
nltk.download("stopwords", quiet=True)
nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

# ---------------------------------------------------------------------------
# Configuracao
# ---------------------------------------------------------------------------
DIR = os.path.dirname(__file__)
SINAPI_TSV   = os.path.join(DIR, "sinapi_texto_jan26.tsv")
SICRO_TXT    = os.path.join(DIR, "sicro_texto_jan_26.txt")
EMB_SINAPI   = os.path.join(DIR, "sinapi_embeddings.npy")
EMB_SICRO    = os.path.join(DIR, "sicro_embeddings.npy")
OUTPUT_PNG   = os.path.join(DIR, "tarefa2e_datasets.png")

MODELO_SBERT = "paraphrase-multilingual-MiniLM-L12-v2"
MTS          = 10          # min_cluster_size para ambos os corpus
RANDOM_STATE = 42
TOP_N        = 10

UMAP_PARAMS = dict(n_neighbors=15, n_components=5, metric="cosine",
                   min_dist=0.0, random_state=RANDOM_STATE)

SW_PT = set(stopwords.words("portuguese"))
SW_PT.update({"a","e","o","as","os","um","uma","la","so","ha","ja","mas","ou","se"})
SW_SINAPI = {
    "para","com","em","de","do","da","dos","das","no","na","nos","nas",
    "por","ate","sem","sob","sobre","entre","ao","aos",
    "fornecimento","instalacao","execucao","colocacao","aplicacao",
    "assentamento","fixacao","montagem",
    "tipo","simples","duplo","dupla","normal","padrao","especial",
    "completo","completa","incluindo","inclusive","exceto",
    "equivalente","equivalentes","outros","outras","nao","mais","menos","cada",
}
ALL_SW = list(SW_PT | SW_SINAPI)

# ---------------------------------------------------------------------------
# Funcoes auxiliares
# ---------------------------------------------------------------------------
def preprocess(texto: str) -> str:
    t = str(texto).replace("\n"," ").replace("\t"," ").replace("\r"," ")
    t = re.sub(r"\s+", " ", t).strip().lower()
    tokens = [w for w in t.split()
              if w not in (SW_PT | SW_SINAPI)
              and not re.fullmatch(r"[\d,./\-]+", w)
              and len(w) > 1]
    return " ".join(tokens)

def n_tokens(texto: str) -> int:
    return len(texto.split())

def npmi_coherence(topics_words, dtm_bin, word2idx, n_docs, top_n=TOP_N, eps=1e-10):
    scores = []
    for words in topics_words:
        valid = [w for w in words[:top_n] if w in word2idx and " " not in w]
        if len(valid) < 2:
            continue
        ts = []
        for i in range(len(valid)):
            wi = word2idx[valid[i]]
            p_wi = dtm_bin[:, wi].sum() / n_docs
            for j in range(i + 1, len(valid)):
                wj = word2idx[valid[j]]
                p_wj = dtm_bin[:, wj].sum() / n_docs
                p_wij = max(dtm_bin[:, wi].multiply(dtm_bin[:, wj]).sum() / n_docs, eps)
                pmi  = np.log(p_wij / (p_wi * p_wj + eps))
                npmi = pmi / (-np.log(p_wij + eps))
                ts.append(npmi)
        if ts:
            scores.append(np.mean(ts))
    return float(np.mean(scores)) if scores else 0.0

def diversity(topics_words, top_n=TOP_N):
    all_w = [w for tw in topics_words for w in tw[:top_n]]
    return len(set(all_w)) / len(all_w) if all_w else 0.0

def run_bertopic(docs, embeddings, label):
    print(f"\n  Rodando BERTopic em [{label}]...")
    t0 = time.time()
    model = BERTopic(
        umap_model=UMAP(**UMAP_PARAMS),
        hdbscan_model=HDBSCAN(min_cluster_size=MTS, metric="euclidean",
                              cluster_selection_method="eom", prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words=ALL_SW, ngram_range=(1,2), min_df=2),
        verbose=False, calculate_probabilities=False,
    )
    topics, _ = model.fit_transform(docs, embeddings=embeddings)
    elapsed = time.time() - t0
    info = model.get_topic_info()
    return model, topics, info, elapsed

# ---------------------------------------------------------------------------
# 1. Carregar e pre-processar os dois datasets
# ---------------------------------------------------------------------------
print("=" * 65)
print("Tarefa 2e - Comparacao de Datasets: SINAPI vs SICRO")
print("=" * 65)

# SINAPI
df_sinapi = pd.read_csv(SINAPI_TSV, sep="\t", dtype=str, encoding="latin-1")
df_sinapi["doc"] = df_sinapi["descricao"].apply(preprocess)
df_sinapi = df_sinapi[df_sinapi["doc"].str.len() >= 3].copy().reset_index(drop=True)
df_sinapi["n_tok"] = df_sinapi["doc"].apply(n_tokens)
df_sinapi["n_chr"] = df_sinapi["descricao"].str.len()
docs_sinapi = list(df_sinapi["doc"])

# SICRO
df_sicro = pd.read_csv(SICRO_TXT, sep="\t", dtype=str, encoding="latin-1",
                        on_bad_lines="skip")
df_sicro.columns = [c.strip() for c in df_sicro.columns]
# normaliza nomes de colunas (podem vir com acento)
col_desc = [c for c in df_sicro.columns if "escri" in c.lower()][0]
df_sicro = df_sicro.rename(columns={col_desc: "descricao"})
df_sicro["doc"] = df_sicro["descricao"].apply(preprocess)
df_sicro = df_sicro[df_sicro["doc"].str.len() >= 3].copy().reset_index(drop=True)
df_sicro["n_tok"] = df_sicro["doc"].apply(n_tokens)
df_sicro["n_chr"] = df_sicro["descricao"].str.len()
docs_sicro = list(df_sicro["doc"])

# ---------------------------------------------------------------------------
# 2. EDA comparativa
# ---------------------------------------------------------------------------
print("\n" + "-"*65)
print("EDA COMPARATIVA")
print("-"*65)
for nome, df in [("SINAPI", df_sinapi), ("SICRO", df_sicro)]:
    all_tokens = " ".join(df["doc"]).split()
    vocab_size = len(set(all_tokens))
    print(f"\n  [{nome}]")
    print(f"    Documentos      : {len(df):,}")
    print(f"    Total tokens    : {len(all_tokens):,}")
    print(f"    Vocabulario     : {vocab_size:,}")
    print(f"    Chars  med/max  : {df['n_chr'].median():.0f} / {df['n_chr'].max()}")
    print(f"    Tokens med/max  : {df['n_tok'].median():.0f} / {df['n_tok'].max()}")

# Vocabulario compartilhado
vocab_sinapi = set(" ".join(docs_sinapi).split())
vocab_sicro  = set(" ".join(docs_sicro).split())
overlap = vocab_sinapi & vocab_sicro
print(f"\n  Vocabulario compartilhado : {len(overlap):,} termos")
print(f"  Exclusivo SINAPI          : {len(vocab_sinapi - vocab_sicro):,}")
print(f"  Exclusivo SICRO           : {len(vocab_sicro - vocab_sinapi):,}")

# ---------------------------------------------------------------------------
# 3. Embeddings
# ---------------------------------------------------------------------------
if os.path.exists(EMB_SINAPI):
    emb_sinapi = np.load(EMB_SINAPI, allow_pickle=True)
    print(f"\n[cache] SINAPI embeddings: {emb_sinapi.shape}")
else:
    print("\nGerando SINAPI embeddings...")
    model_sbert = SentenceTransformer(MODELO_SBERT)
    emb_sinapi = model_sbert.encode(docs_sinapi, show_progress_bar=True)
    np.save(EMB_SINAPI, emb_sinapi, allow_pickle=True)

if os.path.exists(EMB_SICRO):
    emb_sicro = np.load(EMB_SICRO, allow_pickle=True)
    print(f"[cache] SICRO  embeddings: {emb_sicro.shape}")
else:
    print("\nGerando SICRO embeddings...")
    model_sbert = SentenceTransformer(MODELO_SBERT)
    emb_sicro = model_sbert.encode(docs_sicro, show_progress_bar=True)
    np.save(EMB_SICRO, emb_sicro, allow_pickle=True)
    print(f"  Shape: {emb_sicro.shape}")

# ---------------------------------------------------------------------------
# 4. BERTopic nos dois corpus
# ---------------------------------------------------------------------------
model_sin, topics_sin, info_sin, t_sin = run_bertopic(docs_sinapi, emb_sinapi, "SINAPI")
model_sic, topics_sic, info_sic, t_sic = run_bertopic(docs_sicro,  emb_sicro,  "SICRO")

# Metricas
def metricas_bertopic(info, docs, label):
    n_top = len(info) - 1 if -1 in info["Topic"].values else len(info)
    n_out = int(info.loc[info["Topic"]==-1,"Count"].values[0]) \
            if -1 in info["Topic"].values else 0
    pct   = n_out / len(docs) * 100

    # NPMI
    cv = CountVectorizer(stop_words=ALL_SW, min_df=2, binary=True)
    dtm = cv.fit_transform(docs)
    w2i = {w: i for i, w in enumerate(cv.get_feature_names_out())}
    topic_words = [
        info.loc[info["Topic"]==t,"Representation"].values[0]
        for t in sorted(info[info["Topic"]!=-1]["Topic"].tolist())
    ]
    words_uni = [[w for w in tw if " " not in w] for tw in topic_words]
    coh = npmi_coherence(words_uni, dtm, w2i, len(docs))
    div = diversity(topic_words)
    return {"label":label,"n_top":n_top,"n_out":n_out,"pct_out":pct,
            "npmi":coh,"div":div,"topic_words":topic_words}

met_sin = metricas_bertopic(info_sin, docs_sinapi, "SINAPI")
met_sic = metricas_bertopic(info_sic, docs_sicro,  "SICRO")

# ---------------------------------------------------------------------------
# 5. Resumo comparativo
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("RESUMO COMPARATIVO")
print("=" * 65)
df_comp = pd.DataFrame([
    {"Dataset":"SINAPI","Docs":len(docs_sinapi),"Topicos":met_sin["n_top"],
     "Outliers":met_sin["n_out"],"Pct_out":met_sin["pct_out"],
     "NPMI":met_sin["npmi"],"Diversidade":met_sin["div"],"Tempo_s":t_sin},
    {"Dataset":"SICRO", "Docs":len(docs_sicro), "Topicos":met_sic["n_top"],
     "Outliers":met_sic["n_out"],"Pct_out":met_sic["pct_out"],
     "NPMI":met_sic["npmi"],"Diversidade":met_sic["div"],"Tempo_s":t_sic},
])
print(df_comp.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ---------------------------------------------------------------------------
# 6. Top-10 topicos de cada dataset
# ---------------------------------------------------------------------------
print("\n" + "=" * 65)
print("TOP PALAVRAS POR TOPICO")
print("=" * 65)
for nome, info in [("SINAPI", info_sin), ("SICRO", info_sic)]:
    print(f"\n  [ {nome} ] (top-10 topicos)")
    top10 = info[info["Topic"]!=-1].head(10)
    for _, row in top10.iterrows():
        palavras = ", ".join(row["Representation"][:7])
        print(f"    T{int(row['Topic']):<3} ({int(row['Count']):>4} docs)  {palavras}")

# Palavras exclusivas mais frequentes por dataset
print("\n" + "=" * 65)
print("VOCABULARIO EXCLUSIVO (top-20 palavras mais frequentes)")
print("=" * 65)
cnt_sin = Counter(" ".join(docs_sinapi).split())
cnt_sic = Counter(" ".join(docs_sicro).split())
excl_sin = [(w,c) for w,c in cnt_sin.most_common() if w not in vocab_sicro][:20]
excl_sic = [(w,c) for w,c in cnt_sic.most_common() if w not in vocab_sinapi][:20]
print("\n  Exclusivas SINAPI:", ", ".join(f"{w}({c})" for w,c in excl_sin))
print("  Exclusivas SICRO :", ", ".join(f"{w}({c})" for w,c in excl_sic))

# ---------------------------------------------------------------------------
# 7. Visualizacoes
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(16, 12))
fig.suptitle("Comparacao de Datasets: SINAPI vs SICRO (BERTopic)",
             fontsize=14, fontweight="bold")
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.40)

datasets = ["SINAPI", "SICRO"]
cores    = ["#2196F3", "#FF9800"]

def bplot(ax, vals, titulo, ylabel, fmt="{:.4f}", note=None):
    bars = ax.bar(datasets, vals, color=cores, edgecolor="white", width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(vals)*0.02,
                fmt.format(v), ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title(titulo, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(vals)*1.22)
    if note:
        ax.annotate(note, xy=(0.5,-0.18), xycoords="axes fraction",
                    ha="center", fontsize=7, color="gray")

bplot(fig.add_subplot(gs[0,0]),
      [met_sin["npmi"], met_sic["npmi"]],
      "Coerencia NPMI\n(maior = melhor)", "NPMI")

bplot(fig.add_subplot(gs[0,1]),
      [met_sin["div"], met_sic["div"]],
      "Diversidade de topicos\n(maior = melhor)", "Proporcao unica", fmt="{:.4f}")

bplot(fig.add_subplot(gs[0,2]),
      [met_sin["pct_out"], met_sic["pct_out"]],
      "% Outliers (topico -1)", "% documentos", fmt="{:.1f}%")

# Distribuicao topicos SINAPI
ax_sin = fig.add_subplot(gs[1,0])
cnt_sin_t = sorted(info_sin[info_sin["Topic"]!=-1]["Count"].tolist(), reverse=True)
ax_sin.bar(range(len(cnt_sin_t)), cnt_sin_t, color="#2196F3", edgecolor="white", linewidth=0.2)
ax_sin.set_title(f"SINAPI: dist. topicos ({met_sin['n_top']} topicos)", fontsize=10)
ax_sin.set_xlabel("Rank")
ax_sin.set_ylabel("N docs")

# Distribuicao topicos SICRO
ax_sic = fig.add_subplot(gs[1,1])
cnt_sic_t = sorted(info_sic[info_sic["Topic"]!=-1]["Count"].tolist(), reverse=True)
ax_sic.bar(range(len(cnt_sic_t)), cnt_sic_t, color="#FF9800", edgecolor="white", linewidth=0.2)
ax_sic.set_title(f"SICRO: dist. topicos ({met_sic['n_top']} topicos)", fontsize=10)
ax_sic.set_xlabel("Rank")
ax_sic.set_ylabel("N docs")

# Vocabulario: diagrama de venn simplificado (barras)
ax_voc = fig.add_subplot(gs[1,2])
voc_vals = [len(vocab_sinapi - vocab_sicro),
            len(overlap),
            len(vocab_sicro - vocab_sinapi)]
voc_labels = ["Excl.\nSINAPI", "Compartilhado", "Excl.\nSICRO"]
voc_cores  = ["#2196F3", "#9E9E9E", "#FF9800"]
bars = ax_voc.bar(voc_labels, voc_vals, color=voc_cores, edgecolor="white")
for bar, v in zip(bars, voc_vals):
    ax_voc.text(bar.get_x()+bar.get_width()/2, bar.get_height()+20,
                f"{v:,}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax_voc.set_title("Vocabulario apos pre-processamento", fontsize=10)
ax_voc.set_ylabel("N de termos")
ax_voc.set_ylim(0, max(voc_vals)*1.15)

plt.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nGrafico salvo em: {OUTPUT_PNG}")
plt.show()

print("\n" + "=" * 65)
print("Experimento concluido.")
print("=" * 65)
