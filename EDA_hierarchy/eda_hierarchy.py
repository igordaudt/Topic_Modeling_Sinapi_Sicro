"""
EDA_hierarchy - Clustering hierarquico sobre os topicos do BERTopic
Modelagem de Topicos - PPGC

Pergunta motivadora: os 128 topicos encontrados via BERTopic (UMAP + HDBSCAN,
min_cluster_size=20) sobre o corpus combinado de itens (7.252 itens, real +
sintetico) podem ser reagrupados de forma util com clustering hierarquico?
Ha indicios de fragmentacao no EDA original (ex.: T81 e T90 tem exatamente as
mesmas palavras-chave — "resistencia dan, extensao resistencia, armado secao,
poste concreto" — mas ficaram como topicos separados).

Metodologia:
  1. Retreina o MESMO BERTopic (config identica a
     Prod_Match_Eramia_26/scripts/eda_bertopic.py, reaproveitada de
     'Topic Modeling/tarefa2c_preprocessing.py') sobre os embeddings ja
     cacheados, para obter o objeto `topic_model` com os 128 topicos.
  2. Usa `topic_model.hierarchical_topics(docs)` — clustering AGLOMERATIVO
     (ward linkage, distancia = 1 - similaridade de cosseno) sobre os vetores
     c-TF-IDF de cada topico. Isto E hierarchical clustering aplicado aos
     TOPICOS (nao aos itens individuais), o que é a forma recomendada pelo
     BERTopic para testar fusoes de topicos.
  3. Extrai a arvore de merges com as distancias, identifica os pares de
     topicos-folha que se fundem primeiro (menor distancia = mais
     redundantes) e cruza com o MAP medio por topico
     (data/topic_map_results.csv) para avaliar se a fusao faria sentido do
     ponto de vista de desempenho de retrieval.
  4. Gera dendrograma estatico (matplotlib/scipy) e um dendrograma
     interativo (plotly HTML, sem depender de kaleido).

Este script e os dados em data/ sao AUTOCONTIDOS: nao referenciam nada fora
da pasta 'Topic Modeling', para que este workspace continue independente do
repositorio Prod_Match_Eramia_26.
"""

from __future__ import annotations

import os
import re
import time

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from nltk.corpus import stopwords
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from hdbscan import HDBSCAN
from umap import UMAP
from bertopic import BERTopic

nltk.download("stopwords", quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ITEMS_TSV = os.path.join(DATA_DIR, "combined_items_all.tsv")
EMB_CACHE = os.path.join(DATA_DIR, "combined_items_all_embeddings.npy")
ITEM_TOPICS_REF = os.path.join(DATA_DIR, "item_topics.csv")
MAP_POR_TOPICO = os.path.join(DATA_DIR, "topic_map_results.csv")

OUT_DENDRO_PNG = os.path.join(BASE_DIR, "eda_hierarchy_dendrogram.png")
OUT_MERGES_CSV = os.path.join(BASE_DIR, "eda_hierarchy_merges.csv")
OUT_MD = os.path.join(BASE_DIR, "EDA_hierarchy_resultados.md")

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
MTS = 20
RANDOM_STATE = 42
UMAP_PARAMS = dict(n_neighbors=15, n_components=5, metric="cosine", min_dist=0.0, random_state=RANDOM_STATE)

# Threshold de distancia (escala 0-1, 1 - cos_sim) abaixo do qual um merge de
# topicos-folha e considerado candidato a fusao "redundante".
MERGE_DISTANCE_THRESHOLD = 0.35

SW_PT = set(stopwords.words("portuguese"))
SW_PT.update({"a", "e", "o", "as", "os", "um", "uma", "uns", "umas",
              "ao", "aos", "la", "so", "ha", "ja", "mas", "ou", "se"})

# Reaproveitado de Topic Modeling/tarefa2c_preprocessing.py
SW_SINAPI = {
    "para", "com", "em", "de", "do", "da", "dos", "das", "no", "na",
    "nos", "nas", "por", "ate", "sem", "sob", "sobre", "entre",
    "fornecimento", "instalacao", "execucao", "colocacao", "aplicacao",
    "assentamento", "fixacao", "montagem",
    "tipo", "simples", "duplo", "dupla", "normal", "padrao", "especial",
    "completo", "completa", "incluindo", "inclusive", "exceto",
    "equivalente", "equivalentes", "outros", "outras",
    "ou", "nao", "ate", "mais", "menos", "cada",
}
ALL_SW = SW_PT | SW_SINAPI


def preprocess_base(texto: str) -> str:
    texto = str(texto).replace("\n", " ").replace("\t", " ").replace("\r", " ")
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip().lower()


def preprocess_custom(texto: str) -> str:
    texto = preprocess_base(texto)
    tokens = texto.split()
    tokens = [
        t for t in tokens
        if t not in ALL_SW
        and not re.fullmatch(r"[\d,./\-]+", t)
        and len(t) > 1
    ]
    return " ".join(tokens)


def main() -> None:
    print("=" * 70)
    print("EDA_hierarchy - Clustering hierarquico sobre os topicos do BERTopic")
    print("=" * 70)

    # -------------------------------------------------------------------
    # 1. Carregar itens + embeddings cacheados (mesma config do EDA original)
    # -------------------------------------------------------------------
    items = pd.read_csv(ITEMS_TSV, sep="\t", dtype=str, encoding="utf-8")
    items["description"] = items["description"].fillna("")
    items["docs_cust"] = items["description"].apply(preprocess_custom)

    mask = items["docs_cust"].str.len() >= 3
    items = items[mask].reset_index(drop=True)
    print(f"\nItens validos apos pre-processamento: {len(items):,}")

    embeddings = np.load(EMB_CACHE)
    if embeddings.shape[0] != len(items):
        raise RuntimeError(
            f"Embeddings cacheados ({embeddings.shape[0]}) nao batem com o corpus "
            f"({len(items)}). Recompute os embeddings antes de rodar este script."
        )
    print(f"Embeddings carregados: {embeddings.shape}")

    # -------------------------------------------------------------------
    # 2. Retreinar o BERTopic original (HDBSCAN) para obter topic_model
    # -------------------------------------------------------------------
    umap_model = UMAP(**UMAP_PARAMS)
    hdbscan_model = HDBSCAN(
        min_cluster_size=MTS,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    vectorizer = CountVectorizer(stop_words=list(ALL_SW), ngram_range=(1, 2), min_df=3)

    print("\nRetreinando BERTopic (UMAP + HDBSCAN, mesma config do EDA original)...")
    t0 = time.time()
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        verbose=False,
        calculate_probabilities=False,
    )
    docs = list(items["docs_cust"])
    topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)
    elapsed = time.time() - t0

    info = topic_model.get_topic_info()
    n_topicos = len(info) - 1 if -1 in info["Topic"].values else len(info)
    n_outliers = int(info.loc[info["Topic"] == -1, "Count"].values[0]) if -1 in info["Topic"].values else 0
    print(f"Topicos: {n_topicos} | Outliers: {n_outliers} ({n_outliers/len(items)*100:.1f}%) | Tempo: {elapsed:.1f}s")

    # Checagem de reprodutibilidade frente ao item_topics.csv original
    if os.path.exists(ITEM_TOPICS_REF):
        ref = pd.read_csv(ITEM_TOPICS_REF, sep="\t", dtype=str, encoding="utf-8")
        if len(ref) == len(items):
            ref_topics = ref["topic"].astype(int).to_numpy()
            match_pct = (ref_topics == np.array(topics)).mean() * 100
            print(f"Concordancia com item_topics.csv de referencia: {match_pct:.1f}%")
        else:
            print("Aviso: item_topics.csv de referencia tem tamanho diferente do corpus atual; checagem pulada.")

    topic_words = {int(row["Topic"]): row["Representation"] for _, row in info.iterrows()}
    topic_count = {int(row["Topic"]): int(row["Count"]) for _, row in info.iterrows()}

    # -------------------------------------------------------------------
    # 3. Clustering hierarquico dos TOPICOS (agglomerative/ward sobre c-TF-IDF)
    # -------------------------------------------------------------------
    print("\nRodando hierarchical_topics() (agglomerative, ward, 1 - cos_sim sobre c-TF-IDF)...")
    hier_topics = topic_model.hierarchical_topics(docs)
    print(f"Arvore de merges gerada: {len(hier_topics)} nos internos "
          f"(para {n_topicos} topicos-folha).")

    hier_topics.to_csv(OUT_MERGES_CSV, sep="\t", index=False)
    print(f"Tabela de merges salva em: {OUT_MERGES_CSV}")

    # -------------------------------------------------------------------
    # 4. Dendrograma estatico (matplotlib), reconstruindo o linkage manualmente
    #    da mesma forma que o BERTopic faz por padrao, para nao depender de
    #    kaleido/plotly no export de imagem.
    # -------------------------------------------------------------------
    topics_sorted = sorted([t for t in topic_model.get_topics().keys() if t != -1])
    c_tf_idf = topic_model.c_tf_idf_[topic_model._outliers:]
    distance_matrix = 1 - cosine_similarity(c_tf_idf)
    np.fill_diagonal(distance_matrix, 0)
    distance_matrix = np.clip(distance_matrix, 0, None)
    condensed = squareform(distance_matrix, checks=False)
    linkage_matrix = sch.linkage(condensed, method="ward", optimal_ordering=True)

    labels = [
        f"T{t} ({topic_count.get(t, 0)}) " + "/".join(topic_words.get(t, [])[:2])
        for t in topics_sorted
    ]

    fig, ax = plt.subplots(figsize=(12, max(18, 0.16 * len(topics_sorted))))
    sch.dendrogram(
        linkage_matrix,
        labels=labels,
        orientation="left",
        color_threshold=MERGE_DISTANCE_THRESHOLD,
        ax=ax,
        leaf_font_size=6,
    )
    ax.axvline(MERGE_DISTANCE_THRESHOLD, color="gray", linestyle="--", linewidth=1,
               label=f"threshold = {MERGE_DISTANCE_THRESHOLD}")
    ax.set_xlabel("Distancia (1 - similaridade de cosseno, c-TF-IDF)")
    ax.set_title(f"Clustering hierarquico dos {n_topicos} topicos do BERTopic\n"
                 f"(ward linkage sobre vetores c-TF-IDF)")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DENDRO_PNG, dpi=150, bbox_inches="tight")
    print(f"Dendrograma salvo em: {OUT_DENDRO_PNG}")

    # Dendrograma interativo (plotly HTML, nao precisa de kaleido)
    try:
        fig_html = topic_model.visualize_hierarchy(hierarchical_topics=hier_topics)
        out_html = os.path.join(BASE_DIR, "eda_hierarchy_dendrogram.html")
        fig_html.write_html(out_html)
        print(f"Dendrograma interativo salvo em: {out_html}")
    except Exception as exc:  # visualizacao e opcional, nao deve travar o script
        print(f"Aviso: nao foi possivel gerar o dendrograma interativo ({exc}).")

    # -------------------------------------------------------------------
    # 5. Identificar merges de topicos-folha com menor distancia (candidatos
    #    a fusao por redundancia) e cruzar com o MAP medio por topico.
    # -------------------------------------------------------------------
    map_df = None
    if os.path.exists(MAP_POR_TOPICO):
        map_df = pd.read_csv(MAP_POR_TOPICO, sep=";")
        map_df["topic_id"] = map_df["topic_id"].astype(int)
        map_df = map_df.set_index("topic_id")

    id_to_topics = dict(zip(hier_topics["Parent_ID"].astype(int), hier_topics["Topics"]))

    def leaf_pairs_from(row) -> tuple[int, int] | None:
        """Retorna (topico_a, topico_b) se este no interno une exatamente 2 topicos-folha."""
        left_id = int(row["Child_Left_ID"])
        right_id = int(row["Child_Right_ID"])
        left_is_leaf = left_id in topics_sorted
        right_is_leaf = right_id in topics_sorted
        if left_is_leaf and right_is_leaf:
            return left_id, right_id
        return None

    leaf_merges = []
    for _, row in hier_topics.iterrows():
        pair = leaf_pairs_from(row)
        if pair is None:
            continue
        t_a, t_b = pair
        dist = float(row["Distance"])
        entry = {
            "topico_a": t_a,
            "kw_a": ", ".join(topic_words.get(t_a, [])[:5]),
            "topico_b": t_b,
            "kw_b": ", ".join(topic_words.get(t_b, [])[:5]),
            "distancia": dist,
        }
        if map_df is not None:
            for tt, suf in ((t_a, "a"), (t_b, "b")):
                if tt in map_df.index:
                    entry[f"map_{suf}"] = map_df.loc[tt, "map_medio"]
                    entry[f"n_consultas_{suf}"] = map_df.loc[tt, "n_queries"]
                else:
                    entry[f"map_{suf}"] = float("nan")
                    entry[f"n_consultas_{suf}"] = 0
            if not (pd.isna(entry["map_a"]) or pd.isna(entry["map_b"])):
                n_a, n_b = entry["n_consultas_a"], entry["n_consultas_b"]
                if (n_a + n_b) > 0:
                    entry["map_combinado_ponderado"] = (
                        entry["map_a"] * n_a + entry["map_b"] * n_b
                    ) / (n_a + n_b)
                entry["gap_map"] = abs(entry["map_a"] - entry["map_b"])
        leaf_merges.append(entry)

    leaf_merges_df = pd.DataFrame(leaf_merges).sort_values("distancia")
    candidatos = leaf_merges_df[leaf_merges_df["distancia"] <= MERGE_DISTANCE_THRESHOLD]
    print(f"\nMerges de topicos-folha com distancia <= {MERGE_DISTANCE_THRESHOLD}: "
          f"{len(candidatos)} de {len(leaf_merges_df)} merges diretos.")

    # -------------------------------------------------------------------
    # 6. Relatorio markdown
    # -------------------------------------------------------------------
    report: list[str] = []
    report.append("# EDA_hierarchy — Clustering hierarquico sobre os topicos do BERTopic\n")
    report.append(
        "Corpus e config identicos ao EDA original "
        "(`Prod_Match_Eramia_26/scripts/eda_bertopic.py`): "
        f"embeddings `{EMBEDDING_MODEL}`, UMAP {UMAP_PARAMS}, HDBSCAN(min_cluster_size={MTS}). "
        "Este workspace (`Topic Modeling/EDA_hierarchy`) e autocontido — os dados de entrada "
        "(itens, embeddings cacheados, topicos de referencia e MAP por topico) foram copiados "
        "para `data/`.\n"
    )
    report.append(f"- Topicos (HDBSCAN, retreinado aqui): **{n_topicos}**")
    report.append(f"- Outliers (topico -1): {n_outliers} ({n_outliers/len(items)*100:.1f}%)")
    if os.path.exists(ITEM_TOPICS_REF) and len(ref) == len(items):
        report.append(f"- Concordancia com `item_topics.csv` de referencia (Prod_Match_Eramia_26/eda): {match_pct:.1f}%")

    report.append(
        "\n## Metodo\n\n"
        "`BERTopic.hierarchical_topics()` aplica clustering hierarquico "
        "**aglomerativo** (ward linkage, distancia = 1 − similaridade de cosseno) "
        "sobre os vetores c-TF-IDF dos topicos ja encontrados pelo HDBSCAN — "
        "ou seja, hierarchical clustering entra aqui como uma etapa de **pos-processamento "
        "para fundir topicos redundantes**, e nao como substituto do HDBSCAN na etapa de "
        "clustering dos itens individuais (ver observacao no final).\n"
    )

    report.append(f"\n## Merges de topicos-folha com menor distancia (top 15)\n")
    report.append(
        "Pares de topicos que se fundem diretamente (sem outros topicos entre eles na arvore) "
        "com a menor distancia — os candidatos mais fortes a serem tratados como duplicatas.\n"
    )
    cols_present = [c for c in ["topico_a", "kw_a", "topico_b", "kw_b", "distancia",
                                 "map_a", "n_consultas_a", "map_b", "n_consultas_b",
                                 "map_combinado_ponderado", "gap_map"] if c in leaf_merges_df.columns]
    report.append("| " + " | ".join(cols_present) + " |")
    report.append("|" + "---|" * len(cols_present))
    for _, row in leaf_merges_df.head(15).iterrows():
        vals = []
        for c in cols_present:
            v = row[c]
            if isinstance(v, float):
                vals.append("-" if pd.isna(v) else f"{v:.3f}")
            else:
                vals.append(str(v))
        report.append("| " + " | ".join(vals) + " |")

    if map_df is not None and len(candidatos) > 0:
        gaps = candidatos["gap_map"].dropna()
        report.append(
            f"\nDos {len(candidatos)} merges com distancia <= {MERGE_DISTANCE_THRESHOLD}, "
            f"{len(gaps)} tem MAP conhecido para ambos os lados. Gap medio de MAP entre os "
            f"pares fundidos: **{gaps.mean():.3f}** (min {gaps.min():.3f}, max {gaps.max():.3f})."
        )

    report.append(
        f"\n## Reducao de topicos ao aplicar o threshold ({MERGE_DISTANCE_THRESHOLD})\n"
    )
    clusters_at_threshold = sch.fcluster(linkage_matrix, t=MERGE_DISTANCE_THRESHOLD, criterion="distance")
    n_super_topicos = len(set(clusters_at_threshold))
    report.append(
        f"Cortando o dendrograma em distancia {MERGE_DISTANCE_THRESHOLD}, os **{n_topicos} "
        f"topicos originais** colapsam em **{n_super_topicos} super-topicos**. "
        "O topico -1 (outliers) nao participa dessa fusao — ele continua sendo tratado como "
        "'sem cluster' pelo HDBSCAN e nao aparece na arvore hierarquica.\n"
    )

    report.append(
        "## Conclusao\n\n"
        "Faz sentido usar clustering hierarquico neste caso, mas como uma camada **sobre** os "
        "topicos ja encontrados (fusao de topicos redundantes), nao como substituto direto do "
        "HDBSCAN na etapa de clustering de itens — trocar o clustering de base por "
        "`AgglomerativeClustering` forcaria todo item a um cluster e eliminaria o conceito de "
        "outlier (hoje 23-24% dos itens), que se mostrou informativo (ver "
        "`eda_bertopic_resultados.md`). O dendrograma e a tabela de merges acima indicam os "
        "pares de topicos mais redundantes — usar esse resultado para uma etapa manual/assistida "
        "de fusao de topicos e a aplicacao mais segura de hierarchical clustering neste projeto.\n"
    )

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nRelatorio salvo em: {OUT_MD}")
    print("\nConcluido.")


if __name__ == "__main__":
    main()
