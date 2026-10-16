"""
EDA_hierarchy_regex - Correlacao entre a hierarquia de topicos (BERTopic +
clustering hierarquico) e as regras regex de extracao de atributos tecnicos.

Pergunta motivadora: as ~43 regras regex de `data/regex_param_rules.json`
(originadas de class_match/param_2.json — 12 categorias tecnicas: dimensional,
massa, eletrico, hidraulico, mecanico, termico, material, cor, normativo,
embalagem, modelo_classificacao, quimico) sao um sinal TOTALMENTE
independente do BERTopic: nao usam embeddings nem c-TF-IDF, apenas casam
padroes de texto (unidades, normas, cores, etc.) na descricao de cada item.

Se a arvore hierarquica gerada em eda_hierarchy.py (ward linkage sobre
c-TF-IDF dos topicos) for uma estrutura "consistente" com a realidade do
dominio, entao topicos que se fundem cedo (baixa distancia textual) devem
tambem ter perfis de regras regex parecidos (mesma familia de atributos
tecnicos), e topicos que so se fundem perto da raiz devem ter perfis bem
diferentes. Este script mede exatamente essa correlacao e testa, via
permutacao, se ela e mais forte do que o esperado ao acaso — i.e., se a
hierarquia produz uma correlacao mais consistente do que uma organizacao
"achatada"/aleatoria dos mesmos 128 topicos.

Autocontido: le apenas arquivos de data/ (nada fora de 'Topic Modeling').
"""

from __future__ import annotations

import json
import os
import re
import time

import matplotlib as mpl
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from nltk.corpus import stopwords
from scipy.spatial.distance import squareform, cosine as cosine_distance
from scipy.stats import pearsonr, spearmanr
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
REGEX_RULES_JSON = os.path.join(DATA_DIR, "regex_param_rules.json")

OUT_PROFILES_CSV = os.path.join(BASE_DIR, "eda_hierarchy_regex_profiles.csv")
OUT_DENDRO_PNG = os.path.join(BASE_DIR, "eda_hierarchy_regex_dendrogram.png")
OUT_SCATTER_PNG = os.path.join(BASE_DIR, "eda_hierarchy_regex_scatter.png")
OUT_MD = os.path.join(BASE_DIR, "EDA_hierarchy_regex_resultados.md")

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
MTS = 20
RANDOM_STATE = 42
UMAP_PARAMS = dict(n_neighbors=15, n_components=5, metric="cosine", min_dist=0.0, random_state=RANDOM_STATE)
N_PERMUTATIONS = 5000

SW_PT = set(stopwords.words("portuguese"))
SW_PT.update({"a", "e", "o", "as", "os", "um", "uma", "uns", "umas",
              "ao", "aos", "la", "so", "ha", "ja", "mas", "ou", "se"})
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


def load_categoria_rules(path: str) -> dict[str, list[re.Pattern]]:
    """categoria -> lista de regex compiladas (todas as regras de todos os
    parametros daquela categoria, achatadas)."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)["parametros"]

    categoria_rules: dict[str, list[re.Pattern]] = {}
    n_ok, n_fail = 0, 0
    for categoria, parametros in raw.items():
        patterns = []
        for _parametro, regras in parametros.items():
            for _regra_id, pattern in regras.items():
                try:
                    patterns.append(re.compile(pattern, re.IGNORECASE))
                    n_ok += 1
                except re.error as exc:
                    n_fail += 1
                    print(f"  Aviso: regex invalida em {categoria} ({_parametro}.{_regra_id}): {exc}")
        categoria_rules[categoria] = patterns
    print(f"Regras regex carregadas: {n_ok} ok, {n_fail} invalidas, "
          f"{len(categoria_rules)} categorias.")
    return categoria_rules


def match_categorias(text: str, categoria_rules: dict[str, list[re.Pattern]]) -> dict[str, int]:
    return {
        categoria: int(any(p.search(text) for p in patterns))
        for categoria, patterns in categoria_rules.items()
    }


def main() -> None:
    print("=" * 70)
    print("EDA_hierarchy_regex - Correlacao hierarquia de topicos x regras regex")
    print("=" * 70)

    # -------------------------------------------------------------------
    # 1. Itens + embeddings (mesma config do EDA original)
    # -------------------------------------------------------------------
    items = pd.read_csv(ITEMS_TSV, sep="\t", dtype=str, encoding="utf-8")
    items["description"] = items["description"].fillna("")
    items["docs_cust"] = items["description"].apply(preprocess_custom)
    mask = items["docs_cust"].str.len() >= 3
    items = items[mask].reset_index(drop=True)
    print(f"\nItens validos: {len(items):,}")

    embeddings = np.load(EMB_CACHE)
    if embeddings.shape[0] != len(items):
        raise RuntimeError("Embeddings cacheados nao batem com o corpus atual.")

    # -------------------------------------------------------------------
    # 2. Retreinar BERTopic (identico a eda_hierarchy.py) e recomputar o
    #    linkage hierarquico dos topicos (ward sobre c-TF-IDF).
    # -------------------------------------------------------------------
    umap_model = UMAP(**UMAP_PARAMS)
    hdbscan_model = HDBSCAN(
        min_cluster_size=MTS, metric="euclidean",
        cluster_selection_method="eom", prediction_data=True,
    )
    vectorizer = CountVectorizer(stop_words=list(ALL_SW), ngram_range=(1, 2), min_df=3)

    print("\nRetreinando BERTopic (UMAP + HDBSCAN)...")
    t0 = time.time()
    topic_model = BERTopic(
        umap_model=umap_model, hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer, verbose=False, calculate_probabilities=False,
    )
    docs = list(items["docs_cust"])
    topics, _ = topic_model.fit_transform(docs, embeddings=embeddings)
    items["topic"] = topics
    print(f"Topicos: {len(set(topics)) - (1 if -1 in topics else 0)} "
          f"(tempo: {time.time() - t0:.1f}s)")

    topics_sorted = sorted([t for t in topic_model.get_topics().keys() if t != -1])
    n_leaves = len(topics_sorted)
    c_tf_idf = topic_model.c_tf_idf_[topic_model._outliers:]
    distance_matrix = 1 - cosine_similarity(c_tf_idf)
    np.fill_diagonal(distance_matrix, 0)
    distance_matrix = np.clip(distance_matrix, 0, None)
    condensed = squareform(distance_matrix, checks=False)
    linkage_matrix = sch.linkage(condensed, method="ward", optimal_ordering=True)

    topic_words = {int(row["Topic"]): row["Representation"] for _, row in topic_model.get_topic_info().iterrows()}

    # -------------------------------------------------------------------
    # 3. Perfil de regras regex por item -> por topico (excluindo -1)
    # -------------------------------------------------------------------
    print("\nAplicando regras regex por item...")
    categoria_rules = load_categoria_rules(REGEX_RULES_JSON)
    categorias = list(categoria_rules.keys())

    hits = items["description"].apply(preprocess_base).apply(
        lambda t: match_categorias(t, categoria_rules)
    )
    hits_df = pd.DataFrame(list(hits))
    hits_df.columns = [f"cat__{c}" for c in categorias]
    items = pd.concat([items, hits_df], axis=1)

    corpus_rate = items[[f"cat__{c}" for c in categorias]].mean()

    items_no_outlier = items[items["topic"] != -1]
    leaf_profile: dict[int, np.ndarray] = {}
    leaf_count: dict[int, int] = {}
    eps = 1e-3
    for t in topics_sorted:
        sub = items_no_outlier[items_no_outlier["topic"] == t]
        rate = sub[[f"cat__{c}" for c in categorias]].mean().to_numpy()
        lift = (rate + eps) / (corpus_rate.to_numpy() + eps)
        leaf_profile[t] = np.log(lift)
        leaf_count[t] = len(sub)

    profiles_rows = []
    for t in topics_sorted:
        rate = items_no_outlier[items_no_outlier["topic"] == t][[f"cat__{c}" for c in categorias]].mean()
        dominant_idx = int(np.argmax(leaf_profile[t]))
        profiles_rows.append({
            "topic": t,
            "n_items": leaf_count[t],
            "keywords": ", ".join(topic_words.get(t, [])[:5]),
            "dominant_categoria": categorias[dominant_idx],
            "dominant_lift": float(np.exp(leaf_profile[t][dominant_idx])),
            **{f"rate_{c}": float(rate[f"cat__{c}"]) for c in categorias},
        })
    profiles_df = pd.DataFrame(profiles_rows).sort_values("topic")
    profiles_df.to_csv(OUT_PROFILES_CSV, sep="\t", index=False)
    print(f"Perfis de regex por topico salvos em: {OUT_PROFILES_CSV}")

    # -------------------------------------------------------------------
    # 4. Percorrer o linkage bottom-up: distancia textual (ward) x
    #    distancia de perfil regex (cosseno sobre log-lift) em cada merge.
    # -------------------------------------------------------------------
    def build_merge_distances(profile_by_leaf_idx: list[np.ndarray], count_by_leaf_idx: list[int]):
        merged_profile = list(profile_by_leaf_idx)  # cresce para incluir merges
        merged_count = list(count_by_leaf_idx)
        text_d, regex_d = [], []
        for row in linkage_matrix:
            li, ri, dist, _cnt = row
            li, ri = int(li), int(ri)
            lp, lc = merged_profile[li], merged_count[li]
            rp, rc = merged_profile[ri], merged_count[ri]
            if lc + rc > 0:
                combined = (lp * lc + rp * rc) / (lc + rc)
            else:
                combined = (lp + rp) / 2
            rd = cosine_distance(lp, rp) if (np.any(lp) or np.any(rp)) else 0.0
            text_d.append(dist)
            regex_d.append(rd)
            merged_profile.append(combined)
            merged_count.append(lc + rc)
        return np.array(text_d), np.array(regex_d)

    profile_by_leaf_idx = [leaf_profile[t] for t in topics_sorted]
    count_by_leaf_idx = [leaf_count[t] for t in topics_sorted]

    text_dist, regex_dist = build_merge_distances(profile_by_leaf_idx, count_by_leaf_idx)

    # Rastreia quais topicos (ids reais) ficam sob cada no, so para a arvore
    # real, para dar rotulos legiveis aos merges no relatorio.
    node_topic_ids: list[list[int]] = [[t] for t in topics_sorted]
    for row in linkage_matrix:
        li, ri, _dist, _cnt = row
        node_topic_ids.append(node_topic_ids[int(li)] + node_topic_ids[int(ri)])

    def side_label(ids: list[int]) -> str:
        if len(ids) == 1:
            t = ids[0]
            kw = "/".join(topic_words.get(t, [])[:2])
            return f"T{t} ({kw})"
        shown = ", ".join(f"T{t}" for t in ids[:3])
        suffix = f"... (+{len(ids) - 3})" if len(ids) > 3 else ""
        return f"[{len(ids)} tópicos: {shown}{suffix}]"

    merge_left_label, merge_right_label = [], []
    for i, row in enumerate(linkage_matrix):
        li, ri, _dist, _cnt = row
        merge_left_label.append(side_label(node_topic_ids[int(li)]))
        merge_right_label.append(side_label(node_topic_ids[int(ri)]))

    r_obs, p_pearson = pearsonr(text_dist, regex_dist)
    rho_obs, p_spearman = spearmanr(text_dist, regex_dist)
    print(f"\nCorrelacao observada (arvore real): Pearson r={r_obs:.3f} (p={p_pearson:.2e}), "
          f"Spearman rho={rho_obs:.3f} (p={p_spearman:.2e})")

    # -------------------------------------------------------------------
    # 5. Teste de permutacao: embaralha quais perfis regex ficam em quais
    #    folhas da MESMA arvore (topologia e distancias textuais fixas),
    #    recalcula a correlacao. Isso simula uma organizacao "achatada"
    #    (sem relacao real entre posicao na hierarquia e perfil regex).
    # -------------------------------------------------------------------
    print(f"\nRodando teste de permutacao (N={N_PERMUTATIONS})...")
    rng = np.random.default_rng(RANDOM_STATE)
    null_r = np.empty(N_PERMUTATIONS)
    idx = np.arange(n_leaves)
    for i in range(N_PERMUTATIONS):
        perm = rng.permutation(idx)
        p_profiles = [profile_by_leaf_idx[j] for j in perm]
        p_counts = [count_by_leaf_idx[j] for j in perm]
        td, rd = build_merge_distances(p_profiles, p_counts)
        null_r[i] = pearsonr(td, rd)[0]

    p_value = float((null_r >= r_obs).mean())
    print(f"Nula (permutacoes): media r={null_r.mean():.3f}, dp={null_r.std():.3f}")
    print(f"p-valor (fracao de permutacoes com r >= observado): {p_value:.4f}")

    # -------------------------------------------------------------------
    # 6. Graficos
    # -------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(text_dist, regex_dist, alpha=0.6, s=25, color="#2196F3")
    m, b = np.polyfit(text_dist, regex_dist, 1)
    xs = np.linspace(text_dist.min(), text_dist.max(), 50)
    ax.plot(xs, m * xs + b, color="#FF5722", linewidth=2,
            label=f"Pearson r={r_obs:.3f} (p={p_pearson:.1e})")
    ax.set_xlabel("Distancia textual do merge (ward, c-TF-IDF)")
    ax.set_ylabel("Distancia de perfil regex (cosseno, log-lift por categoria)")
    ax.set_title("Cada merge da hierarquia: distancia textual vs. distancia de\nperfil regex dos dois lados fundidos (127 nos internos)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_SCATTER_PNG, dpi=150, bbox_inches="tight")
    print(f"\nGrafico de dispersao salvo em: {OUT_SCATTER_PNG}")

    # Dendrograma com folhas coloridas pela categoria regex dominante
    cmap = mpl.colormaps["tab20"].resampled(len(categorias))
    categoria_color = {c: cmap(i) for i, c in enumerate(categorias)}
    dominant_by_topic = dict(zip(profiles_df["topic"], profiles_df["dominant_categoria"]))

    labels = [
        f"T{t} ({leaf_count[t]}) [{dominant_by_topic[t]}] " + "/".join(topic_words.get(t, [])[:2])
        for t in topics_sorted
    ]
    fig2, ax2 = plt.subplots(figsize=(13, max(18, 0.16 * n_leaves)))
    ddata = sch.dendrogram(linkage_matrix, labels=labels, orientation="left", ax=ax2,
                            leaf_font_size=6, color_threshold=0, above_threshold_color="#888888")
    ax2.set_xlabel("Distancia (1 - similaridade de cosseno, c-TF-IDF)")
    ax2.set_title("Hierarquia dos topicos, folhas coloridas pela categoria regex dominante\n"
                  "(dominante = maior lift log(taxa_topico / taxa_corpus) entre as 12 categorias)")
    for lbl in ax2.get_ymajorticklabels():
        txt = lbl.get_text()
        t_id = int(txt.split(" ")[0][1:])
        lbl.set_color(categoria_color[dominant_by_topic[t_id]])
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", color=categoria_color[c], label=c)
               for c in categorias]
    ax2.legend(handles=handles, loc="lower right", fontsize=7, title="categoria dominante")
    plt.tight_layout()
    plt.savefig(OUT_DENDRO_PNG, dpi=150, bbox_inches="tight")
    print(f"Dendrograma colorido salvo em: {OUT_DENDRO_PNG}")

    # -------------------------------------------------------------------
    # 7. Relatorio
    # -------------------------------------------------------------------
    order = np.argsort(regex_dist)
    most_consistent = order[:10]
    least_consistent = order[-10:][::-1]

    def merge_desc(i: int) -> str:
        return f"nó interno #{i} — dist. textual {text_dist[i]:.3f}, dist. regex {regex_dist[i]:.3f}"

    report = []
    report.append("# EDA_hierarchy_regex — Correlação entre a hierarquia de tópicos e as regras regex\n")
    report.append(
        "Regras regex de `data/regex_param_rules.json` (copiado de `class_match/param_2.json`): "
        f"{sum(len(v) for v in categoria_rules.values())} regras em {len(categorias)} categorias "
        f"({', '.join(categorias)}). Cada item recebe um vetor binário (1 categoria matched / 0 não) "
        "a partir da descrição; o perfil de cada tópico é o log-lift `log((taxa_tópico+ε)/(taxa_corpus+ε))` "
        "por categoria — mede o quanto aquele tópico usa mais (ou menos) aquela família de atributo "
        "técnico do que a média do corpus.\n"
    )
    report.append(
        f"- Tópicos-folha: {n_leaves} | Nós internos (merges): {len(text_dist)}\n"
        f"- **Correlação observada** entre distância textual do merge (ward/c-TF-IDF) e distância de "
        f"perfil regex (cosseno sobre log-lift): Pearson **r = {r_obs:.3f}** (p = {p_pearson:.2e}), "
        f"Spearman **ρ = {rho_obs:.3f}** (p = {p_spearman:.2e}).\n"
        f"- **Teste de permutação** (N={N_PERMUTATIONS}, embaralhando qual perfil regex cai em qual "
        f"folha da mesma árvore): nula com r médio = {null_r.mean():.3f} (dp {null_r.std():.3f}); "
        f"**p-valor = {p_value:.4f}** (fração de permutações com r ≥ observado)."
    )

    report.append(
        "\n## Interpretação\n\n"
        + (
            f"A correlação bruta observada na árvore real é fraca em termos absolutos "
            f"(Pearson r={r_obs:.3f}, próximo de zero). Isoladamente isso pareceria dizer 'sem relação'. "
            f"Mas o teste de permutação revela a comparação certa: quando o mesmo perfil regex é "
            f"embaralhado entre as folhas da mesma topologia, a correlação nula cai para "
            f"**{null_r.mean():.3f} (dp {null_r.std():.3f})** — fortemente NEGATIVA. Isso acontece por um "
            f"efeito mecânico de médias: ao subir na árvore, cada nó interno combina o perfil de cada vez "
            f"mais tópicos-folha (ponderado por nº de itens), e a média de perfis aleatórios regride para a "
            f"média do corpus — logo nós perto da raiz (maior distância textual) ficam artificialmente "
            f"PARECIDOS entre si (menor distância regex) quando os perfis são aleatórios, gerando a "
            f"correlação negativa espúria. A árvore real evita esse colapso: nós internos permanecem "
            f"tecnicamente diferenciados mesmo perto da raiz, o que empurra r para perto de zero em vez de "
            f"fortemente negativo — um desvio de {(r_obs - null_r.mean()) / null_r.std():.1f} desvios-padrão "
            f"acima da média nula, com **p-valor = {p_value:.4f}** (fração de {N_PERMUTATIONS} permutações "
            f"com r ≥ observado).\n\n"
            + (
                "Conclusão prática: a hierarquia **não é arbitrária** do ponto de vista dos atributos "
                "técnicos capturados pelas regras regex — ela preserva heterogeneidade técnica real ao "
                "longo da árvore de um jeito que uma organização achatada/aleatória dos mesmos 128 tópicos "
                "não preservaria. Dito de outro modo: a correlação entre 'proximidade na hierarquia' e "
                "'similaridade de perfil regex' é estatisticamente **mais consistente neste formato "
                "hierárquico** do que seria ao acaso — mas o efeito é sutil (evita um colapso artificial, "
                "não produz uma correlação positiva forte). Os merges nas tabelas abaixo mostram onde essa "
                "consistência é mais forte (perfis regex quase idênticos nos dois lados) e onde a árvore "
                "está unindo tópicos tecnicamente heterogêneos apesar da similaridade textual."
                if p_value < 0.05 else
                "Não há evidência estatística (neste teste) de que a estrutura hierárquica captura mais "
                "sinal de atributos técnicos regex do que uma organização aleatória dos mesmos tópicos."
            )
        )
        + "\n"
    )

    report.append("\n## Merges mais 'consistentes' (menor distância de perfil regex entre os lados fundidos)\n")
    report.append("| Lado A | Lado B | Dist. textual | Dist. regex |")
    report.append("|---|---|---|---|")
    for i in most_consistent:
        report.append(f"| {merge_left_label[i]} | {merge_right_label[i]} | {text_dist[i]:.3f} | {regex_dist[i]:.3f} |")

    report.append("\n## Merges menos 'consistentes' (maior distância de perfil regex — a árvore uniu tópicos tecnicamente distintos)\n")
    report.append("| Lado A | Lado B | Dist. textual | Dist. regex |")
    report.append("|---|---|---|---|")
    for i in least_consistent:
        report.append(f"| {merge_left_label[i]} | {merge_right_label[i]} | {text_dist[i]:.3f} | {regex_dist[i]:.3f} |")

    report.append(
        "\n*Nota: cada linha é um nó interno da árvore (um merge); 'Lado A'/'Lado B' listam os tópicos "
        "(ou o cluster de tópicos) unidos naquele passo. Ver `eda_hierarchy_regex_profiles.csv` para o "
        "perfil regex completo de cada tópico-folha e `eda_hierarchy_regex_dendrogram.png` para a árvore "
        "com as folhas coloridas pela categoria regex dominante.*\n"
    )

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nRelatorio salvo em: {OUT_MD}")
    print("\nConcluido.")


if __name__ == "__main__":
    main()
