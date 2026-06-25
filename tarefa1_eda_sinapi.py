"""
Tarefa 1 - Exploracao do Dataset SINAPI
Modelagem de Topicos - PPGC

Criterio: Explorar o dataset resumindo caracteristicas basicas:
  - Numero de documentos
  - Numero de tokens
  - Quantidade de caracteres
  - Visualizacoes da distribuicao por tamanho
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import nltk
import re
import os

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
ARQUIVO_TSV = os.path.join(os.path.dirname(__file__), "sinapi_texto_jan26.tsv")
COLUNA_TEXTO = "descricao"
MIN_CHARS = 5  # documentos com menos que isso são descartados

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ---------------------------------------------------------------------------
# 1. Carregar dados
# ---------------------------------------------------------------------------
df = pd.read_csv(ARQUIVO_TSV, sep="\t", dtype=str, encoding="latin-1")
print("=" * 60)
print("SINAPI - Exploracao do Dataset")
print("=" * 60)
print(f"\nColunas: {list(df.columns)}")
print(f"Shape inicial: {df.shape}")

# Garantir que a coluna de texto existe
assert COLUNA_TEXTO in df.columns, f"Coluna '{COLUNA_TEXTO}' não encontrada no arquivo."

# ---------------------------------------------------------------------------
# 2. Limpeza mínima (seguindo padrão do notebook de referência)
# ---------------------------------------------------------------------------
def preprocess(texto: str) -> str:
    texto = str(texto)
    texto = texto.replace("\n", " ").replace("\t", " ").replace("\r", " ")
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip().lower()

df["texto_limpo"] = df[COLUNA_TEXTO].apply(preprocess)

# Remover documentos muito curtos
antes = len(df)
df = df[df["texto_limpo"].str.len() >= MIN_CHARS].copy()
df.reset_index(drop=True, inplace=True)
descartados = antes - len(df)

# ---------------------------------------------------------------------------
# 3. Métricas por documento
# ---------------------------------------------------------------------------
df["n_chars"] = df["texto_limpo"].str.len()
df["n_tokens"] = df["texto_limpo"].apply(
    lambda t: len(nltk.word_tokenize(t, language="portuguese"))
)

# ---------------------------------------------------------------------------
# 4. Resumo estatístico
# ---------------------------------------------------------------------------
n_docs = len(df)
total_chars = df["n_chars"].sum()
total_tokens = df["n_tokens"].sum()
vocab = set()
for t in df["texto_limpo"]:
    vocab.update(nltk.word_tokenize(t, language="portuguese"))

SEP = "-" * 60
print(f"\n{SEP}")
print(f"  Documentos (apos filtragem):  {n_docs:>10,}")
print(f"  Documentos descartados:       {descartados:>10,}")
print(f"  Total de tokens:              {total_tokens:>10,}")
print(f"  Vocabulario unico:            {len(vocab):>10,}")
print(f"  Total de caracteres:          {total_chars:>10,}")
print(SEP)
print("\n  Estatisticas de comprimento (caracteres):")
print(df["n_chars"].describe().rename({
    "count": "contagem", "mean": "media", "std": "desvio-padrao",
    "min": "minimo", "25%": "Q1", "50%": "mediana", "75%": "Q3", "max": "maximo"
}).to_string())
print("\n  Estatisticas de comprimento (tokens):")
print(df["n_tokens"].describe().rename({
    "count": "contagem", "mean": "media", "std": "desvio-padrao",
    "min": "minimo", "25%": "Q1", "50%": "mediana", "75%": "Q3", "max": "maximo"
}).to_string())

# Percentual de documentos muito curtos
pct_curtos = (df["n_chars"] <= 30).sum() / n_docs * 100
print(f"\n  Docs com <= 30 caracteres:    {pct_curtos:.1f}%")

# ---------------------------------------------------------------------------
# 5. Amostras extremas
# ---------------------------------------------------------------------------
print(f"\n{SEP}")
print("  5 documentos mais curtos (chars):")
for _, row in df.nsmallest(5, "n_chars").iterrows():
    print(f"    [{row['codigo']}] ({row['n_chars']} chars) {row['texto_limpo'][:80]}")

print("\n  5 documentos mais longos (chars):")
for _, row in df.nlargest(5, "n_chars").iterrows():
    print(f"    [{row['codigo']}] ({row['n_chars']} chars) {row['texto_limpo'][:80]}...")

# ---------------------------------------------------------------------------
# 6. Visualizações
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("SINAPI - Distribuicao por Tamanho dos Documentos", fontsize=15, fontweight="bold")

# (A) Histograma de caracteres
ax = axes[0, 0]
ax.hist(df["n_chars"], bins=40, color="#2196F3", edgecolor="white", linewidth=0.5)
ax.axvline(df["n_chars"].median(), color="tomato", linestyle="--", linewidth=1.5,
           label=f"Mediana: {df['n_chars'].median():.0f}")
ax.axvline(df["n_chars"].mean(), color="orange", linestyle="--", linewidth=1.5,
           label=f"Média: {df['n_chars'].mean():.0f}")
ax.set_title("Distribuicao - N de Caracteres")
ax.set_xlabel("Caracteres por documento")
ax.set_ylabel("Frequencia")
ax.legend(fontsize=9)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

# (B) Histograma de tokens
ax = axes[0, 1]
ax.hist(df["n_tokens"], bins=30, color="#4CAF50", edgecolor="white", linewidth=0.5)
ax.axvline(df["n_tokens"].median(), color="tomato", linestyle="--", linewidth=1.5,
           label=f"Mediana: {df['n_tokens'].median():.0f}")
ax.axvline(df["n_tokens"].mean(), color="orange", linestyle="--", linewidth=1.5,
           label=f"Média: {df['n_tokens'].mean():.1f}")
ax.set_title("Distribuicao - N de Tokens")
ax.set_xlabel("Tokens por documento")
ax.set_ylabel("Frequencia")
ax.legend(fontsize=9)

# (C) Boxplot lado a lado (chars e tokens normalizados)
ax = axes[1, 0]
data_box = [df["n_chars"].values, df["n_tokens"].values]
bp = ax.boxplot(data_box, patch_artist=True, notch=False,
                medianprops=dict(color="white", linewidth=2))
bp["boxes"][0].set_facecolor("#2196F3")
bp["boxes"][1].set_facecolor("#4CAF50")
ax.set_xticks([1, 2])
ax.set_xticklabels(["Caracteres", "Tokens"])
ax.set_title("Boxplot - Distribuicao de Tamanho")
ax.set_ylabel("Quantidade")

# (D) Comprimento acumulado (CDF) de caracteres
ax = axes[1, 1]
sorted_chars = np.sort(df["n_chars"].values)
cdf = np.arange(1, len(sorted_chars) + 1) / len(sorted_chars)
ax.plot(sorted_chars, cdf * 100, color="#9C27B0", linewidth=1.8)
# Marcadores nos percentis 25, 50, 75, 90
for pct in [25, 50, 75, 90]:
    val = np.percentile(df["n_chars"], pct)
    ax.axvline(val, color="gray", linestyle=":", linewidth=1)
    ax.text(val + 2, pct - 3, f"P{pct}={val:.0f}", fontsize=8, color="dimgray")
ax.set_title("CDF - Caracteres por Documento")
ax.set_xlabel("N de caracteres")
ax.set_ylabel("% acumulado de documentos")
ax.set_ylim(0, 103)
ax.grid(True, alpha=0.3)

plt.tight_layout()
output_path = os.path.join(os.path.dirname(__file__), "tarefa1_distribuicao.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\n  Gráfico salvo em: {output_path}")
plt.show()

print("\n" + "=" * 60)
print("Exploracao concluida.")
print("=" * 60)
