# EDA_hierarchy — Clustering hierarquico sobre os topicos do BERTopic

Corpus e config identicos ao EDA original (`Prod_Match_Eramia_26/scripts/eda_bertopic.py`): embeddings `paraphrase-multilingual-MiniLM-L12-v2`, UMAP {'n_neighbors': 15, 'n_components': 5, 'metric': 'cosine', 'min_dist': 0.0, 'random_state': 42}, HDBSCAN(min_cluster_size=20). Este workspace (`Topic Modeling/EDA_hierarchy`) e autocontido — os dados de entrada (itens, embeddings cacheados, topicos de referencia e MAP por topico) foram copiados para `data/`.

- Topicos (HDBSCAN, retreinado aqui): **128**
- Outliers (topico -1): 1694 (23.4%)
- Concordancia com `item_topics.csv` de referencia (Prod_Match_Eramia_26/eda): 100.0%

## Metodo

`BERTopic.hierarchical_topics()` aplica clustering hierarquico **aglomerativo** (ward linkage, distancia = 1 − similaridade de cosseno) sobre os vetores c-TF-IDF dos topicos ja encontrados pelo HDBSCAN — ou seja, hierarchical clustering entra aqui como uma etapa de **pos-processamento para fundir topicos redundantes**, e nao como substituto do HDBSCAN na etapa de clustering dos itens individuais (ver observacao no final).


## Merges de topicos-folha com menor distancia (top 15)

Pares de topicos que se fundem diretamente (sem outros topicos entre eles na arvore) com a menor distancia — os candidatos mais fortes a serem tratados como duplicatas.

| topico_a | kw_a | topico_b | kw_b | distancia | map_a | n_consultas_a | map_b | n_consultas_b | map_combinado_ponderado | gap_map |
|---|---|---|---|---|---|---|---|---|---|---|
| 90 | resistencia dan, dan, extensao resistencia, armado secao, extensao | 81 | resistencia dan, dan, extensao resistencia, armado secao, extensao | 0.000 | 0.953 | 22 | 0.957 | 21 | 0.955 | 0.005 |
| 73 | distancia, kg, carroceria, eixos, cv inclui | 101 | kg, cabine, cv inclui, peso bruto, total | 0.133 | 0.543 | 6 | 0.445 | 11 | 0.480 | 0.098 |
| 84 | metalico conexao, conexao anel, anel deslizante, deslizante, joelho graus | 127 | metalico conexao, deslizante tubo, conexao anel, anel deslizante, deslizante | 0.142 | - | 0 | - | 0 | - | - |
| 30 | bsp, rosca bsp, galvanizado rosca, ferro, ferro galvanizado | 28 | bsp, galvanizado rosca, rosca bsp, ferro galvanizado, ferro | 0.185 | 1.000 | 2 | - | 0 | - | - |
| 78 | reducao ferro, bucha reducao, bucha, bsp, galvanizado rosca | 54 | reducao ferro, niple, bsp, rosca bsp, galvanizado rosca | 0.209 | - | 0 | - | 0 | - | - |
| 96 | classe isolacao, nominal mm2, antichama, secao nominal, isolacao | 19 | antichama, cobre flexivel, classe isolacao, mm2 cabo, isolacao | 0.211 | - | 0 | - | 0 | - | - |
| 33 | tubo concreto, nominal mm, diametro nominal, encaixe, concreto aguas | 97 | bolsa diametro, pluviais classe, encaixe ponta, ponta bolsa, nominal mm | 0.259 | - | 0 | - | 0 | - | - |
| 56 | graus eletroduto, eletroduto aco, galvanizado eletrolitico, eletrolitico, eletrolitico diametro | 108 | rosca diametro, eletrolitico rosca, graus eletroduto, mm curva, eletroduto aco | 0.270 | - | 0 | - | 0 | - | - |
| 67 | usinado, servico, resistencia, latao cromado, classe | 113 | bomba, usinado, resistencia, servico, classe | 0.322 | 0.975 | 5 | 0.500 | 2 | 0.839 | 0.475 |
| 122 | fibra vidro, litros tampa, fibra, reforcado, reservatorio | 42 | litros, litros tampa, tampa caixa, asfaltica, caixa dagua | 0.336 | 0.950 | 5 | 0.932 | 13 | 0.937 | 0.017 |
| 77 | laje premoldada, cm piso, piso unidirecional, unidirecional, sobrecarga | 98 | laje premoldada, unidirecional sobrecarga, sobrecarga, unidirecional, premoldada | 0.344 | - | 0 | 1.000 | 1 | - | - |
| 59 | mm amianto, amianto, ondulada, fibrocimento, telha | 117 | amianto, fibrocimento, estrutural, telha, aba | 0.352 | 0.455 | 10 | 0.233 | 2 | 0.418 | 0.222 |
| 41 | 500, media, capa, folha, tensao nominal | 61 | capa, marco, folha, dobradicas, pronta | 0.381 | 0.264 | 5 | 0.296 | 10 | 0.285 | 0.031 |
| 66 | pvc rigido, eletroduto pvc, rigido, luva eletroduto, eletroduto | 103 | pvc rigido, rigido, curva graus, roscavel, longa | 0.403 | - | 0 | 1.000 | 1 | - | - |
| 125 | termoplastica, manta, mm nbr, lisa, pead | 83 | faces, termoplastica, bolsa bolsa, manta, mm nbr | 0.414 | 0.334 | 14 | 1.000 | 14 | 0.667 | 0.666 |

Dos 11 merges com distancia <= 0.35, 4 tem MAP conhecido para ambos os lados. Gap medio de MAP entre os pares fundidos: **0.149** (min 0.005, max 0.475).

## Reducao de topicos ao aplicar o threshold (0.35)

Cortando o dendrograma em distancia 0.35, os **128 topicos originais** colapsam em **114 super-topicos**. O topico -1 (outliers) nao participa dessa fusao — ele continua sendo tratado como 'sem cluster' pelo HDBSCAN e nao aparece na arvore hierarquica.

## Conclusao

Faz sentido usar clustering hierarquico neste caso, mas como uma camada **sobre** os topicos ja encontrados (fusao de topicos redundantes), nao como substituto direto do HDBSCAN na etapa de clustering de itens — trocar o clustering de base por `AgglomerativeClustering` forcaria todo item a um cluster e eliminaria o conceito de outlier (hoje 23-24% dos itens), que se mostrou informativo (ver `eda_bertopic_resultados.md`). O dendrograma e a tabela de merges acima indicam os pares de topicos mais redundantes — usar esse resultado para uma etapa manual/assistida de fusao de topicos e a aplicacao mais segura de hierarchical clustering neste projeto.

