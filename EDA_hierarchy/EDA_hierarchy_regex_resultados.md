# EDA_hierarchy_regex — Correlação entre a hierarquia de tópicos e as regras regex

Regras regex de `data/regex_param_rules.json` (copiado de `class_match/param_2.json`): 43 regras em 12 categorias (dimensional, massa, eletrico, hidraulico, mecanico, termico, material, cor, normativo, embalagem, modelo_classificacao, quimico). Cada item recebe um vetor binário (1 categoria matched / 0 não) a partir da descrição; o perfil de cada tópico é o log-lift `log((taxa_tópico+ε)/(taxa_corpus+ε))` por categoria — mede o quanto aquele tópico usa mais (ou menos) aquela família de atributo técnico do que a média do corpus.

- Tópicos-folha: 128 | Nós internos (merges): 127
- **Correlação observada** entre distância textual do merge (ward/c-TF-IDF) e distância de perfil regex (cosseno sobre log-lift): Pearson **r = 0.014** (p = 8.75e-01), Spearman **ρ = 0.043** (p = 6.35e-01).
- **Teste de permutação** (N=5000, embaralhando qual perfil regex cai em qual folha da mesma árvore): nula com r médio = -0.388 (dp 0.053); **p-valor = 0.0000** (fração de permutações com r ≥ observado).

## Interpretação

A correlação bruta observada na árvore real é fraca em termos absolutos (Pearson r=0.014, próximo de zero). Isoladamente isso pareceria dizer 'sem relação'. Mas o teste de permutação revela a comparação certa: quando o mesmo perfil regex é embaralhado entre as folhas da mesma topologia, a correlação nula cai para **-0.388 (dp 0.053)** — fortemente NEGATIVA. Isso acontece por um efeito mecânico de médias: ao subir na árvore, cada nó interno combina o perfil de cada vez mais tópicos-folha (ponderado por nº de itens), e a média de perfis aleatórios regride para a média do corpus — logo nós perto da raiz (maior distância textual) ficam artificialmente PARECIDOS entre si (menor distância regex) quando os perfis são aleatórios, gerando a correlação negativa espúria. A árvore real evita esse colapso: nós internos permanecem tecnicamente diferenciados mesmo perto da raiz, o que empurra r para perto de zero em vez de fortemente negativo — um desvio de 7.6 desvios-padrão acima da média nula, com **p-valor = 0.0000** (fração de 5000 permutações com r ≥ observado).

Conclusão prática: a hierarquia **não é arbitrária** do ponto de vista dos atributos técnicos capturados pelas regras regex — ela preserva heterogeneidade técnica real ao longo da árvore de um jeito que uma organização achatada/aleatória dos mesmos 128 tópicos não preservaria. Dito de outro modo: a correlação entre 'proximidade na hierarquia' e 'similaridade de perfil regex' é estatisticamente **mais consistente neste formato hierárquico** do que seria ao acaso — mas o efeito é sutil (evita um colapso artificial, não produz uma correlação positiva forte). Os merges nas tabelas abaixo mostram onde essa consistência é mais forte (perfis regex quase idênticos nos dois lados) e onde a árvore está unindo tópicos tecnicamente heterogêneos apesar da similaridade textual.


## Merges mais 'consistentes' (menor distância de perfil regex entre os lados fundidos)

| Lado A | Lado B | Dist. textual | Dist. regex |
|---|---|---|---|
| T78 (reducao ferro/bucha reducao) | T54 (reducao ferro/niple) | 0.209 | 0.000 |
| T76 (bsp/rosca bsp) | [3 tópicos: T78, T54, T46] | 0.439 | 0.000 |
| [2 tópicos: T78, T54] | T46 (luva reducao/reducao ferro) | 0.345 | 0.000 |
| T112 (predial nbr/5648) | T57 (naval/tubo pvc) | 0.801 | 0.000 |
| T49 (luva correr/luva pvc) | T5 (je/mm rede) | 0.487 | 0.003 |
| T121 (unipolar/blindado) | [3 tópicos: T99, T96, T19] | 0.768 | 0.004 |
| T126 (mm cor/cor marrom) | T119 (quente fria/mm cor) | 0.521 | 0.008 |
| T99 (reducao pvc/blindado) | [2 tópicos: T96, T19] | 0.497 | 0.009 |
| T91 (ferro/plug) | [6 tópicos: T30, T28, T76... (+3)] | 0.791 | 0.014 |
| T1 (parafuso/zincado) | T102 (polido/cabeca) | 0.817 | 0.015 |

## Merges menos 'consistentes' (maior distância de perfil regex — a árvore uniu tópicos tecnicamente distintos)

| Lado A | Lado B | Dist. textual | Dist. regex |
|---|---|---|---|
| [70 tópicos: T106, T16, T56... (+67)] | [4 tópicos: T62, T48, T2... (+1)] | 1.556 | 1.013 |
| [3 tópicos: T51, T71, T29] | [2 tópicos: T41, T61] | 1.166 | 0.839 |
| T94 (diametro nominal/fita aco) | T14 (cabo/mm cabo) | 0.868 | 0.807 |
| [2 tópicos: T53, T100] | T75 (forma/madeira) | 0.975 | 0.676 |
| T74 (bolsa/bolsa bolsa) | T88 (poste/poste concreto) | 0.460 | 0.652 |
| T38 (kgm2/chapa aco) | T109 (inclui caminhao/inclui inclui) | 0.726 | 0.635 |
| T122 (fibra vidro/litros tampa) | T42 (litros/litros tampa) | 0.336 | 0.615 |
| T115 (costura/tubo aco) | T20 (costura/leve dn) | 0.552 | 0.586 |
| T9 (adaptador pvc/adaptador) | T111 (roscavel flanges/vedacao mm) | 0.800 | 0.571 |
| [4 tópicos: T110, T65, T115... (+1)] | [5 tópicos: T51, T71, T29... (+2)] | 1.242 | 0.536 |

*Nota: cada linha é um nó interno da árvore (um merge); 'Lado A'/'Lado B' listam os tópicos (ou o cluster de tópicos) unidos naquele passo. Ver `eda_hierarchy_regex_profiles.csv` para o perfil regex completo de cada tópico-folha e `eda_hierarchy_regex_dendrogram.png` para a árvore com as folhas coloridas pela categoria regex dominante.*

