# Plano de reformulação científica — TableRAG com SLMs locais

Resposta ao parecer. O revisor não está pedindo mais experimentos: está pedindo
que o trabalho passe de "relatório de engenharia experimental" para um artigo
com pergunta científica, variável controlada e hipótese falsificável.

Data: 2026-09-14. Números produzidos hoje a partir dos CSVs existentes.

---

## 1. O que o revisor está pedindo, destilado

| # | Objeção | O que falta de concreto |
|---|---|---|
| G1 | "Não constitui um problema científico sólido" | Hipótese explícita e falsificável sobre **o que muda** quando o modelo é pequeno |
| G2 | "A quantização é característica experimental, não variável científica" | Comparação controlada de precisão com **capacidade fixa**, medindo memória, latência e degradação |
| G3 | "Não se traduz em análise sobre quais aspectos são desafiadores" | Decomposição da tarefa por **operação exigida** e por **modo de falha** |
| G4 | "Um pipeline end-to-end não chega a ser avaliado" | Retrieval **e** geração no mesmo dataset, com decomposição do erro |
| G5 | "Não esclarece controle de variância, significância, dificuldade" | IC, testes pareados, correção múltipla, tamanho de efeito |
| G6 | "Comparar com trabalhos anteriores não é simples" | Rodar no split oficial de teste, com a métrica oficial |

---

## 2. A nova formulação científica

### Pergunta central

> Quando um pipeline TableRAG é executado com modelos pequenos e quantizados
> em hardware local, **qual gargalo passa a dominar** — o acesso à informação
> da tabela ou a execução simbólica sobre ela? E estratégias de seleção de
> contexto atuam sobre qual deles?

Isso é científico porque separa dois mecanismos que o pipeline confunde, e
prediz resultados diferentes conforme qual domina.

### Hipóteses

**H1 (a do revisor).** Modelos menores têm raciocínio simbólico inferior;
seleção de contexto compensa parcialmente essa limitação. Predição: o ganho da
seleção de contexto cresce conforme a capacidade do modelo diminui.

**→ H1 é FALSIFICADA pelos seus próprios dados.** Ver §3.1. Isso é um
resultado, não um problema: é o que dá ao artigo uma tese própria em vez de
confirmar o esperado.

**H2 (a que os dados sustentam).** Seleção de contexto repara déficits de
**informação**, não de **execução simbólica**. O ganho que um modelo extrai do
retrieval é previsto pela fração da sua massa de erro que é informacional, e
**não** pela contagem de parâmetros.

**H3 (o que a quantização testa).** Reduzir a precisão degrada preferencialmente
a execução simbólica — aderência ao esquema, composição de agregações, fidelidade
numérica — e não o acesso à informação. Predição derivada de H2: conforme a
quantização aumenta, a fração de falha simbólica cresce e **o ganho do retrieval
encolhe**, com capacidade mantida constante.

H3 é o que transforma quantização de condição em variável: ela move o mecanismo
postulado por H2 dentro de uma mesma família de modelo.

---

## 3. Evidência já disponível (produzida hoje, sem experimento novo)

### 3.1 H1 é falsificada

Ganho do melhor método de contexto sobre zero-shot, por modelo, pareado por
pergunta com IC bootstrap de 95%:

| Modelo | params ativos | zero-shot | melhor | **ganho** |
|---|---|---|---|---|
| gemma4:e4b | 4.0 B | 0.199 | 0.496 | **+0.297** |
| gpt-oss-120b | 5.1 B (MoE) | 0.335 | 0.624 | **+0.259** |
| llama-3.3-70b | 70 B | 0.221 | 0.472 | **+0.251** |
| llama3.2:3b | 3.2 B | 0.143 | 0.318 | **+0.175** |
| qwen2.5-coder:7b | 7.6 B | 0.258 | 0.417 | **+0.159** |
| deepseek-coder:6.7b | 7.0 B | 0.218 | 0.305 | **+0.087** |

**Spearman(parâmetros ativos, ganho) = −0.314, p = 0.544.** Sem relação.
O menor modelo (3.2 B) ganha *menos* que o de 70 B. Todos os 24 contrastes
método×modelo são significativos após Holm (p < 0.001), então "retrieval ajuda"
é sólido — o que não se sustenta é que ele compense **capacidade**.

### 3.2 H2 é sustentada

Definindo *falha simbólica* = alucinação de esquema + agregação errada
(como fração de todas as respostas do modelo no seu melhor método):

| Modelo | ganho | alucinação esquema | agregação errada | **falha simbólica** |
|---|---|---|---|---|
| gemma4:e4b | +0.297 | 0.043 | 0.189 | 0.232 |
| gpt-oss-120b | +0.259 | 0.018 | 0.082 | 0.100 |
| llama-3.3-70b | +0.251 | 0.079 | 0.182 | 0.261 |
| llama3.2:3b | +0.175 | 0.137 | 0.310 | 0.447 |
| qwen2.5-coder:7b | +0.159 | 0.078 | 0.248 | 0.326 |
| deepseek-coder:6.7b | +0.087 | 0.120 | 0.328 | 0.448 |

| Preditor do ganho | Spearman ρ | p |
|---|---|---|
| parâmetros ativos | −0.314 | 0.544 |
| acurácia zero-shot | +0.029 | 0.957 |
| alucinação de esquema | −0.657 | 0.156 |
| agregação errada | −0.771 | 0.072 |
| **falha simbólica (soma)** | **−0.886** | **0.019** |

O mecanismo prediz o ganho; a capacidade não. **Ressalva honesta: n = 6
modelos.** É exatamente por isso que a varredura de quantização importa — ela
adiciona pontos com capacidade fixa.

### 3.3 Decomposição da tarefa (G3)

Acurácia média entre modelos, por operação exigida:

| Operação | acurácia | n perguntas |
|---|---|---|
| count | 0.567 | 323 |
| lookup | 0.464 | 175 |
| arithmetic | 0.435 | 27 |
| superlative | 0.369 | 300 |
| aggregation | 0.363 | 13 |
| comparison | 0.316 | 88 |
| **ordinal** | **0.200** | 74 |

Classificador léxico validado contra as 53 perguntas com forma lógica
lambda-DCS anotada: **69,8% de concordância**. Limitação declarada no texto.

**Achado de projeto, não de modelo:** perguntas ordinais ("quem veio depois de
X?") são as mais difíceis porque **o esquema não expõe a ordem das linhas**.
Apenas ~3% das 2.108 tabelas têm coluna de índice, e só 2,3% das consultas
ordinais usam `ROWID`/`OFFSET` — os modelos tentam simular adjacência com
comparação de valores (`WHERE name > 'Fairfield' ORDER BY name`), o que é
semanticamente errado. A etapa de normalização do próprio pipeline descarta
informação posicional exigida por 7,4% do WTQ. Isso é uma contribuição sobre
**design de pipelines TableRAG**, e responde diretamente a G3.

### 3.4 Resultado negativo que vale reportar

Acurácia é essencialmente **plana** em relação à largura (≤4, 5–6, 7–9, 10+
colunas) e à altura (≤10, 11–25, 26–50, 50+ linhas) da tabela, para todos os
seis modelos. Contradiz a intuição de que tabelas grandes penalizam modelos
pequenos, e implica que o benefício da seleção de contexto **não** vem de
reduzir o tamanho do contexto.

### 3.5 Confundimento encontrado no próprio benchmark (G2)

`ollama show` revela que **`deepseek-coder:6.7b` é servido em Q4_0 enquanto
todos os outros locais são Q4_K_M**. A quantização já variava sem controle
entre os modelos comparados — e o modelo Q4_0 é justamente o de menor ganho
(+0.087) e maior falha simbólica (0.448). O parecer está correto neste ponto,
e agora há um número para citar. Registrado em `src/evaluation/model_registry.py`.

### 3.6 Rigor estatístico (G5) — implementado

- IC de Wilson por célula, IC bootstrap pareado (10.000 reamostragens **de
  perguntas**, não de linhas) para todas as diferenças
- McNemar exato pareado para cada método vs zero-shot
- Correção de Holm-Bonferroni sobre as 24 comparações
- Diferença-em-diferenças entre modelos, com IC bootstrap
- Casos completos **por comparação**, não globais: exigir completude global
  descartaria as 606 perguntas afetadas pelas falhas de API do gpt-oss e
  mudaria silenciosamente o conjunto avaliado dos outros cinco modelos

Scripts: `scripts/statistical_tests.py`, `scripts/analyze_task_difficulty.py`.

---

## 4. Experimentos ainda necessários

### E1 — Varredura de quantização (responde G2, testa H3) — **prioridade máxima**

Mesma família, mesmos pesos, capacidade constante; só a precisão varia.

| Família | Níveis | Cabe na RTX 3060 (12 GB)? |
|---|---|---|
| llama3.2:3b | Q3_K_M, Q4_K_M*, Q5_K_M, Q8_0, **FP16** | todos cabem |
| qwen2.5-coder:7b | Q3_K_M, Q4_K_M*, Q5_K_M, Q8_0 | sim; **FP16 (15 GB) não cabe** |

\* já instalado.

Medidas por configuração: acurácia oficial, **VRAM de pico**, latência
mediana, tokens/s, e a **composição de modos de falha** (que é o que testa H3).

O fato de FP16 7B não caber em GPU de consumo **é um resultado**, não um
obstáculo: delimita o espaço de implantação local e dá ao artigo o eixo
custo-benefício que o revisor diz faltar.

Custo: ~28 GB de disco (pull sequencial com remoção), ~4–6 h de GPU rodando
2 métodos (zero-shot + melhor) × 1.000 perguntas × 9 configurações.

### E2 — Pipeline end-to-end no mesmo dataset (responde G4)

Hoje: retrieval no OTT-QA, geração no WTQ, separados. Proposta: **retrieval de
tabela sobre as 2.108 tabelas do WTQ**, seguido de geração de SQL sobre a
tabela recuperada. A infraestrutura já existe (`EmbeddingRetriever` +
`SchemaExtractor`), e o resultado decompõe o erro em:

```
erro_total = falha_de_retrieval + falha_de_geração_dado_retrieval_correto
```

Isso dá o número end-to-end que falta e um teto superior (acurácia com tabela
ouro, que já temos). Custo: índice é barato; ~1 h de geração com 2–3 modelos.

### E3 — Split oficial de teste (responde G6)

O benchmark usa `random-split-1-dev`, que é subconjunto do *treino*. O split
comparável à literatura é `pristine-unseen-tables` (4.344 perguntas). Rodar ao
menos os dois melhores modelos ali torna os números citáveis contra trabalhos
anteriores. Custo: ~2 h.

### E4 — Reexecução do gpt-oss e dos prompts uniformes (pendências da auditoria)

- 1.774 chamadas vazias por `max_tokens=256` (já corrigido no código)
- prompts agora uniformizados entre métodos; os números atuais vieram dos antigos

Custo: créditos da Together AI.

---

## 5. Mapa da reestruturação do artigo

| Seção | Antes | Depois |
|---|---|---|
| Introdução | "avaliamos SLMs locais num pipeline TableRAG" | pergunta sobre **qual gargalo domina** localmente |
| Hipóteses | ausente | H1 (rejeitada), H2, H3 explícitas |
| Método | grid de modelos × prompts | **variável controlada** (precisão) + covariáveis registradas |
| Resultados 1 | tabela de acurácia | acurácia com IC + testes pareados + tamanho de efeito |
| Resultados 2 | — | decomposição por operação e por modo de falha |
| Resultados 3 | — | varredura de quantização: acurácia × memória × latência |
| Resultados 4 | retrieval e geração separados | end-to-end com decomposição do erro |
| Discussão | "modelos maiores são melhores" | **seleção de contexto repara informação, não execução simbólica** |
| Limitações | — | n=6 modelos; classificador léxico a 69,8%; uma única GPU |

---

## 6. O que já está no repositório

| Arquivo | Conteúdo |
|---|---|
| `src/evaluation/model_registry.py` | Capacidade, quantização e serving como variáveis medidas |
| `src/evaluation/task_taxonomy.py` | Taxonomia de operação e de modo de falha |
| `scripts/statistical_tests.py` | IC, McNemar, Holm, DiD |
| `scripts/analyze_task_difficulty.py` | Decomposição por operação, tabela e falha |
| `results/stats_*.csv` | Saídas estatísticas |
| `results/difficulty_by_*.csv`, `results/failure_modes.csv` | Decomposições |
| `results/taxonomy_validation.csv` | Validação do classificador contra o gold |
