# Auditoria do projeto TableRAG

Mapa completo do repositório, dos problemas encontrados e do que foi corrigido.
Data da auditoria: 2026-09-13.

---

## 1. Mapa do repositório

| Caminho | O que é | Situação |
|---|---|---|
| `src/config/settings.py` | Caminhos do dataset e do banco | ok |
| `src/preprocessing/build_wtq_database.py` | Constrói o SQLite a partir dos CSVs do WTQ; normaliza nomes de coluna | ok |
| `src/preprocessing/database.py` | Wrapper fino de SQLite | ok |
| `src/retrieval/embedding_retriever.py` | Bi-encoder BGE-small: índice de tabelas (OTT-QA) e top-k linhas (WTQ) | ok |
| `src/retrieval/reranker.py` | Cross-encoder MiniLM para re-ranking | ok |
| `src/retrieval/table_content_loader.py` | **Canônico** para ler linhas de uma tabela | ok |
| `src/retrieval/load_ottqa_*.py` | Loaders do OTT-QA | ok |
| `src/text_to_sql/prompt_builder.py` | Os 5 métodos de prompt comparados | **reescrito** (§3.4) |
| `src/text_to_sql/schema_extractor.py` | Colunas e linhas de exemplo | **corrigido** (§4) |
| `src/text_to_sql/sql_generator.py` | Geração via Ollama (SLMs locais) | ok |
| `src/text_to_sql/together_sql_generator.py` | Geração via Together AI | **corrigido** (§3.2) |
| `src/text_to_sql/sql_cleaner.py` | Extrai o SELECT da resposta do modelo | ok |
| `src/text_to_sql/execute_sql.py` | Executa SQL contra o banco | ok |
| `src/text_to_sql/WTQTableLoader.py` | Era duplicata exata do `table_content_loader` | **vira shim** (§4) |
| `src/evaluation/ottqa_metrics.py` | hits@k e MRR | ok |
| `src/evaluation/wtq_evaluator.py` | **Novo.** Avaliador oficial do WTQ em Python 3 | **novo** (§3.3) |
| `src/pipeline/run_wtq_pipeline.py` | Benchmark Text-to-SQL | **reescrito** (§3.5) |
| `src/pipeline/run_ottqa_pipeline.py` | Benchmark de retrieval | **corrigido** (§3.6) |
| `scripts/reevaluate_wtq.py` | **Novo.** Reavalia CSVs com a métrica oficial | **novo** (§3.3) |
| `scripts/fix_ottqa_labels.py` | **Novo.** Corrige rótulos de erro em CSVs já gerados | **novo** (§3.6) |
| `notebooks/0*.ipynb` | Análises e figuras | precisa re-executar (§5) |

### Arquivos de resultado

| Arquivo | Conteúdo |
|---|---|
| `results/final_benchmark.csv` | 30.000 execuções brutas (6 modelos × 5 prompts × 1.000 perguntas) |
| `results/final_benchmark_official.csv` | **Novo.** O mesmo, com `correct_official`, `api_failure`, `execution_ok`, `predicted_items` |
| `results/summary_wtq_official.csv` | **Novo.** Acurácia oficial por modelo × método — **é esta que deve ir para o texto** |
| `results/ottqa_results.csv` | Retrieval baseline (sem reranker) — rótulos corrigidos |
| `results/ottqa_results_reranked.csv` | Retrieval com cross-encoder — rótulos corrigidos |

---

## 2. Resultados corrigidos

### 2.1 WTQ — acurácia pela métrica oficial

| Modelo | zero-shot | content-aware | emb-retrieval | emb-content-aware | schema-linking | **melhor** |
|---|---|---|---|---|---|---|
| gpt-oss-120b | 0.335 | 0.584 | 0.612 | **0.624** | 0.575 | **0.624** |
| gemma4:e4b | 0.199 | 0.383 | 0.477 | **0.496** | 0.437 | **0.496** |
| llama-3.3-70b | 0.221 | 0.326 | 0.445 | **0.472** | 0.418 | **0.472** |
| qwen2.5-coder:7b | 0.258 | 0.375 | 0.393 | **0.417** | 0.363 | **0.417** |
| llama3.2:3b | 0.143 | 0.243 | **0.318** | 0.293 | 0.247 | **0.318** |
| deepseek-coder:6.7b | 0.218 | 0.273 | 0.281 | **0.305** | 0.287 | **0.305** |

Média por modelo, métrica antiga vs oficial:

| Modelo | antiga | **oficial** | falhas de API excluídas |
|---|---|---|---|
| gpt-oss-120b | 0.337 | **0.546** | 1.774 / 5.000 |
| gemma4:e4b | 0.389 | **0.398** | 0 |
| llama-3.3-70b | 0.374 | **0.376** | 0 |
| qwen2.5-coder:7b | 0.367 | **0.361** | 0 |
| deepseek-coder:6.7b | 0.286 | **0.273** | 0 |
| llama3.2:3b | 0.242 | **0.249** | 0 |

**A tese do trabalho se mantém e fica mais forte:** retrieval de linhas melhora
todo modelo, sem exceção, de +40% (deepseek) a +149% (gemma4) sobre zero-shot.
O que muda é o ranking — gpt-oss-120b sai do 4º lugar para o 1º, com folga.

Note que a métrica oficial **reduz** a acurácia de alguns modelos
(deepseek −1,3 pp, qwen −0,6 pp). Isso é esperado e correto: ela exige que o
conjunto de valores retornado tenha o mesmo tamanho do gold, então uma consulta
que devolve linhas a mais deixa de ser aceita só porque a primeira célula batia.

### 2.2 OTT-QA — retrieval

| Configuração | hit@1 | hit@5 | hit@10 | MRR | latência |
|---|---|---|---|---|---|
| Bi-encoder (BGE-small) | 0.642 | 0.837 | 0.892 | 0.725 | 10,4 ms |
| + cross-encoder MiniLM | **0.707** | **0.871** | **0.912** | **0.778** | 94,9 ms |

Taxonomia de erro corrigida:

| Categoria | baseline | com reranker |
|---|---|---|
| SUCCESS | 1.974 | 2.020 |
| BI_ENCODER_FAILURE | 164 | 164 |
| TOP_K_CUTOFF *(antes rotulado RERANKER_DROP)* | 76 | — |
| RERANKER_DROP | — | 30 |

O teto do sistema é 164 perguntas (7,4%) em que o bi-encoder não traz a tabela
no top-20 — nenhum reranker recupera isso.

---

## 3. Os cinco itens

### 3.1 Chave de API exposta — **parcialmente resolvido, exige ação sua**

**Onde estava:** `src/.env`, rastreado pelo Git desde o commit `b6204af`,
com `TOGETHER_API_KEY` e uma `GROQ_API_KEY` comentada. O `.gitignore` só
cobria `.vscode/.env`, que nem existe no projeto.

**Feito:**
- `git rm --cached src/.env` (a remoção está *staged*, não commitada)
- arquivo movido para `.env` na raiz, como o README sempre documentou
- `.gitignore` reescrito, cobrindo `.env`, `*.env`, `__pycache__/` e os CSVs grandes
- `__pycache__` destrastreado
- `.env.example` criado

**Pendente — só você pode fazer:**
1. **Revogue as duas chaves** no painel da Together AI e da Groq. Elas estão no
   histórico do Git; remover o arquivo agora não as apaga do passado.
2. Gere chaves novas e coloque em `.env`.
3. Se o repositório for ficar público, reescreva o histórico
   (`git filter-repo --path src/.env --invert-paths`) — mas isso é secundário:
   o que resolve de fato é a revogação.

### 3.2 Geração vazia do gpt-oss-120b — **causa corrigida, re-run pendente**

**Onde estava:** `src/text_to_sql/together_sql_generator.py`, `max_tokens=256`.
O gpt-oss-120b é um modelo de raciocínio: o orçamento de tokens era consumido
pelo raciocínio e `content` voltava vazio. `clean_sql("")` devolvia `""`, e
`pd.read_sql_query("")` levanta exatamente `'NoneType' object is not iterable`
— o erro que aparece 1.774 vezes no CSV, só para esse modelo.

Essas linhas eram gravadas com `correct=False`, ou seja, uma falha de harness
entrava na conta como resposta errada.

**Feito:**
- `max_tokens` agora é parâmetro, com default **2048**
- `_extract_text()` procura o texto em `content`, `reasoning_content` e `reasoning`
- geração vazia levanta `EmptyGenerationError`, uma exceção distinta
- o pipeline marca essas linhas com `api_failure=True` e as **exclui do denominador**
- **bug extra encontrado:** o backoff de retry calculava `wait` e nunca chamava
  `time.sleep()` — as 5 tentativas disparavam em sequência imediata. Corrigido.

**Pendente — decisão sua:** reexecutar o gpt-oss custa créditos da Together AI
e exige a chave nova. Eu não disparei. Quando quiser:

```bash
python -m src.pipeline.run_wtq_pipeline \
    --models openai/gpt-oss-120b \
    --results-path results/final_benchmark_gptoss_v2.csv
python -m scripts.reevaluate_wtq --input results/final_benchmark_gptoss_v2.csv
```

Vale dizer: a reavaliação de §3.3 já dá um número honesto (0.546 sobre as 3.226
chamadas válidas). O re-run serve para ter as 5.000 e fechar o grid.

### 3.3 Métrica de correção — **resolvido**

**Onde estava:** `run_wtq_pipeline.py`, comparação
`str(result.iloc[0,0]).lower() == str(gold).lower()`. Só a primeira célula,
string exata. Perdia `3` vs `3.0` (471 linhas), separador de milhar, e as 30
perguntas com gold multi-valor eram inatingíveis.

**Feito:**
- `src/evaluation/wtq_evaluator.py` — porta do avaliador oficial v1.0.2 para
  Python 3 (o original só roda em Python 2 e por isso nunca foi usado).
  Trata números, datas, diacríticos, citações, aspas e comparação de conjuntos.
- `load_target_values()` lê o `targetCanon` dos arquivos
  `data/raw/WikiTableQuestions/tagged/data/*.tagged` — é isso que faz
  `"8,754"` casar com `8754`. 22.033 exemplos carregados.
- `scripts/reevaluate_wtq.py` reexecuta o SQL armazenado **em modo read-only**,
  coleta o conjunto de resultados inteiro e aplica `check_denotation`.
  Não chama nenhum modelo — roda em minutos, de graça.
- A coluna `correct` original foi preservada no CSV para comparação.

### 3.4 Instruções de prompt não controladas — **resolvido**

**Onde estava:** `prompt_builder.py`. O `build_zero_shot_prompt` trazia 4 regras
escritas inline; os outros métodos usavam `_base_instructions()` com 7 regras,
incluindo "preserve underscores" e "use os valores exatos". Parte do salto
zero-shot → content-aware vinha das instruções extras, não do conteúdo da tabela.

**Feito:** todos os cinco métodos agora passam por `_assemble()` e compartilham
o **mesmo** bloco `_base_instructions()`. A única coisa que varia entre métodos é
o bloco de evidência sobre a tabela. Bônus: os prompts antigos eram f-strings
indentadas dentro da classe, então cada linha ia com 8 espaços à esquerda para
o modelo — isso também sumiu.

**Consequência:** os números de §2.1 foram produzidos com os prompts **antigos**.
Para o texto final, ou você reexecuta com os prompts uniformes, ou declara a
limitação explicitamente. É a única correção desta lista que exige re-execução
para ter efeito nos resultados.

### 3.5 Pipeline não reproduzia os resultados — **resolvido**

**Onde estava:** `MAX_SAMPLES = 1` no arquivo commitado (os resultados são de
1.000), configuração global no topo do módulo executando no import, e a
constante de retomada `GROQ_ERROR = "Groq esgotou 5 tentativas..."` que nunca
mais casava, porque o gerador passou a lançar `"Together exhausted 5 retries."`
— o mecanismo de reprocessamento estava morto.

**Feito:**
- default volta a **1.000**
- tudo dentro de `main()`, com `argparse`: `--max-samples`, `--models`,
  `--prompt-methods`, `--dataset-path`, `--database-path`, `--results-path`,
  `--max-tokens`. Importar o módulo não dispara mais nada.
- retomada agora usa a coluna `api_failure` (com fallback para CSVs antigos,
  que detectam `generated_sql` nulo), em vez de comparar string de erro
- montagem de prompt extraída para `build_prompt()`, testável isoladamente
- branches mortos `"few-shot"` e `"cot"` removidos: chamavam
  `build_few_shot_prompt` / `build_cot_prompt`, que **não existem** no
  `PromptBuilder` e quebrariam com `AttributeError`
- o `PromptBuilder` reutiliza o encoder do `EmbeddingRetriever` em vez de
  carregar uma segunda cópia do mesmo BGE-small na memória

### 3.6 Rótulo de erro e latência no OTT-QA — **resolvido**

**Onde estava:** `run_ottqa_pipeline.py`. Com `USE_RERANKER=False`, o `else`
marcava 76 casos como `RERANKER_DROP` — sem reranker nenhum. Ali é só o corte
de top-20 para top-10.

**Feito:**
- nova categoria `TOP_K_CUTOFF`; `RERANKER_DROP` só é atribuído quando
  `USE_RERANKER` é verdadeiro
- `scripts/fix_ottqa_labels.py` aplicou a correção aos CSVs já gerados —
  76 linhas rerrotuladas, sem reexecutar retrieval
- coluna `execution_environment="local"` gravada, e aviso impresso ao fim da
  execução
- ressalva de latência adicionada ao README: as latências locais (Ollama) e as
  da API (Together) não são comparáveis. `llama-3.3-70b` a 0,9 s contra
  `gemma4:e4b` a 8,4 s é hardware de datacenter contra a sua GPU, não
  eficiência de modelo.

---

## 4. Higiene aplicada

| Item | Onde | O que foi feito |
|---|---|---|
| Arquivo duplicado | `src/text_to_sql/WTQTableLoader.py` | Virou shim que reexporta de `src/retrieval/table_content_loader.py`; notebooks antigos continuam importando |
| Identificador sem aspas | `schema_extractor.py:get_table_schema` | `PRAGMA table_info("...")` com aspas; `LIMIT {int(limit)}` em `get_sample_rows` |
| Dois BGE na memória | `run_wtq_pipeline.py` | `PromptBuilder(embedding_model=retriever.model)` |
| Sem `requirements.txt` | raiz | Criado, só dependências diretas (o `environment.yml` tem 300 linhas e `prefix:` apontando para o seu home) |
| `__pycache__` versionado | repo | Destrastreado e ignorado |

---

## 5. O que continua pendente

1. **Revogar as chaves de API.** Nada mais importa até isso.
2. **Re-executar os notebooks** `02_results_wtq.ipynb` e `03_results_ottqa.ipynb`
   apontando para `results/summary_wtq_official.csv` e `final_benchmark_official.csv`.
   Todas as figuras (`accuracy_by_model_method.pdf`, `error_heatmap.pdf`,
   `latency_vs_accuracy*.pdf`, `efficiency_tradeoff.pdf`) ainda refletem a
   métrica antiga e o gpt-oss penalizado.
3. **Decidir sobre o re-run** do gpt-oss (§3.2) e sobre a re-execução com os
   prompts uniformes (§3.4).
4. **Limpeza manual** que não fiz por serem seus arquivos:
   `notebooks/02_results_wtq copy.ipynb`, e
   `results/semantic_error_cases.csv` idêntico a
   `notebooks/semantic_error_cases.csv`.
5. **Sem testes.** `wtq_evaluator.py` e `sql_cleaner.py` são as duas peças que
   mais se beneficiariam — lógica pura, fácil de testar, e um erro nelas
   contamina todos os números.
6. **Peso do repositório:** 203 MB em `data/` + 55 MB em `results/` + 76 MB de
   `.git`. O `final_benchmark.csv` tem 47 MB porque replica a coluna `prompt`
   inteira em 30 mil linhas — ela é reconstruível a partir do
   `(prompt_method, table_name, question)`.

---

## 6. Comandos

```bash
# reavaliar CSVs existentes com a métrica oficial (grátis, minutos)
python -m scripts.reevaluate_wtq

# corrigir rótulos de erro em CSVs de retrieval já gerados
python -m scripts.fix_ottqa_labels

# rodada rápida de sanidade do pipeline Text-to-SQL
python -m src.pipeline.run_wtq_pipeline --max-samples 20

# benchmark completo
python -m src.pipeline.run_wtq_pipeline

# só um modelo
python -m src.pipeline.run_wtq_pipeline --models openai/gpt-oss-120b
```
