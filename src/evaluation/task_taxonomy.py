"""
Turns "TableQA" from one number into a decomposed task.

The reviewer's point: recognising that WTQ has schema noise is not the same as
showing WHICH aspects of table reasoning break down for small local models.
This module provides the two decompositions needed for that.

1. OPERATION required by the question (what symbolic reasoning it demands).
   WTQ ships gold lambda-DCS formulas for only 255 examples, so a lexical
   classifier is used for the rest and VALIDATED against those gold formulas
   (see scripts/analyze_task_difficulty.py, which reports the agreement).

2. FAILURE MODE of a generated query (where the model actually broke).
"""

import re


# =====================================
# 1. REQUIRED OPERATION
# =====================================

# Order matters: the first matching rule wins, and rules are ordered from the
# most specific symbolic demand to the least.
# Ordering encodes operator precedence, not frequency: a question that asks
# for a difference between two superlatives is an arithmetic question, and a
# question that asks what comes after a named row is an ordinal question even
# though it contains the word "after".
OPERATION_RULES = [
    ("arithmetic", r"\b(how many more|how many fewer|how many less|"
                   r"difference (in [a-z\- ]+ )?(between|from|of)|"
                   r"how much (more|less|higher|lower|bigger|smaller)|"
                   r"combined total)\b"),
    ("ordinal",    r"\b(next|previous|preceding|consecutive|in a row|"
                   r"right (after|before|above|below)|"
                   r"just (after|before|above|below)|"
                   r"(came|come|comes|listed|ranked|placed|finished) "
                   r"(after|before|above|below)|"
                   r"(name|one|team|player|country|nation) (directly )?"
                   r"(above|below) (it|them|him|her|that))\b"),
    ("superlative", r"\b(most|least|highest|lowest|largest|smallest|best|"
                    r"worst|longest|shortest|top|bottom|maximum|minimum|"
                    r"greatest|fewest|first|last|earliest|latest|"
                    r"better|worse)\b"),
    ("count",      r"\b(how many|how long|count of|number of)\b"),
    ("aggregation", r"\b(total of|sum of|average|mean|altogether|in all|"
                    r"combined)\b"),
    ("comparison", r"\b(more than|less than|greater than|fewer than|"
                   r"at least|at most|above|below|over|under|"
                   r"before|after|same as|than)\b"),
]

OPERATION_DEFAULT = "lookup"


def classify_operation(question):
    """Return the dominant symbolic operation a question demands."""
    text = str(question).lower()

    for label, pattern in OPERATION_RULES:
        if re.search(pattern, text):
            return label

    return OPERATION_DEFAULT


# Map gold lambda-DCS operators onto the same label space, so the lexical
# classifier can be scored against the annotated subset.
# Same precedence order as OPERATION_RULES, applied to the OUTERMOST operator
# of the gold formula. Two bugs lived here: `@next` (no bang) was not matched,
# and `count` was tested before `argmax`, so a superlative over a count —
# "which year had the most titles released" — was labelled a count.
FORMULA_RULES = [
    ("ordinal",    r"@!?(next|previous)"),
    ("arithmetic", r"\((\-|\+)\s"),
    ("superlative", r"\b(argmax|argmin|max|min)\b"),
    ("count",      r"\bcount\b"),
    ("aggregation", r"\b(sum|avg)\b"),
    ("comparison", r"(@!?[<>]=?|\bor\b|\band\b|!=)"),
]


def classify_formula(formula):
    """Label a gold lambda-DCS formula with the same operation taxonomy."""
    text = str(formula)

    for label, pattern in FORMULA_RULES:
        if re.search(pattern, text):
            return label

    return OPERATION_DEFAULT


# =====================================
# 2. FAILURE MODE OF A GENERATED QUERY
# =====================================

SQL_AGGREGATES = ("count(", "sum(", "avg(", "max(", "min(")


def classify_failure(
    generated_sql,
    execution_error,
    has_result,
    correct,
    schema_columns,
    api_failure=False,
):
    """
    Classify why one generated query failed.

    The categories are deliberately mechanism-level, not symptom-level: a
    query that names a column the table does not have is a SCHEMA_HALLUCINATION
    whether it raises or silently returns nothing.
    """
    if api_failure:
        return "API_FAILURE"

    if correct:
        return "CORRECT"

    if generated_sql is None or not str(generated_sql).strip():
        return "NO_SQL"

    sql = str(generated_sql)
    sql_lower = sql.lower()

    error = "" if execution_error is None else str(execution_error).lower()

    if "no such column" in error:
        return "SCHEMA_HALLUCINATION"

    if "no such table" in error:
        return "TABLE_HALLUCINATION"

    if error and (
        "syntax error" in error
        or "incomplete input" in error
        or "unrecognized token" in error
    ):
        return "SYNTAX_ERROR"

    if error:
        return "OTHER_EXECUTION_ERROR"

    # Executed cleanly but is still wrong.
    referenced = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sql_lower))

    known = {str(c).lower() for c in (schema_columns or [])}

    # Identifiers that are neither SQL keywords nor real columns.
    unknown = referenced - known - SQL_KEYWORDS

    unknown = {
        token for token in unknown
        if not token.startswith("table_") and not token.isdigit()
    }

    if unknown and not has_result:
        return "SCHEMA_HALLUCINATION"

    if not has_result:
        return "EMPTY_RESULT"

    uses_aggregate = any(agg in sql_lower for agg in SQL_AGGREGATES)

    if uses_aggregate:
        return "WRONG_AGGREGATION"

    return "WRONG_VALUE"


SQL_KEYWORDS = {
    "select", "from", "where", "group", "by", "order", "having", "limit",
    "offset", "as", "and", "or", "not", "in", "is", "null", "like", "between",
    "distinct", "count", "sum", "avg", "max", "min", "cast", "integer", "real",
    "text", "asc", "desc", "join", "on", "inner", "left", "outer", "union",
    "all", "case", "when", "then", "else", "end", "substr", "replace", "trim",
    "length", "abs", "round", "coalesce", "nullif", "strftime", "date", "with",
    "exists", "any", "some", "collate", "nocase", "glob", "instr", "total",
}
