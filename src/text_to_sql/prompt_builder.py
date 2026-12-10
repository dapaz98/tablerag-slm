from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class PromptBuilder:
    """
    Builds the Text-to-SQL prompts compared in the benchmark.

    IMPORTANT — experimental control: every prompt method shares the exact
    same instruction block (`_base_instructions`) and the same skeleton
    (`_assemble`). The ONLY thing that varies between methods is the
    evidence given about the table. Otherwise the comparison would be
    confounded: the original zero-shot prompt carried a shorter, different
    rule list than the others, so part of the measured gain of
    content-aware / retrieval prompts came from the extra instructions
    rather than from the table content.
    """

    def __init__(self, embedding_model=None):

        # modelo leve para schema linking
        # carrega só quando necessário
        self._schema_model = embedding_model

    # ==========================================
    # SCHEMA LINKING
    # ==========================================

    def _get_schema_model(self):

        if self._schema_model is None:

            self._schema_model = SentenceTransformer(
                "BAAI/bge-small-en-v1.5"
            )

        return self._schema_model

    def _select_relevant_columns(
        self,
        question,
        columns,
        top_k=5
    ):
        """
        Selects the most relevant columns
        for the question using BGE Small.

        Always keeps at least top_k columns
        or all columns if fewer exist.
        """

        if len(columns) <= top_k:
            return columns

        model = self._get_schema_model()

        question_emb = model.encode(
            [question]
        )

        column_embs = model.encode(columns)

        scores = cosine_similarity(
            question_emb,
            column_embs
        )[0]

        top_indices = np.argsort(scores)[::-1][:top_k]

        # preserva a ordem original das colunas
        top_indices_sorted = sorted(top_indices)

        return [
            columns[i]
            for i in top_indices_sorted
        ]

    # ==========================================
    # BASE INSTRUCTIONS (identical for every method)
    # ==========================================

    def _base_instructions(self):

        return (
            "You are an expert Text-to-SQL assistant.\n"
            "\n"
            "Your task is to generate a syntactically correct SQLite query "
            "based ONLY on the provided schema and question.\n"
            "\n"
            "Rules:\n"
            "- Return ONLY the SQL query.\n"
            "- Do NOT include explanations, markdown, comments, "
            "or extra text.\n"
            "- Use ONLY tables and columns present in the schema.\n"
            "- Do NOT invent table names or column names.\n"
            "- All table and column names are normalized and must be used "
            "exactly as provided.\n"
            "- Preserve underscores (_) in table and column names.\n"
            "- If filtering text values, use the values exactly as they "
            "appear in the table content."
        )

    # ==========================================
    # COMMON SKELETON
    # ==========================================

    def _assemble(
        self,
        question,
        table_name,
        columns,
        columns_label="Columns",
        evidence_label=None,
        evidence=None,
    ):
        """
        Assembles a prompt from the shared instruction block plus an
        optional evidence section. `evidence` is the only thing that
        distinguishes one prompt method from another.
        """

        schema = ", ".join(columns)

        sections = [
            self._base_instructions(),
            "",
            "Database schema:",
            "",
            f"Table: {table_name}",
            "",
            f"{columns_label}:",
            schema,
        ]

        if evidence:

            sections += [
                "",
                f"{evidence_label}:",
                "",
                evidence,
            ]

        sections += [
            "",
            "User question:",
            question,
            "",
            "SQL:",
        ]

        return "\n".join(sections).strip()

    # ==========================================
    # ZERO-SHOT
    # ==========================================

    def build_zero_shot_prompt(
        self,
        question,
        table_name,
        columns
    ):
        """Schema only — no table content."""

        return self._assemble(
            question,
            table_name,
            columns,
        )

    # ==========================================
    # CONTENT-AWARE
    # ==========================================

    def build_content_aware_prompt(
        self,
        question,
        table_name,
        columns,
        sample_rows
    ):
        """Schema plus the first N rows of the table (no retrieval)."""

        rows_text = sample_rows.to_string(
            index=False
        )

        return self._assemble(
            question,
            table_name,
            columns,
            evidence_label="Sample rows",
            evidence=rows_text,
        )

    # ==========================================
    # EMBEDDING-RETRIEVAL
    # ==========================================

    def build_embedding_prompt(
        self,
        question,
        table_name,
        columns,
        top_rows
    ):
        """Schema plus the top-k rows retrieved for the question."""

        return self._assemble(
            question,
            table_name,
            columns,
            evidence_label="Relevant rows retrieved from the table",
            evidence="\n".join(top_rows),
        )

    # ==========================================
    # EMBEDDING-CONTENT-AWARE
    # ==========================================

    def build_embedding_content_aware_prompt(
        self,
        question,
        table_name,
        columns,
        retrieved_rows
    ):
        """
        Same evidence as embedding-retrieval, but the retrieved rows are
        presented as table content to be read for literal values.
        """

        return self._assemble(
            question,
            table_name,
            columns,
            evidence_label=(
                "Relevant rows retrieved from the table "
                "(use these literal values when filtering)"
            ),
            evidence="\n".join(retrieved_rows),
        )

    # ==========================================
    # EMBEDDING-RETRIEVAL + SCHEMA LINKING
    # ==========================================

    def build_schema_linking_prompt(
        self,
        question,
        table_name,
        columns,
        top_rows,
        top_k_columns=5
    ):
        """
        Combines embedding retrieval with
        schema linking — selects only the
        most relevant columns for the question
        before building the prompt.

        This reduces hallucinated column names
        by narrowing the schema context.
        """

        # schema linking — filtra colunas relevantes
        relevant_columns = (
            self._select_relevant_columns(
                question,
                columns,
                top_k=top_k_columns
            )
        )

        return self._assemble(
            question,
            table_name,
            relevant_columns,
            columns_label="Most relevant columns for this question",
            evidence_label="Relevant rows retrieved from the table",
            evidence="\n".join(top_rows),
        )
