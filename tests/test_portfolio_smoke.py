from __future__ import annotations

import sys
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rag_pdf_hybrid as rag  # noqa: E402
from rag_pdf_hybrid import (  # noqa: E402
    Chunk,
    QueryExpansion,
    SearchResult,
    build_answer_messages,
    expand_query,
    load_synonym_groups,
    make_title_aliases,
    normalize_for_search,
    synonym_is_in_question,
    to_hiragana,
)


assert normalize_for_search("ＧＰＴ-５") == "gpt5"
assert to_hiragana("自己回帰言語モデル") == "じこかいきげんごもでる"
assert "じこかいきげんごもでる" in make_title_aliases(
    "自己回帰言語モデル (Autoregressive Language Models)"
)

synonym_groups = load_synonym_groups(ROOT / "synonyms.json")
expanded = expand_query("年休の申請方法を教えて", synonym_groups)
assert "有給休暇" in expanded.added_terms
assert "年次有給休暇" in expanded.added_terms
assert not synonym_is_in_question("trainingについて", "AI")

ar_expanded = expand_query("ARモデルについて教えて", synonym_groups)
assert "自己回帰言語モデル" in ar_expanded.added_terms

chunk = Chunk(
    chunk_id="d1-p3-c1",
    document_id="d1",
    document_name="portfolio_demo.pdf",
    page=3,
    title="自己回帰言語モデル (Autoregressive Language Models)",
    text="自己回帰言語モデルは前のトークンを条件に次のトークンを予測します。",
    embedding_text="",
)
result = SearchResult(
    chunk=chunk,
    dense_score=0.1,
    lexical_score=0.9,
    lexical_ratio=0.9,
    dense_rank=100,
    lexical_rank=1,
    exact_title=False,
    title_contains=True,
    phrase_in_text=False,
    combined_score=0.02,
)

messages = build_answer_messages(
    "じこかいきげんごもでるについて教えて",
    [result],
    ar_expanded,
)
assert "「じこかいきげんごもでる」は「自己回帰言語モデル」の読み" in messages[1]["content"]
assert "読みの対応だけを回答して終わらず" in messages[0]["content"]
assert "portfolio_demo.pdf" in messages[1]["content"]
assert "ARモデル = 自己回帰言語モデル" in messages[1]["content"] or (
    "自己回帰言語モデル = 自己回帰モデル = ARモデル" in messages[1]["content"]
)


class FakeConnectionError(Exception):
    pass


class FakeModels:
    def list(self):
        raise FakeConnectionError("LM Studio is offline")


class FakeClient:
    models = FakeModels()


class FakeIndex:
    def expand_question(self, question):
        return QueryExpansion(question)

    def search(self, _question, **_kwargs):
        return [result]


original_openai = rag.OpenAI
original_connection_error = rag.APIConnectionError
rag.OpenAI = lambda **_kwargs: FakeClient()
rag.APIConnectionError = FakeConnectionError
stdout = io.StringIO()
stderr = io.StringIO()
try:
    with redirect_stdout(stdout), redirect_stderr(stderr):
        rag.ask(FakeIndex(), "Nova-3の公開日はいつ？", retrieve_only=False)
finally:
    rag.OpenAI = original_openai
    rag.APIConnectionError = original_connection_error

assert "LM Studioに接続できません" in stderr.getvalue()
assert "--retrieve-only" in stderr.getvalue()

print("portfolio-smoke-tests: PASS")

