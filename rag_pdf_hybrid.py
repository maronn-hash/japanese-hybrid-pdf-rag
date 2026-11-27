"""日本語PDFに質問できるRAGシステム。

【全体の流れ】
    1つ以上のPDF
      ↓ pypdfで文字を抽出
    ページごとの文章 + pdfplumberで抽出した表
      ↓ 本文のノイズ除去、表の列名と行の対応保持
    本文Chunk + 表Chunk
      ↓ Embeddingを作成
    検索用インデックス
      ↓
    質問 → 漢字とカタカナの読みをひらがな化
         → 意味検索 + 文字一致検索 → 順位を統合
      ↓
    関連する上位5件だけをQwenへ渡す
      ↓
    回答 + 参照ページ

【このコードで使う用語】
    Chunk:
        PDFの文章を検索しやすい大きさに分けたもの。

    Embedding / Dense検索:
        文章の意味を数値に変換し、質問との意味の近さを調べる検索。

    文字一致 / Lexical検索:
        質問とPDFに同じ文字列や専門用語があるか調べる検索。

    RRF:
        意味検索と文字一致検索の順位を、一つの順位へまとめる方法。

必要なライブラリ:
    pip install pypdf pdfplumber pykakasi sentence-transformers openai

回答まで行う場合は、先にLM StudioでQwenなどの会話モデルをLoadし、
Local Serverを起動しておく。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from openai import APIConnectionError, OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util

try:
    import pdfplumber
except ImportError:  # --helpは表示できるよう、起動後に説明付きで停止する。
    pdfplumber = None

try:
    from pykakasi import kakasi
except ImportError:  # --helpは表示できるよう、起動後に説明付きで停止する。
    kakasi = None

_KAKASI_CONVERTER = None


# ============================================================
# 1. 基本設定
# ============================================================

APP_VERSION = "1.1.0"

# PDFと質問を検索用の数値へ変換するモデル。
# 日本語を含む複数言語に対応している。
EMBEDDING_MODEL = os.getenv(
    "RAG_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)

# LM StudioのLocal Serverへ接続するためのアドレス。
LM_STUDIO_URL = os.getenv("LM_STUDIO_URL", "http://localhost:1234/v1")

# 指定しない場合は、LM Studioにロードされた最初のモデルを使う。
LM_STUDIO_MODEL = os.getenv("LM_STUDIO_MODEL")

# 同義語辞書はコードから分離し、利用者がJSONだけを編集できるようにする。
# ファイルが存在しない場合は、読み・正規化・Embeddingだけで従来どおり動く。
SYNONYMS_ENV_PATH = os.getenv("RAG_SYNONYMS_PATH")
DEFAULT_SYNONYMS_PATH = Path(
    SYNONYMS_ENV_PATH or Path(__file__).with_name("synonyms.json")
)

# 最初からTop-3にすると必要なページを落とすことがあるため、
# 意味検索と文字一致検索から、それぞれ上位20件を候補として集める。
CANDIDATE_K = 20

# 候補を並べ直した後、Qwenへ渡す件数。
FINAL_TOP_K = 5

# 同じPDFの同じページのChunkだけで結果が埋まるのを防ぐ。
MAX_CHUNKS_PER_PAGE = 2

# 1つのChunkを約90トークンにする。
# 20トークン重ねることで、Chunkの境界で文章が切れても前後を残す。
CHUNK_TOKENS = 90
CHUNK_OVERLAP_TOKENS = 20

# 検索結果を採用する最低基準。
# 意味か文字のどちらにも十分な根拠がない場合はQwenへ渡さない。
MIN_DENSE_SCORE = 0.55
MIN_LEXICAL_RATIO = 0.12


def configure_console_output() -> None:
    """Windows端末で表示できないPDF文字があっても停止しないようにする。

    CP932にない数式記号などだけを「?」へ置き換える。
    現在の端末の文字コードは変えないため、日本語表示は維持される。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except (OSError, ValueError):
            # IDE等の独自ストリームで変更できない場合はそのまま使う。
            pass

@dataclass
class Chunk:
    """PDFから切り出した一つの文章と、その出典情報。"""

    chunk_id: str       # 例: d1-p11-c1（1番目のPDFの11ページ）
    document_id: str    # PDFを区別するID（例: d1）
    document_name: str  # 出典表示に使うPDFファイル名
    page: int           # PDFのページ番号
    title: str          # ページの見出し
    text: str           # Qwenへ渡す元の文章
    embedding_text: str # 検索モデルへ渡す「見出し + 文章」
    content_type: str = "text"  # text: 通常本文、table: 行列を保った表


@dataclass
class SearchResult:
    """検索されたChunkと、採用理由を確認するための点数。"""

    chunk: Chunk
    dense_score: float          # 意味の近さ
    lexical_score: float        # 文字一致の強さ
    lexical_ratio: float        # 0〜1へそろえた文字一致の強さ
    dense_rank: int             # 意味検索での順位
    lexical_rank: int | None    # 文字一致検索での順位
    exact_title: bool           # 質問の中心語句と見出しが完全一致したか
    title_contains: bool        # 見出しに中心語句が含まれるか
    phrase_in_text: bool        # 本文に中心語句が含まれるか
    combined_score: float       # 2種類の検索をまとめた最終点数


@dataclass(frozen=True)
class QueryExpansion:
    """元の質問と、辞書から追加した検索表現をまとめたもの。"""

    question: str
    matched_groups: tuple[tuple[str, ...], ...] = ()

    @property
    def added_terms(self) -> tuple[str, ...]:
        """質問に書かれていない同義語だけを重複なしで返す。"""
        question_normalized = normalize_for_search(self.question)
        terms: list[str] = []
        seen: set[str] = set()
        for group in self.matched_groups:
            for term in group:
                normalized = normalize_for_search(term)
                if not normalized or normalized in question_normalized or normalized in seen:
                    continue
                seen.add(normalized)
                terms.append(term)
        return tuple(terms)

    @property
    def search_texts(self) -> tuple[str, ...]:
        """文字検索と見出し照合に使う元質問・追加語の一覧。"""
        return (self.question, *self.added_terms)

    @property
    def dense_queries(self) -> tuple[str, ...]:
        """Dense検索用に、元質問と同義語を含む質問を作る。"""
        variants = [self.question]
        for group in self.matched_groups:
            variants.append(
                f"{self.question}\n検索上の同義語・関連表記: {' / '.join(group)}"
            )
        return tuple(dict.fromkeys(variants))


# ============================================================
# 2. 文字の正規化
# ============================================================


def normalize_line(text: str) -> str:
    """全角・半角や余分な空白の違いをそろえる。"""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_search(text: str) -> str:
    """検索で不要な空白・記号を除き、大文字と小文字もそろえる。

    日本語を単語へ分割せず、文字の並びとして比較しやすくするための処理。
    """
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[^0-9a-zぁ-んァ-ヶ一-龠々ー]+", "", text)


@lru_cache(maxsize=8192)
def to_hiragana(text: str) -> str:
    """漢字・カタカナをひらがなの読みへ変換する。

    個別の用語を辞書に列挙せず、PDFと質問の両方に同じ変換を
    適用する。そのため「自己回帰言語モデル」に限らず別の漢字語も
    ひらがなで検索できる。
    """
    global _KAKASI_CONVERTER
    if kakasi is None:
        raise RuntimeError(
            "読み変換に必要なpykakasiがありません。"
            "`python -m pip install -r requirements.txt` を実行してください。"
        )

    if _KAKASI_CONVERTER is None:
        _KAKASI_CONVERTER = kakasi()
    return "".join(item["hira"] for item in _KAKASI_CONVERTER.convert(text))


def text_with_reading(text: str) -> str:
    """文字一致検索用に、元の文章とひらがな読みをまとめる。"""
    reading = to_hiragana(text)
    if normalize_for_search(reading) == normalize_for_search(text):
        return text
    return f"{text}\n{reading}"


def make_title_aliases(title: str) -> tuple[str, ...]:
    """見出しから、質問文との照合に使う別名を作る。

    例:
        「自己回帰言語モデル (Autoregressive Language Models)」
        → 見出し全体と「自己回帰言語モデル」の両方を登録する。

    依頼表現を予想して削除する代わりに、PDF側の見出しが質問の中に
    含まれているかを調べる。そのため、未知の依頼表現にも対応できる。
    """
    candidates = [title]
    short_title = re.split(r"[（(【\[:：]", title, maxsplit=1)[0].strip()
    if short_title:
        candidates.append(short_title)

    # 元の表記に加え、「自己回帰言語モデル」→
    # 「じこかいきげんごもでる」のような読みの別名も登録する。
    candidates.extend(to_hiragana(candidate) for candidate in tuple(candidates))
    normalized = [normalize_for_search(candidate) for candidate in candidates]
    return tuple(dict.fromkeys(value for value in normalized if len(value) >= 2))


def load_synonym_groups(path: Path | None) -> tuple[tuple[str, ...], ...]:
    """JSONから双方向の同義語グループを読み込む。

    形式は ``{"groups": [["年休", "有給休暇"], ...]}``。
    一つのグループ内の語は、どの語が質問に来ても残りを検索語へ追加する。
    """
    if path is None:
        return ()
    if not path.exists():
        raise FileNotFoundError(f"同義語辞書が見つかりません: {path.resolve()}")

    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"同義語辞書のJSON形式が正しくありません: {path.resolve()} "
            f"({error.msg}, {error.lineno}行目)"
        ) from error

    raw_groups = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(raw_groups, list):
        raise ValueError("同義語辞書には配列の `groups` が必要です。")

    groups: list[tuple[str, ...]] = []
    for group_number, raw_group in enumerate(raw_groups, start=1):
        if not isinstance(raw_group, list):
            raise ValueError(f"同義語辞書のgroups[{group_number}]は配列にしてください。")

        terms: list[str] = []
        seen: set[str] = set()
        for raw_term in raw_group:
            if not isinstance(raw_term, str):
                raise ValueError(
                    f"同義語辞書のgroups[{group_number}]には文字列だけを書いてください。"
                )
            term = normalize_line(raw_term)
            normalized = normalize_for_search(term)
            if len(normalized) < 2 or normalized in seen:
                continue
            seen.add(normalized)
            terms.append(term)
        if len(terms) >= 2:
            groups.append(tuple(terms))

    return tuple(groups)


def synonym_is_in_question(question: str, term: str) -> bool:
    """同義語が質問に含まれるか、短い英字略語も安全に判定する。"""
    normalized_term = normalize_for_search(term)
    if not normalized_term:
        return False

    # AIやLLMのような短い英字略語は、train等の単語内部で誤一致させない。
    if re.fullmatch(r"[0-9a-z]{2,3}", normalized_term):
        readable_question = unicodedata.normalize("NFKC", question).lower()
        return bool(
            re.search(
                rf"(?<![0-9a-z]){re.escape(normalized_term)}(?![0-9a-z])",
                readable_question,
            )
        )
    return normalized_term in normalize_for_search(question)


def expand_query(
    question: str,
    synonym_groups: tuple[tuple[str, ...], ...] = (),
) -> QueryExpansion:
    """質問に含まれる語の同義語・略語を双方向に自動追加する。"""
    matched = tuple(
        group
        for group in synonym_groups
        if any(synonym_is_in_question(question, term) for term in group)
    )
    return QueryExpansion(question=question, matched_groups=matched)


def clean_table_cell(value: object) -> str:
    """pdfplumberが返すセル内の改行と余分な空白をそろえる。"""
    if value is None:
        return ""
    return normalize_line(str(value).replace("\n", " "))


def extract_tables_by_page(pdf_path: Path) -> list[list[dict]]:
    """PDF内の表をページごとに行列データとして抽出する。"""
    if pdfplumber is None:
        raise RuntimeError(
            "表抽出に必要なpdfplumberがありません。"
            "`python -m pip install -r requirements.txt` を実行してください。"
        )

    pages: list[list[dict]] = []
    with pdfplumber.open(str(pdf_path)) as document:
        for page_number, page in enumerate(document.pages, start=1):
            page_tables = []
            try:
                extracted_tables = page.extract_tables()
            except Exception as error:
                warnings.warn(
                    f"{pdf_path.name} {page_number}ページの表抽出に失敗しました: {error}",
                    RuntimeWarning,
                )
                extracted_tables = []

            for table_number, raw_table in enumerate(extracted_tables, start=1):
                rows = [
                    [clean_table_cell(cell) for cell in (row or [])]
                    for row in (raw_table or [])
                ]
                rows = [row for row in rows if any(row)]
                if not rows:
                    continue

                width = max(len(row) for row in rows)
                padded_rows = [row + [""] * (width - len(row)) for row in rows]
                headers = [
                    value or f"列{column_number}"
                    for column_number, value in enumerate(padded_rows[0], start=1)
                ]
                page_tables.append({
                    "table_number": table_number,
                    "headers": headers,
                    "rows": padded_rows[1:],
                })
            pages.append(page_tables)
    return pages


# ============================================================
# 3. PDFの文字抽出と不要部分の除去
# ============================================================


def extract_and_clean_pages(pdf_path: Path, document_id: str = "d1") -> list[dict]:
    """PDFを抽出し、全ページで繰り返すヘッダーとフッターを除去します。"""
    reader = PdfReader(str(pdf_path))
    tables_by_page = extract_tables_by_page(pdf_path)
    raw_pages: list[list[str]] = []

    # まず全ページの文字を、行ごとの形で保存する。
    for page in reader.pages:
        text = page.extract_text() or ""
        lines = [normalize_line(line) for line in text.splitlines()]
        raw_pages.append([line for line in lines if line])

    # ページの上端・下端だけを調べる。
    # 同じ位置に何度も出る著作権表示などをヘッダー／フッターと判断する。
    edge_counts: Counter[str] = Counter()
    for lines in raw_pages:
        # setを使い、同じページ内に同一行が2回あっても1ページ分として数える。
        edge_lines = set(lines[:3] + lines[-3:])
        edge_counts.update(edge_lines)

    # 「3ページ以上」かつ「全ページの30%以上」が同じ行なら除去対象にする。
    repeat_limit = max(3, math.ceil(len(raw_pages) * 0.30))
    repeated_edges = {
        line for line, count in edge_counts.items() if count >= repeat_limit
    }

    pages = []
    for page_number, lines in enumerate(raw_pages, start=1):
        cleaned_lines = []
        for line in lines:
            if line in repeated_edges:
                continue
            # ページ番号だけの行も検索には不要。
            if re.fullmatch(r"\d{1,4}", line):
                continue
            cleaned_lines.append(line)

        pages.append({
            "document_id": document_id,
            "document_name": pdf_path.name,
            "page": page_number,
            "lines": cleaned_lines,
            "text": "\n".join(cleaned_lines).strip(),
            "tables": tables_by_page[page_number - 1]
            if page_number <= len(tables_by_page) else [],
        })

    return pages


def choose_title(lines: list[str]) -> str:
    """ページ先頭5行の短い行を、簡易的に見出しとして扱う。

    PDFに保存された正式な見出し情報ではなく、文字配置を利用した簡易判定。
    """
    for line in lines[:5]:
        if 2 <= len(line) <= 80:
            return line
    return lines[0][:80] if lines else ""


# ============================================================
# 4. ページを検索可能なChunkへ分割
# ============================================================


def token_windows(tokenizer, text: str, window_size: int, overlap: int):
    """元の文字列を保ちながら、トークン数を基準に分割します。"""
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )
    offsets = encoded.get("offset_mapping", [])

    if not offsets:
        # 通常は使われませんが、offset非対応tokenizer用のフォールバックです。
        char_window = 220
        char_overlap = 50
        for start in range(0, len(text), char_window - char_overlap):
            chunk = text[start : start + char_window].strip()
            if chunk:
                yield chunk
        return

    # 例: 90トークン - 重なり20トークン = 70トークンずつ進む。
    step = max(1, window_size - overlap)
    for token_start in range(0, len(offsets), step):
        token_end = min(token_start + window_size, len(offsets))
        char_start = offsets[token_start][0]
        char_end = offsets[token_end - 1][1]
        chunk = text[char_start:char_end].strip()
        if chunk:
            yield chunk
        if token_end == len(offsets):
            break


def create_chunks(pages: list[dict], model: SentenceTransformer) -> list[Chunk]:
    chunks: list[Chunk] = []

    for page in pages:
        if not page["text"] and not page.get("tables"):
            continue

        title = choose_title(page["lines"])
        title_token_count = len(
            model.tokenizer(title, add_special_tokens=False, verbose=False)["input_ids"]
        )
        # 見出しを付けてもモデルの最大入力長を超えないように調整する。
        available = min(
            CHUNK_TOKENS,
            max(20, model.max_seq_length - title_token_count - 4),
        )
        overlap = min(CHUNK_OVERLAP_TOKENS, max(0, available // 4))

        if page["text"]:
            for number, text in enumerate(
                token_windows(model.tokenizer, page["text"], available, overlap),
                start=1,
            ):
                # ページ後半のChunkにも見出しを付ける。
                # 短い本文でも何の説明かを検索モデルが理解しやすくなる。
                embedding_text = text
                if title and normalize_line(title) not in normalize_line(text[: len(title) + 10]):
                    embedding_text = f"{title}\n{text}"

                chunks.append(Chunk(
                    chunk_id=f"{page['document_id']}-p{page['page']}-c{number}",
                    document_id=page["document_id"],
                    document_name=page["document_name"],
                    page=page["page"],
                    title=title,
                    text=text,
                    embedding_text=embedding_text,
                ))

        # pdfplumberで検出した表は、列名と各行の対応が残る形で別Chunk化する。
        # 例: 「モデル名: GPT-5 | 公開時期（2025）: 8月」
        for table in page.get("tables", []):
            headers = table["headers"]
            row_lines = []
            for row in table["rows"]:
                cells = [
                    f"{header}: {value or '（空欄）'}"
                    for header, value in zip(headers, row)
                ]
                row_lines.append(" | ".join(cells))

            if not row_lines:
                row_lines = ["列: " + " | ".join(headers)]

            table_label = f"表{table['table_number']}"
            current_rows: list[str] = []
            table_chunk_number = 1

            def append_table_chunk(rows: list[str], number: int) -> None:
                table_text = "\n".join([table_label, *rows])
                embedding_text = f"{title}\n{table_text}" if title else table_text
                chunks.append(Chunk(
                    chunk_id=(
                        f"{page['document_id']}-p{page['page']}-"
                        f"t{table['table_number']}-c{number}"
                    ),
                    document_id=page["document_id"],
                    document_name=page["document_name"],
                    page=page["page"],
                    title=title,
                    text=table_text,
                    embedding_text=embedding_text,
                    content_type="table",
                ))

            for row_line in row_lines:
                candidate_text = "\n".join([table_label, *current_rows, row_line])
                candidate_embedding = f"{title}\n{candidate_text}" if title else candidate_text
                token_count = len(model.tokenizer(
                    candidate_embedding,
                    add_special_tokens=False,
                    verbose=False,
                )["input_ids"])

                if current_rows and token_count > available:
                    append_table_chunk(current_rows, table_chunk_number)
                    table_chunk_number += 1
                    current_rows = [row_line]
                else:
                    current_rows.append(row_line)

            if current_rows:
                append_table_chunk(current_rows, table_chunk_number)

    return chunks


# ============================================================
# 5. 日本語の文字一致検索を作る
# ============================================================


def char_ngrams(text: str, sizes=(2, 3, 4)) -> list[str]:
    """文章を2〜4文字の組み合わせに分解する。

    例: 「言語モデル」→「言語」「語モ」「モデル」など。
    日本語の単語分割ライブラリがなくても専門用語の一致を調べられる。
    """
    text = normalize_for_search(text)
    grams = []
    for size in sizes:
        if len(text) < size:
            continue
        grams.extend(text[i : i + size] for i in range(len(text) - size + 1))
    return grams or ([text] if text else [])


def query_char_ngrams(question: str) -> list[str]:
    """質問から、検索内容を表しやすい文字n-gramを選ぶ。

    漢字・カタカナ・英数字が2文字以上続く部分を検索対象にする。
    「教えて」「話してもらえますか」のような、漢字1文字 + ひらがなで
    構成される依頼表現は検索語になりにくい。一方で「ニューラル言語モデル」
    「有給休暇」「申請方法」などの内容語は残る。

    固定の依頼表現リストを使わないため、未登録の言い回しにも対応できる。

    質問がひらがなだけの場合は検索語が空にならないよう全n-gramへ戻す。
    """
    normalized = normalize_for_search(question)
    content_spans = re.findall(r"[0-9a-zァ-ヶ一-龠々ー]{2,}", normalized)
    # 漢字・カタカナの内容語は、元の表記とひらがな読みの
    # 両方を検索語にする。ひらがなだけの質問は従来どおり
    # 質問全体のn-gramを使い、見出しの読みとも照合する。
    search_spans = []
    for span in content_spans:
        search_spans.append(span)
        reading = to_hiragana(span)
        if normalize_for_search(reading) != normalize_for_search(span):
            search_spans.append(reading)

    content_grams = [
        gram
        for span in search_spans
        for gram in char_ngrams(span)
    ]
    return content_grams or char_ngrams(question)


class HybridPdfIndex:
    """1つ以上のPDFの検索準備と、質問ごとの検索を担当する。"""

    def __init__(
        self,
        pdf_paths: Path | list[Path],
        model_name: str = EMBEDDING_MODEL,
        synonym_groups: tuple[tuple[str, ...], ...] = (),
    ):
        # この初期化処理は起動時に1回だけ行う。
        # 質問のたびに各PDFをEmbeddingし直す必要はない。
        if isinstance(pdf_paths, Path):
            pdf_paths = [pdf_paths]
        else:
            pdf_paths = list(pdf_paths)
        if not pdf_paths:
            raise ValueError("読み込むPDFが指定されていません。")

        self.model = SentenceTransformer(model_name)
        self.synonym_groups = synonym_groups
        self.pdf_paths = pdf_paths
        self.pages = []
        for number, pdf_path in enumerate(pdf_paths, start=1):
            self.pages.extend(extract_and_clean_pages(pdf_path, f"d{number}"))
        self.chunks = create_chunks(self.pages, self.model)

        if not self.chunks:
            raise ValueError("PDFから検索可能な文字を抽出できませんでした。OCRが必要な可能性があります。")

        # 全ChunkをEmbeddingへ変換し、意味検索用に保存する。
        self.vectors = self.model.encode(
            [chunk.embedding_text for chunk in self.chunks],
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        # normalize_embeddings=Trueでベクトルの長さを1にそろえ、
        # Chunkの文章量ではなく向き（意味の近さ）を比較しやすくする。
        # 同じChunkを文字n-gramへ変換し、文字一致検索用にも保存する。
        self.doc_terms = [
            Counter(char_ngrams(text_with_reading(chunk.embedding_text)))
            for chunk in self.chunks
        ]
        self.doc_lengths = [sum(terms.values()) for terms in self.doc_terms]
        self.average_doc_length = sum(self.doc_lengths) / max(1, len(self.doc_lengths))

        # PDFに実在する見出しを質問文から見つけるため、見出しの別名も準備する。
        # 「教えて」「説明して」などの依頼表現一覧は使用しない。
        self.title_aliases = [make_title_aliases(chunk.title) for chunk in self.chunks]

        self.document_frequency: Counter[str] = Counter()
        for terms in self.doc_terms:
            self.document_frequency.update(terms.keys())

    def expand_question(self, question: str) -> QueryExpansion:
        """このIndexで使用する辞書を使って質問語彙を展開する。"""
        return expand_query(question, self.synonym_groups)

    def lexical_scores(
        self,
        question: str,
        expansion: QueryExpansion | None = None,
    ) -> list[float]:
        """文字n-gram版BM25で、質問と各Chunkの文字一致を採点する。

        よくある文字より、珍しい専門用語が一致したときに高得点になる。
        質問全文を使うが、PDFにない依頼表現は一致しないため得点にならない。
        日本語の形態素解析ライブラリは不要。
        """
        document_count = len(self.chunks)
        k1 = 1.5
        b = 0.75
        # 依頼表現を名前で列挙せず、文字の種類から検索向きの部分を選ぶ。
        # 同義語辞書に一致した場合は、そのグループの表現も検索語にする。
        expansion = expansion or self.expand_question(question)
        query_terms = Counter(
            gram
            for text in expansion.search_texts
            for gram in query_char_ngrams(text)
        )
        raw_scores = []
        coverages = []

        for terms, length in zip(self.doc_terms, self.doc_lengths):
            score = 0.0
            matched_terms = 0
            for term, query_count in query_terms.items():
                frequency = terms.get(term, 0)
                if not frequency:
                    continue
                matched_terms += 1
                df = self.document_frequency[term]
                # IDF: 多くのChunkにある普通の文字列は軽く、
                # 少数のChunkだけにある専門用語は重く評価する。
                idf = math.log(1 + (document_count - df + 0.5) / (df + 0.5))
                # 文書長補正: 長いChunkが文字数だけで有利になるのを防ぐ。
                denominator = frequency + k1 * (
                    1 - b + b * length / max(1.0, self.average_doc_length)
                )
                score += query_count * idf * frequency * (k1 + 1) / denominator
            raw_scores.append(score)
            coverages.append(matched_terms / max(1, len(query_terms)))

        maximum = max(raw_scores, default=0.0)
        if maximum <= 0:
            return [0.0] * document_count

        # 0〜1へそろえたBM25と、質問文字列の一致率を組み合わせる。
        return [
            (raw_score / maximum) * coverage
            for raw_score, coverage in zip(raw_scores, coverages)
        ]

    def search(
        self,
        question: str,
        top_k: int = FINAL_TOP_K,
        expansion: QueryExpansion | None = None,
    ) -> list[SearchResult]:
        """意味検索と文字一致検索を統合し、Qwenへ渡すChunkを決める。"""

        expansion = expansion or self.expand_question(question)

        # ① 元質問と辞書展開した質問をEmbeddingに変換する。
        # 各Chunkについて最も高い類似度を使うため、元質問の意味検索結果を
        # 保ったまま、略語・言い換えで見つかる可能性を追加できる。
        question_vectors = self.model.encode(
            list(expansion.dense_queries),
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        dense_matrix = util.cos_sim(question_vectors, self.vectors)
        dense_scores = dense_matrix.max(dim=0).values.cpu().tolist()
        # ② 同じ質問について、文字一致の点数も求める。
        lexical_scores = self.lexical_scores(question, expansion)
        original_lexical_scores = self.lexical_scores(
            question,
            QueryExpansion(question),
        )

        dense_order = sorted(range(len(self.chunks)), key=dense_scores.__getitem__, reverse=True)
        lexical_order = sorted(range(len(self.chunks)), key=lexical_scores.__getitem__, reverse=True)
        dense_ranks = {index: rank for rank, index in enumerate(dense_order, start=1)}
        lexical_ranks = {
            index: rank
            for rank, index in enumerate(lexical_order, start=1)
            if lexical_scores[index] > 0
        }

        # ③ PDFの見出しが質問文に含まれているか確認する。
        # 質問が「ニューラル言語モデルをざっくり聞かせて」のような
        # 未登録の依頼表現でも、見出し部分を自動的に見つけられる。
        normalized_questions = tuple(
            normalize_for_search(text)
            for text in expansion.search_texts
            if normalize_for_search(text)
        )
        exact_or_title_hits = set()
        flags = {}
        synonym_phrase_hits = {}
        matched_synonyms = tuple(
            term
            for group in expansion.matched_groups
            for term in group
        )
        for index, chunk in enumerate(self.chunks):
            body = normalize_for_search(chunk.text)
            searchable_chunk = f"{chunk.title}\n{chunk.text}"
            aliases = self.title_aliases[index]
            exact_title = any(
                alias == query
                for alias in aliases
                for query in normalized_questions
            )
            title_contains = any(
                alias in query
                for alias in aliases
                for query in normalized_questions
            )
            phrase_in_text = any(
                len(query) >= 2 and query in body
                for query in normalized_questions
            )
            flags[index] = (exact_title, title_contains, phrase_in_text)
            synonym_phrase_hits[index] = any(
                synonym_is_in_question(searchable_chunk, synonym)
                for synonym in matched_synonyms
            )
            if exact_title or title_contains:
                exact_or_title_hits.add(index)

        # ④ 意味検索Top-20、文字一致Top-20、見出し一致を合流する。
        # この段階ではまだ最終Top-5へ絞らない。
        candidates = (
            set(dense_order[:CANDIDATE_K])
            | set(lexical_order[:CANDIDATE_K])
            | exact_or_title_hits
        )
        # 普通の質問では参考文献ページを少し下げる。
        # 質問が参考文献や論文を求めている場合は下げない。
        wants_references = any(
            word in normalize_for_search(question)
            for word in ("参考文献", "出典", "論文", "引用")
        )

        ranked: list[SearchResult] = []
        for index in candidates:
            exact_title, title_contains, phrase_in_text = flags[index]
            lexical_rank = lexical_ranks.get(index)

            # ⑤ RRFで2種類の検索順位をまとめる。
            # 意味検索を60%、文字一致検索を40%として扱う。
            combined = 0.6 / (60 + dense_ranks[index])
            if lexical_rank is not None:
                combined += 0.4 / (60 + lexical_rank)
            # 見出しや本文に中心語句がある場合は追加点を与える。
            if exact_title:
                combined += 0.020
            elif title_contains:
                combined += 0.012
            elif phrase_in_text:
                combined += 0.004

            title_normalized = normalize_for_search(self.chunks[index].title)
            is_reference_page = "reference" in title_normalized or "参考文献" in title_normalized
            if is_reference_page and not wants_references:
                combined -= 0.006

            lexical_ratio = lexical_scores[index]
            ranked.append(SearchResult(
                chunk=self.chunks[index],
                dense_score=dense_scores[index],
                lexical_score=lexical_scores[index],
                lexical_ratio=lexical_ratio,
                dense_rank=dense_ranks[index],
                lexical_rank=lexical_rank,
                exact_title=exact_title,
                title_contains=title_contains,
                phrase_in_text=phrase_in_text,
                combined_score=combined,
            ))

        ranked.sort(key=lambda result: result.combined_score, reverse=True)

        # ⑥ 最終順位から、根拠があるChunkだけを最大top_k件選ぶ。
        selected = []
        chunk_indices = {
            chunk.chunk_id: index
            for index, chunk in enumerate(self.chunks)
        }
        # PDFが違えば同じページ番号でも別の出典として扱う。
        page_counts: Counter[tuple[str, int]] = Counter()
        for result in ranked:
            index = chunk_indices[result.chunk.chunk_id]
            # 辞書で増えた語の一部分だけが偶然一致した候補は採用しない。
            # 元の質問が十分一致するか、追加した同義語全体がChunkに
            # 存在する場合だけ、Lexical検索を根拠として認める。
            if expansion.matched_groups:
                # 辞書が発火した質問では、グループ内の語全体があることも
                # 確認し、「方法」など一部分だけの偶然一致を除外する。
                has_lexical_evidence = (
                    result.lexical_ratio >= MIN_LEXICAL_RATIO
                    and synonym_phrase_hits[index]
                )
            else:
                has_lexical_evidence = (
                    original_lexical_scores[index] >= MIN_LEXICAL_RATIO
                )
            has_semantic_evidence = result.dense_score >= MIN_DENSE_SCORE
            has_title_evidence = result.exact_title or result.title_contains

            # 意味・文字・見出しのどれにも根拠がない候補は除外する。
            # 資料にない質問で、無理に回答することを減らすための処理。
            if not (has_lexical_evidence or has_semantic_evidence or has_title_evidence):
                continue
            page_key = (result.chunk.document_id, result.chunk.page)
            if page_counts[page_key] >= MAX_CHUNKS_PER_PAGE:
                continue

            selected.append(result)
            page_counts[page_key] += 1
            if len(selected) == top_k:
                break

        return selected


def print_results(results: list[SearchResult]) -> None:
    """どのページが、なぜ選ばれたかを画面に表示する。"""
    print("\n検索された資料：\n")
    if not results:
        print("関連する資料が見つかりませんでした。")
        return

    for rank, result in enumerate(results, start=1):
        lexical_rank = result.lexical_rank if result.lexical_rank is not None else "-"
        content_label = "表" if result.chunk.content_type == "table" else "本文"
        print(
            f"{rank}. {result.chunk.document_name} / "
            f"{result.chunk.page}ページ / {content_label} / {result.chunk.title}\n"
            f"   意味類似度={result.dense_score:.3f}, "
            f"意味順位={result.dense_rank}, 文字一致順位={lexical_rank}"
        )
        print(result.chunk.text)
        print()


def print_query_expansion(expansion: QueryExpansion) -> None:
    """辞書によって実際に追加された検索表現を表示する。"""
    if not expansion.matched_groups:
        return
    print("\n検索語彙の拡張：")
    for group in expansion.matched_groups:
        print(f"  - {' = '.join(group)}")


def find_title_reading_matches(
    question: str,
    results: list[SearchResult],
) -> list[tuple[str, str]]:
    """質問のひらがな語と、検索結果の漢字見出しの対応を返す。

    例:
        「じこかいきげんごもでる」
        → 「自己回帰言語モデル」

    検索時に見出し一致と確認された結果だけを使う。
    この対応を回答モデルに渡すことで、資料が漢字、質問が
    ひらがなでも同じ用語だと理解できるようにする。
    """
    normalized_question = normalize_for_search(question)
    matches: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for result in results:
        if not (result.exact_title or result.title_contains):
            continue

        short_title = re.split(
            r"[（(【\[:：]",
            result.chunk.title,
            maxsplit=1,
        )[0].strip()
        if not short_title:
            continue

        original = normalize_for_search(short_title)
        reading = normalize_for_search(to_hiragana(short_title))
        if (
            len(reading) < 2
            or reading == original
            or reading not in normalized_question
        ):
            continue

        match = (reading, short_title)
        if match not in seen:
            seen.add(match)
            matches.append(match)

    return matches


def build_answer_messages(
    question: str,
    results: list[SearchResult],
    expansion: QueryExpansion | None = None,
) -> list[dict[str, str]]:
    """Qwenへ渡す回答ルール、語彙対応、参考資料を作る。"""

    # 各Chunkに資料ID・PDF名・ページ・種類・見出しを付ける。
    # 表Chunkは列名とセル値の対応もそのままQwenへ渡す。
    references = "\n\n".join(
        f"【資料ID: {result.chunk.chunk_id} / "
        f"PDF: {result.chunk.document_name} / {result.chunk.page}ページ / "
        f"種類: {'表' if result.chunk.content_type == 'table' else '本文'} / "
        f"見出し: {result.chunk.title}】\n{result.chunk.text}"
        for result in results
    )

    reading_matches = find_title_reading_matches(question, results)
    if reading_matches:
        reading_context = "\n".join(
            f"・「{reading}」は「{title}」の読み"
            for reading, title in reading_matches
        )
    else:
        reading_context = "該当なし"

    synonym_groups = expansion.matched_groups if expansion else ()
    if synonym_groups:
        synonym_context = "\n".join(
            f"・{' = '.join(group)}"
            for group in synonym_groups
        )
    else:
        synonym_context = "該当なし"

    return [
        {
            "role": "system",
            "content": (
                "渡された参考資料だけを根拠に、日本語で分かりやすく回答してください。"
                "資料にない内容を推測しないでください。"
                "「検索システムが確認した読みの対応」に示された"
                "ひらがな語と見出しは、同じ用語として扱ってください。"
                "「検索システムが確認した同義語・関連表記」にある語も、"
                "検索上は同じ概念の表記として扱ってください。"
                "読みの対応だけを回答して終わらず、対応する漢字語について"
                "質問された内容を参考資料から説明してください。"
                "回答の各要点に、根拠となるPDF名とページを"
                "丸括弧内に付けてください。PDF名とページは、"
                "参考資料ラベルの「PDF:」と「ページ」にある実際の値を"
                "そのまま使ってください。"
                "参考資料に答えがない場合は「資料からは分かりません」と答えてください。"
            ),
        },
        {
            "role": "user",
            "content": (
                "検索システムが確認した読みの対応：\n"
                f"{reading_context}\n\n"
                "検索システムが確認した同義語・関連表記：\n"
                f"{synonym_context}\n\n"
                f"参考資料：\n{references}\n\n質問：\n{question}"
            ),
        },
    ]


def generate_answer(
    question: str,
    results: list[SearchResult],
    expansion: QueryExpansion | None = None,
) -> str:
    """検索結果だけを参考資料としてLM StudioのQwenへ送る。"""

    # OpenAI互換APIを使ってLM StudioのLocal Serverへ接続する。
    # このapi_keyはLM Studio用のダミー文字列で、OpenAIのAPIキーではない。
    client = OpenAI(base_url=LM_STUDIO_URL, api_key="lm-studio")
    try:
        models = client.models.list()
    except APIConnectionError as error:
        raise RuntimeError(
            "LM Studioに接続できません。"
            "モデルとLocal Serverを起動するか、"
            "--retrieve-onlyで検索だけを実行してください。"
        ) from error
    if not models.data:
        raise RuntimeError("LM Studioにロード済みのモデルがありません。")
    available_models = {model.id for model in models.data}
    if LM_STUDIO_MODEL and LM_STUDIO_MODEL not in available_models:
        available = ", ".join(sorted(available_models))
        raise RuntimeError(
            f"LM_STUDIO_MODEL={LM_STUDIO_MODEL} がロードされていません。"
            f"利用可能: {available}"
        )
    chat_model = LM_STUDIO_MODEL or models.data[0].id

    # systemは回答ルール、userは実際の参考資料と質問を表す。
    try:
        response = client.chat.completions.create(
            model=chat_model,
            messages=build_answer_messages(question, results, expansion),
            # 小さめにすると、回答の表現が安定しやすい。
            temperature=0.2,
        )
    except APIConnectionError as error:
        raise RuntimeError(
            "LM Studioとの通信が途切れました。"
            "Local Serverの状態を確認してください。"
        ) from error
    return response.choices[0].message.content or ""


def ask(index: HybridPdfIndex, question: str, retrieve_only: bool) -> None:
    """1つの質問について、検索と回答を順番に実行する。"""
    expansion = index.expand_question(question)
    print_query_expansion(expansion)
    results = index.search(question, expansion=expansion)
    print_results(results)
    if not results:
        return
    if retrieve_only:
        return

    print("LLMの回答：\n")
    try:
        print(generate_answer(question, results, expansion))
    except RuntimeError as error:
        print(f"回答生成エラー: {error}", file=sys.stderr)


def collect_pdf_paths(inputs: list[str]) -> list[Path]:
    """PDFファイルとフォルダを受け取り、読み込むPDF一覧を作る。

    フォルダを指定した場合は、サブフォルダも含めてPDFを探す。
    同じPDFが複数回指定されても1回だけ読み込む。
    """
    candidates: list[Path] = []
    for value in inputs:
        source = Path(value).expanduser()
        if not source.exists():
            raise FileNotFoundError(f"PDFまたはフォルダが見つかりません: {source.resolve()}")
        if source.is_dir():
            candidates.extend(
                path for path in source.rglob("*")
                if path.is_file() and path.suffix.lower() == ".pdf"
            )
        elif source.suffix.lower() == ".pdf":
            candidates.append(source)
        else:
            raise ValueError(f"PDF以外のファイルは読み込めません: {source.resolve()}")

    unique_paths: list[Path] = []
    seen: set[str] = set()
    for path in sorted(candidates, key=lambda item: str(item.resolve()).casefold()):
        resolved = path.resolve()
        key = str(resolved).casefold()
        if key in seen:
            continue
        seen.add(key)
        unique_paths.append(resolved)

    if not unique_paths:
        locations = ", ".join(inputs)
        raise FileNotFoundError(f"PDFが見つかりません: {locations}")
    return unique_paths


def resolve_synonym_path(value: str | None, disabled: bool) -> Path | None:
    """CLI、環境変数、既定ファイルの順で同義語辞書を決める。"""
    if disabled:
        return None
    if value:
        return Path(value).expanduser()
    if SYNONYMS_ENV_PATH or DEFAULT_SYNONYMS_PATH.exists():
        return DEFAULT_SYNONYMS_PATH.expanduser()
    return None


def main() -> None:
    """起動設定を読み、質問を繰り返し受け付ける。"""
    configure_console_output()
    parser = argparse.ArgumentParser(description="日本語PDF向けハイブリッドRAG")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {APP_VERSION}",
    )
    parser.add_argument(
        "pdfs",
        nargs="*",
        help=(
            "読み込むPDFまたはフォルダ。複数指定可能。"
            "省略時は .\\documents 内のPDFを読み込む"
        ),
    )
    parser.add_argument("--question", "-q", help="1回だけ質問して終了")
    parser.add_argument(
        "--synonyms",
        help=(
            "同義語辞書JSON。省略時はRAG_SYNONYMS_PATH、"
            "またはスクリプトと同じ場所のsynonyms.json"
        ),
    )
    parser.add_argument(
        "--no-synonyms",
        action="store_true",
        help="同義語辞書を使わずに実行",
    )
    parser.add_argument(
        "--retrieve-only",
        action="store_true",
        help="LM Studioへ接続せず検索結果だけ表示",
    )
    args = parser.parse_args()

    pdf_paths = collect_pdf_paths(args.pdfs or ["documents"])
    synonym_path = resolve_synonym_path(args.synonyms, args.no_synonyms)
    synonym_groups = load_synonym_groups(synonym_path)

    # 全PDFの検索準備は起動時に1回だけ行う。
    print(f"{len(pdf_paths)}件のPDFを読み込み、検索用インデックスを作成しています...")
    for pdf_path in pdf_paths:
        print(f"  - {pdf_path.name}")
    if synonym_path:
        print(f"同義語辞書：{synonym_path.resolve()}（{len(synonym_groups)}グループ）")
    else:
        print("同義語辞書：未使用")
    index = HybridPdfIndex(pdf_paths, synonym_groups=synonym_groups)
    print(
        f"準備完了：{len(index.pdf_paths)}PDF、"
        f"{len(index.pages)}ページ、{len(index.chunks)}チャンク"
    )

    if args.question:
        ask(index, args.question, args.retrieve_only)
        return

    print("質問を繰り返し入力できます。終了する場合は空欄のままEnterを押してください。")
    # 空欄でEnterが押されるまで、同じPDF集合へ何度でも質問できる。
    while True:
        question = input("\n質問：").strip()
        if not question:
            break
        ask(index, question, args.retrieve_only)


# このファイルを直接実行したときだけmain()を動かす。
if __name__ == "__main__":
    main()

