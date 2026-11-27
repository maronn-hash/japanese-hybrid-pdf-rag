# Japanese Hybrid PDF RAG

日本語PDFを対象に、**意味検索・文字一致検索・見出し照合・ひらがな読み検索・同義語による語彙拡張**を組み合わせ、根拠となるPDF名とページ番号付きで回答するローカルRAGです。回答生成にはLM Studio上のローカルLLMを使用します。

## このプロジェクトで解決した課題

単純なDense検索のTop-Kだけでは、正解ページの意味類似度が十分でも順位が低く、LLMへ根拠が渡らないことがあります。また、PDFの表、表記揺れ、漢字とひらがなの違いによって検索や回答が失敗します。

本システムでは、次の処理を一つの検索パイプラインへ統合しました。

- Sentence TransformersによるDense検索
- 文字2-4 gram版BM25によるLexical検索
- PDF見出しとの完全一致・部分一致
- `pykakasi`による漢字・カタカナの読み検索
- JSON同義語辞書による略語・日本語・英語の双方向語彙拡張
- `pdfplumber`による表の行列抽出
- RRFによる検索順位の統合
- 根拠の弱いChunkを除外するEvidence Filter
- PDF名・ページ番号付きのローカルLLM回答

## システム構成

```mermaid
flowchart LR
    A[複数のPDF] --> B[pypdf 本文抽出]
    A --> C[pdfplumber 表抽出]
    B --> D[約90トークンでChunk化]
    C --> D
    D --> E[Dense Index]
    D --> F[文字n-gram BM25 Index]
    D --> G[見出し・ひらがな読み Index]
    Q[ユーザーの質問] --> H[正規化・読み生成・同義語展開]
    H --> E
    H --> F
    H --> G
    E --> I[各方式のTop-20]
    F --> I
    G --> I
    I --> J[RRF + 一致ボーナス]
    J --> K[Evidence Filter / Top-5]
    K --> L[LM StudioのローカルLLM]
    L --> M[回答 + PDF名 + ページ]
```

詳細は [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) にまとめています。

## 主な工夫

### 1. 一つの検索方式に依存しない

意味検索で順位が低いページでも、専門語の文字一致や見出し一致から候補へ復帰できます。DenseとLexicalの点数を直接足さず、順位ベースのRRFで統合します。

### 2. 漢字をひらがなで検索できる

PDF側の「自己回帰言語モデル」に対して、次の質問でも検索できます。

```text
じこかいきげんごもでるについて教えて
```

検索で確認した「ひらがなの質問語 = 漢字の見出し」という対応は回答モデルにも渡します。そのため、検索後にLLMが表記の違いを理由に「資料からは分かりません」と誤回答することを防ぎます。

### 3. 同義語と略語をコードの外で管理する

`synonyms.json`の同じグループにある語を双方向に展開します。例えば「ARモデル」が入力されると、「自己回帰言語モデル」や英語表記も検索候補になります。

```json
{
  "groups": [
    ["自己回帰言語モデル", "自己回帰モデル", "ARモデル"],
    ["大規模言語モデル", "LLM", "Large Language Model"]
  ]
}
```

展開結果はDense検索、BM25、見出し照合、回答プロンプトへ共通して渡します。辞書が発火した質問では、グループ内のいずれかの語全体がChunkにあることも確認し、一部分だけの偶然一致を除外します。

### 4. 表を行列の関係ごと保持する

表は次のような検索可能な文章へ変換し、列名と値の対応を残します。

```text
製品名: Nova-3 | 担当: AI Platform | 公開日: 2026-11-15 | 状態: Beta
```

### 5. 根拠のない回答を減らす

最終候補は、意味類似度、文字一致率、見出し一致のいずれかを満たす必要があります。LLMには選ばれたChunkだけを渡し、資料に根拠がない場合は回答しないよう指示します。

## デモ

公開用の架空資料 [documents/portfolio_demo.pdf](documents/portfolio_demo.pdf) を同梱しています。講義資料や社内資料は含まれていません。

検索だけを確認する例:

```powershell
python rag_pdf_hybrid.py documents/portfolio_demo.pdf `
  --question "じこかいきげんごもでるについて教えて" `
  --retrieve-only
```

表検索の例:

```powershell
python rag_pdf_hybrid.py documents/portfolio_demo.pdf `
  --question "Nova-3の公開日はいつ？" `
  --retrieve-only
```

同義語展開の例:

```powershell
python rag_pdf_hybrid.py documents/portfolio_demo.pdf `
  --question "ARモデルについて教えて" `
  --retrieve-only
```

## セットアップ

推奨環境はPython 3.11または3.12です。

### Windows

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_windows.ps1
```

### 手動セットアップ

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

LM Studioで会話モデルをロードし、Local Serverを起動してから実行します。

```powershell
python rag_pdf_hybrid.py --question "旅費精算の期限を教えて"
```

`--retrieve-only`を付けるとLM Studioなしで検索部分だけを確認できます。

LM Studioに接続できない場合は、スタックトレースではなく起動方法の案内を表示します。

## 設定

環境変数でモデルと接続先を変更できます。

| 環境変数 | 初期値 | 用途 |
|---|---|---|
| `RAG_EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | 検索用Embeddingモデル |
| `RAG_SYNONYMS_PATH` | スクリプトと同じ場所の`synonyms.json` | 同義語辞書の場所 |
| `LM_STUDIO_URL` | `http://localhost:1234/v1` | OpenAI互換APIの接続先 |
| `LM_STUDIO_MODEL` | 未指定 | 使用するロード済みモデル。未指定時は先頭のモデル |

## 技術スタック

| 分類 | 技術 |
|---|---|
| PDF抽出 | pypdf、pdfplumber |
| Embedding | Sentence Transformers |
| Lexical検索 | Character n-gram、BM25 |
| 読み変換 | pykakasi |
| 語彙拡張 | JSON同義語辞書、NFKC正規化、読み仮名 |
| 順位統合 | Reciprocal Rank Fusion |
| 回答生成 | LM Studio、OpenAI互換API |
| 対応範囲 | 複数PDF、本文、表、日本語、ひらがな質問 |

## 動作確認

```powershell
python tests/test_portfolio_smoke.py
```

確認対象:

- 全角・半角をそろえるNFKC正規化
- 「自己回帰言語モデル」のひらがな読み生成
- 見出し読みと質問の照合
- 回答モデルへ読みの対応を渡すプロンプト
- 同義語の双方向展開と短い英字略語の誤一致防止
- Python構文とJSONに依存しない単体実行

## ディレクトリ構成

```text
portfolio_pdf_rag/
├─ README.md
├─ PORTFOLIO_DESCRIPTION.md
├─ rag_pdf_hybrid.py
├─ synonyms.json
├─ requirements.txt
├─ requirements-dev.txt
├─ setup_windows.ps1
├─ documents/
│  ├─ README.md
│  └─ portfolio_demo.pdf
├─ docs/
│  └─ ARCHITECTURE.md
├─ tests/
│  └─ test_portfolio_smoke.py
└─ tools/
   └─ create_sample_pdf.py
```

## 制限事項

- スキャンPDFにはOCRが必要です。
- 罫線のない表や複雑な結合セルは追加調整が必要です。
- `pykakasi`は人名や専門用語の読みを誤る場合があります。
- 同義語辞書の語は同じ概念として扱うため、対象分野に合わせた確認が必要です。
- 起動時にIndexを再作成します。大規模運用ではIndex保存とVector DBが必要です。
- Thresholdは対象資料を使った評価と調整が必要です。

## 公開時のデータ方針

このフォルダはポートフォリオ公開用です。個人の絶対パス、実務資料、講義PDF、APIキー、モデル本体を含めていません。自身のPDFを試す場合は、公開権限を確認したファイルだけを `documents` に追加してください。

