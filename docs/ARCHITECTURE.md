# Architecture

## 検索準備

1. PDFファイルまたはフォルダから対象PDFを収集する。
2. `pypdf`で本文、`pdfplumber`で表をページ単位に抽出する。
3. 複数ページで繰り返すヘッダーとフッターを除去する。
4. 本文を約90トークン、20トークン重複でChunk化する。
5. 表は `列名: 値` の形式で行を保持したままChunk化する。
6. 各ChunkへPDF ID、PDF名、ページ、見出し、種類を付ける。
7. Dense Index、文字n-gram Index、見出し・読み別名を作る。
8. `synonyms.json`から同義語・略語グループを読み込む。

## 質問時の検索

```mermaid
sequenceDiagram
    actor User
    participant Normalize as Query Normalizer
    participant Dense as Dense Retriever
    participant BM25 as n-gram BM25
    participant Title as Title/Reading Matcher
    participant Fusion as RRF + Evidence Filter
    participant LLM as Local LLM

    User->>Normalize: 日本語の質問
    Normalize->>Normalize: 同義語・略語を双方向展開
    Normalize->>Dense: 元質問 + 同義語付き質問
    Normalize->>BM25: 内容語 + 読み + 同義語
    Normalize->>Title: 正規化した質問 + 同義語
    Dense-->>Fusion: Top-20
    BM25-->>Fusion: Top-20
    Title-->>Fusion: 見出し一致
    Fusion->>Fusion: RRF・一致ボーナス・根拠判定
    Fusion->>LLM: Top-5 + PDF名 + ページ + 読み・同義語対応
    LLM-->>User: 根拠付き回答
```

## RRF

DenseとLexicalでは点数の尺度が異なるため、点数を直接加算せず順位を統合します。

```text
0.6 / (60 + Dense順位) + 0.4 / (60 + Lexical順位)
```

見出し完全一致、見出し部分一致、本文フレーズ一致には追加点を付けます。

## Evidence Filter

最終候補は次のいずれかを満たす必要があります。

- Dense類似度が0.55以上
- Lexical比率が0.12以上
- 見出し完全一致または部分一致

同じPDFの同じページからは最大2Chunkまで、LLMへ渡すのは最大5Chunkです。

## 読み検索と回答

PDF本文・見出しと質問内容語を`pykakasi`でひらがな化します。元の表記も残すため、漢字検索と読み検索の両方が利用できます。

見出しの読みが質問に含まれた場合は、次の対応を回答プロンプトへ追加します。

```text
「じこかいきげんごもでる」は「自己回帰言語モデル」の読み
```

これにより、RetrieverとGeneratorの解釈をそろえます。

## 同義語による語彙拡張

`synonyms.json`の各グループは双方向です。「ARモデル」が質問に含まれれば、同じグループの「自己回帰言語モデル」「Autoregressive Language Model」も追加します。

- Dense検索は元質問と同義語付き質問を別々にEmbeddingし、Chunkごとの最大類似度を使う
- BM25は元質問、同義語、各語のひらがな読みから文字n-gramを作る
- 見出し照合は元質問と追加語の両方を使う
- 回答モデルにも確認済みの同義語グループを渡す

一部分だけによる誤検索を抑えるため、同義語辞書が発火した質問でLexical一致を根拠にするときは、グループ内のいずれかの語全体が見出しまたは本文に含まれることを確認します。

## 主な設計上の選択

| 選択 | 理由 |
|---|---|
| Character n-gram | 日本語形態素解析を必須にせず専門語を比較できる |
| 外部JSON同義語辞書 | コードを変更せず分野固有の略語・言い換えを追加できる |
| RRF | 異なる検索方式の点数スケールに依存しない |
| ページごとの上限 | 同一ページの類似Chunkだけで根拠が埋まるのを防ぐ |
| 表を別Chunk化 | 列名とセル値の関係を保つ |
| ローカルLLM | PDF本文を外部APIへ送らずに回答できる |

