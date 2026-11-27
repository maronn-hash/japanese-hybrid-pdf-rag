from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "documents" / "portfolio_demo.pdf"

FONT = "PortfolioJapanese"
FONT_CANDIDATES = (
    Path(r"C:\Windows\Fonts\NotoSansJP-VF.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/noto/NotoSansJP-Regular.ttf"),
)

for font_path in FONT_CANDIDATES:
    if not font_path.exists():
        continue
    try:
        pdfmetrics.registerFont(TTFont(FONT, str(font_path)))
        break
    except Exception:
        continue
else:
    # 日本語フォントが見つからない環境でも生成できるフォールバック。
    FONT = "HeiseiKakuGo-W5"
    pdfmetrics.registerFont(UnicodeCIDFont(FONT))


def page_number(canvas, document):
    canvas.saveState()
    canvas.setFont(FONT, 9)
    canvas.setFillColor(colors.HexColor("#64748B"))
    # 数字だけのフッターはRAG側でページ番号として除去できる。
    canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, str(document.page))
    canvas.restoreState()


def build_pdf() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title="Japanese Hybrid PDF RAG - Portfolio Demo",
        author="Portfolio Sample",
    )

    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "JPTitle",
        parent=styles["Title"],
        fontName=FONT,
        fontSize=24,
        leading=32,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=12 * mm,
    )
    heading = ParagraphStyle(
        "JPHeading",
        parent=styles["Heading1"],
        fontName=FONT,
        fontSize=17,
        leading=24,
        textColor=colors.HexColor("#0F4C81"),
        spaceAfter=5 * mm,
    )
    subheading = ParagraphStyle(
        "JPSubheading",
        parent=styles["Heading2"],
        fontName=FONT,
        fontSize=13,
        leading=20,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=5 * mm,
        spaceAfter=3 * mm,
    )
    body = ParagraphStyle(
        "JPBody",
        parent=styles["BodyText"],
        fontName=FONT,
        fontSize=10.5,
        leading=18,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=3 * mm,
    )
    callout = ParagraphStyle(
        "JPCallout",
        parent=body,
        backColor=colors.HexColor("#EFF6FF"),
        borderColor=colors.HexColor("#93C5FD"),
        borderWidth=0.8,
        borderPadding=8,
        spaceBefore=4 * mm,
        spaceAfter=5 * mm,
    )

    story = [
        Spacer(1, 25 * mm),
        Paragraph("社内ナレッジガイド", title),
        Paragraph(
            "Japanese Hybrid PDF RAGの検索・表抽出・ひらがな読み検索を確認するための架空資料です。",
            ParagraphStyle("JPLead", parent=body, fontSize=12, leading=21, alignment=TA_CENTER),
        ),
        Spacer(1, 15 * mm),
        Paragraph("収録内容", heading),
        Paragraph("1. 旅費精算ルール", body),
        Paragraph("2. AI用語: 自己回帰言語モデル", body),
        Paragraph("3. 製品公開スケジュール", body),
        Paragraph("この資料に記載された会社名・製品名・日付はすべて架空です。", callout),
        PageBreak(),
        Paragraph("旅費精算ルール", heading),
        Paragraph("対象", subheading),
        Paragraph(
            "出張に伴う交通費、宿泊費、出張手当を精算する全社員を対象とします。",
            body,
        ),
        Paragraph("申請期限", subheading),
        Paragraph(
            "出張終了日の翌営業日から5営業日以内に、経費精算システムから申請してください。",
            callout,
        ),
        Paragraph("必要書類", subheading),
        Paragraph(
            "領収書、利用区間が分かる明細、承認済みの出張申請番号を添付します。領収書を紛失した場合は、理由書と上長承認が必要です。",
            body,
        ),
        Paragraph("承認フロー", subheading),
        Paragraph(
            "申請者、直属の上長、経理担当の順に確認します。不備がある申請は申請者へ差し戻されます。",
            body,
        ),
        PageBreak(),
        Paragraph("自己回帰言語モデル (Autoregressive Language Models)", heading),
        Paragraph(
            "自己回帰言語モデルは、文章の同時確率を条件付き確率の積として表現し、前にあるトークンを条件として次のトークンを予測するモデルです。",
            body,
        ),
        Paragraph(
            "確率の連鎖律を使うと、長い系列の確率を、各時点の条件付き確率へ分解できます。条件付き確率から次のトークンを選ぶ処理を繰り返すことで文章を生成します。",
            body,
        ),
        Paragraph(
            "検索例: 『じこかいきげんごもでるについて教えて』。システムは見出しのひらがな読みを作り、漢字表記と同じ用語として検索します。",
            callout,
        ),
        PageBreak(),
        Paragraph("製品公開スケジュール", heading),
        Paragraph(
            "架空のAI製品について、公開日と提供状態をまとめます。",
            body,
        ),
    ]

    table_data = [
        ["製品名", "担当", "公開日", "状態"],
        ["Nova-3", "AI Platform", "2026-11-15", "Beta"],
        ["Orion Search", "Knowledge", "2027-01-20", "計画中"],
        ["Aster Voice", "Interaction", "2027-03-05", "研究段階"],
    ]
    table = Table(table_data, colWidths=[38 * mm, 42 * mm, 38 * mm, 35 * mm], repeatRows=1)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), FONT),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F4C81")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1E293B")),
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#94A3B8")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([
        Spacer(1, 3 * mm),
        table,
        Spacer(1, 8 * mm),
        Paragraph(
            "Nova-3は2026年11月15日にBetaとして公開する計画です。",
            callout,
        ),
    ])

    document.build(story, onFirstPage=page_number, onLaterPages=page_number)
    print(OUTPUT)


if __name__ == "__main__":
    build_pdf()

