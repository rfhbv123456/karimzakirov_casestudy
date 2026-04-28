"""Build a single-page A2 poster.pdf using reportlab + embedded figures."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A2
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)


ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"


def build_poster(out: Path) -> None:
    doc = BaseDocTemplate(str(out), pagesize=A2,
                          leftMargin=18*mm, rightMargin=18*mm,
                          topMargin=15*mm, bottomMargin=15*mm)
    pw, ph = A2
    avail_w = pw - 36*mm
    avail_h = ph - 30*mm
    col_gap = 8*mm
    col_w = (avail_w - col_gap) / 2

    title_h = 35*mm
    title_frame = Frame(18*mm, ph - 15*mm - title_h, avail_w, title_h, showBoundary=0,
                        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    body_h = avail_h - title_h - 4*mm
    body_y = 15*mm
    left = Frame(18*mm, body_y, col_w, body_h, showBoundary=0,
                 leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    right = Frame(18*mm + col_w + col_gap, body_y, col_w, body_h, showBoundary=0,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="poster", frames=[title_frame, left, right])])

    ss = getSampleStyleSheet()
    title = ParagraphStyle("Title", parent=ss["Title"], fontSize=34, leading=40,
                           alignment=1, textColor=colors.HexColor("#1f3b66"))
    sub = ParagraphStyle("Sub", parent=ss["Normal"], fontSize=14, leading=18,
                         alignment=1, textColor=colors.HexColor("#444444"))
    h2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=18, leading=22,
                        textColor=colors.HexColor("#1f3b66"), spaceAfter=4)
    body = ParagraphStyle("Body", parent=ss["Normal"], fontSize=11, leading=14)
    bullet = ParagraphStyle("Bul", parent=body, leftIndent=10, bulletIndent=0)
    cap = ParagraphStyle("Cap", parent=body, fontSize=9, leading=11,
                         alignment=1, textColor=colors.HexColor("#666666"))

    story = []
    story.append(Paragraph(
        "Tokenization Across Morphologically Rich and Analytic Languages",
        title))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "A case study on Universal Dependencies: English, Chinese, Turkish, Finnish, Hungarian "
        "&middot; Word / Char / BPE / WordPiece / Unigram &middot; POS-tagging downstream",
        sub))
    story.append(Paragraph("Karim Zakirov &middot; 2026", sub))

    # left column
    story.append(Paragraph("Motivation", h2))
    story.append(Paragraph(
        "Tokenization is the first stage of every NLP pipeline. The choice of tokenizer "
        "directly drives vocabulary size, sequence length, and downstream model quality. "
        "Languages differ wildly in morphology: agglutinative languages (Turkish, Finnish, "
        "Hungarian) pack many morphemes into one word, while analytic languages "
        "(English, Chinese) rely on shorter words or no whitespace at all. We compare five "
        "tokenizers on five UD treebanks under a single POS-tagging pipeline.", body))

    story.append(Paragraph("Research questions &amp; hypotheses", h2))
    qs = [
        "<b>Q1</b> &mdash; Does word-level tokenization explode the vocabulary in "
        "morphologically rich languages?",
        "<b>Q2</b> &mdash; Do BPE / WordPiece / Unigram balance vocabulary size and "
        "sequence length better than pure word or character tokenization?",
        "<b>Q3</b> &mdash; Does tokenization choice change downstream POS-tagging accuracy, "
        "and is the effect language-dependent?",
    ]
    for q in qs:
        story.append(Paragraph("&bull; " + q, bullet))

    story.append(Paragraph("Methodology", h2))
    story.append(Paragraph(
        "<b>Data:</b> Universal Dependencies v2.17 treebanks (EWT, TDT, IMST, Szeged, GSD).<br/>"
        "<b>Tokenizers:</b> Word (whitespace), Character, BPE, WordPiece, Unigram. "
        "Subword vocabulary fixed at 8 000.<br/>"
        "<b>Metrics:</b> vocabulary size, mean / p95 sequence length, fertility "
        "(subtokens per word), OOV rate, characters-per-token compression.<br/>"
        "<b>Downstream:</b> identical BiLSTM tagger (emb=64, hid=128, 4 epochs, Adam 1e-3) "
        "trained on each (language, tokenizer) pair using only the tokenizer&rsquo;s embeddings. "
        "Reported on the official UD test split.", body))

    story.append(Paragraph("Setup", h2))
    setup = [
        ["Languages", "English, Chinese, Turkish, Finnish, Hungarian"],
        ["Datasets", "UD English-EWT, Chinese-GSD, Turkish-IMST, Finnish-TDT, Hungarian-Szeged"],
        ["Tokenizers", "word, char, BPE, WordPiece, Unigram"],
        ["Subword vocab", "8 000 (BPE / WordPiece / Unigram)"],
        ["Task", "Universal POS tagging (17 tags)"],
        ["Model", "BiLSTM, emb 64, hidden 128, dropout 0.3"],
        ["Training", "Adam 1e-3, batch 32, 4 epochs, seed 42"],
    ]
    tab = Table(setup, colWidths=[col_w * 0.32, col_w * 0.68])
    tab.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f7")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
    ]))
    story.append(tab)

    # Move to right column
    story.append(Spacer(1, 1))  # consumed in left
    # Force right column with FrameBreak via ReportLab
    from reportlab.platypus import FrameBreak
    story.append(FrameBreak())

    # right column
    story.append(Paragraph("Results", h2))

    def add_fig(fname: str, caption: str, height_mm: float = 78):
        path = FIGS / fname
        if path.exists():
            story.append(Image(str(path), width=col_w - 4*mm, height=height_mm * mm,
                               kind="proportional"))
            story.append(Paragraph(caption, cap))
            story.append(Spacer(1, 4))
        else:
            story.append(Paragraph(f"<i>(figure missing: {fname})</i>", cap))

    add_fig("fig_vocab_size.png",
            "Vocabulary size (log). Word-level explodes for Finnish &amp; Turkish; "
            "subword keeps it fixed.", 70)
    add_fig("fig_fertility.png",
            "Fertility: subword fragmentation per original word. Highest for "
            "agglutinative Finnish / Turkish.", 70)
    add_fig("fig_seq_length.png",
            "Mean sequence length. Char-level is longest; word is shortest.", 65)
    add_fig("fig_pos_heatmap.png",
            "POS-tagging accuracy on the UD test split.", 65)
    add_fig("fig_tradeoff.png",
            "Vocabulary &harr; downstream accuracy trade-off.", 65)

    story.append(Paragraph("Conclusions", h2))
    concl = [
        "Word-level tokenization is inefficient for morphologically rich languages: "
        "Finnish and Hungarian show very high type/token ratios and large OOV rates.",
        "Character-level minimizes the vocabulary but stretches sequences "
        "3-5x, which hurts the simple BiLSTM tagger.",
        "BPE, WordPiece and Unigram give the best vocab/length trade-off; "
        "Unigram is competitive on Chinese where word boundaries are not whitespace-based.",
        "Downstream accuracy ranking depends on the language: there is no single "
        "winning tokenizer across all languages.",
        "Tokenization metrics correlate with but do not fully determine downstream "
        "POS-tagging accuracy &mdash; embedding capacity and OOV handling matter too.",
    ]
    for c in concl:
        story.append(Paragraph("&bull; " + c, bullet))

    doc.build(story)


if __name__ == "__main__":
    build_poster(ROOT / "poster.pdf")
    print("Wrote poster.pdf")
