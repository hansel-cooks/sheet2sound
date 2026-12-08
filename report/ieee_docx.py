"""Minimal IEEE-style writer that reuses the authors' original .docx as the template
(page size, margins, single-column title block + continuous two-column body)."""
import copy
import re

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

FONT = "Times New Roman"


class IEEEDoc:
    def __init__(self, template):
        self.d = docx.Document(template)
        body = self.d.element.body
        # keep the paragraph carrying the first (title-block) section break and the final sectPr
        self.break_p = None
        for p in list(body.iterchildren()):
            if p.tag == qn("w:p") and p.find(qn("w:pPr")) is not None and \
                    p.find(qn("w:pPr")).find(qn("w:sectPr")) is not None and self.break_p is None:
                self.break_p = p
                for child in list(p):
                    if child.tag != qn("w:pPr"):
                        p.remove(child)
                continue
            if p.tag == qn("w:sectPr"):
                continue
            body.remove(p)
        self.in_title = True
        # The template footer contains the PAGE field twice ("11", "22", ...); keep one.
        for sec in self.d.sections:
            for ftr in (sec.footer,):
                for p in ftr.paragraphs:
                    flds = p._p.findall(qn("w:fldSimple"))
                    for extra in flds[1:]:
                        p._p.remove(extra)

    # ---------------------------------------------------------------- low level
    def _para(self, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=2, first_indent=None):
        p = self.d.add_paragraph()
        if self.in_title:
            self.break_p.addprevious(p._p)
        p.alignment = align
        pf = p.paragraph_format
        pf.space_after = Pt(space_after)
        pf.space_before = Pt(0)
        if first_indent is not None:
            pf.first_line_indent = Inches(first_indent)
        return p

    @staticmethod
    def _run(p, text, size=9, bold=None, italic=None, sup=False):
        r = p.add_run(text)
        r.font.name = FONT
        r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        r.font.size = Pt(size)
        r.bold, r.italic = bold, italic
        if sup:
            r.font.superscript = True
        return r

    def rich(self, p, text, size=9):
        """**bold** and *italic* inline markup."""
        for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not tok:
                continue
            if tok.startswith("**"):
                self._run(p, tok[2:-2], size, bold=True)
            elif tok.startswith("*"):
                self._run(p, tok[1:-1], size, italic=True)
            else:
                self._run(p, tok, size)

    # ---------------------------------------------------------------- blocks
    def title(self, text):
        self._run(self._para(WD_ALIGN_PARAGRAPH.CENTER, 6), text, 22, bold=True)

    def centered(self, text, size, italic=None, space_after=1):
        self._run(self._para(WD_ALIGN_PARAGRAPH.CENTER, space_after), text, size, italic=italic)

    def end_title(self):
        self.in_title = False

    def labelled(self, label, text):
        p = self._para(space_after=4)
        self._run(p, label + "—", 9, bold=True, italic=True)
        self.rich(p, text)

    def heading(self, text):
        p = self._para(WD_ALIGN_PARAGRAPH.CENTER, 3)
        p.paragraph_format.space_before = Pt(6)
        self._run(p, text, 10, bold=True)

    def subheading(self, text):
        p = self._para(WD_ALIGN_PARAGRAPH.LEFT, 2)
        p.paragraph_format.space_before = Pt(3)
        self._run(p, text, 10, italic=True)

    def para(self, text, indent=0.15):
        self.rich(self._para(first_indent=indent), text)

    def bullet(self, text):
        p = self._para(space_after=1)
        p.paragraph_format.left_indent = Inches(0.15)
        p.paragraph_format.first_line_indent = Inches(-0.1)
        self.rich(p, "• " + text)

    def equation(self, text, number):
        p = self._para(WD_ALIGN_PARAGRAPH.CENTER, 3)
        self._run(p, text, 9, italic=True)
        self._run(p, f"\t({number})", 9)

    def figure(self, path, caption, width=3.3):
        p = self._para(WD_ALIGN_PARAGRAPH.CENTER, 1)
        p.add_run().add_picture(str(path), width=Inches(width))
        c = self._para(WD_ALIGN_PARAGRAPH.JUSTIFY, 6)
        self._run(c, caption.split(".", 1)[0] + ".", 8)
        self._run(c, caption.split(".", 1)[1], 8)

    def table(self, number, caption, header, rows, col_widths=None, size=7.5):
        c = self._para(WD_ALIGN_PARAGRAPH.CENTER, 0)
        c.paragraph_format.space_before = Pt(4)
        self._run(c, f"TABLE {number}", 8)
        self._run(self._para(WD_ALIGN_PARAGRAPH.CENTER, 2), caption.upper(), 7.5)
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, h in enumerate(header):
            cell = t.rows[0].cells[j]
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._run(cell.paragraphs[0], h, size, bold=True)
        for i, row in enumerate(rows, start=1):
            for j, v in enumerate(row):
                cell = t.rows[i].cells[j]
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
                self.rich(cell.paragraphs[0], str(v), size)
        if col_widths:
            for row in t.rows:
                for j, wdt in enumerate(col_widths):
                    row.cells[j].width = Inches(wdt)
        self._para(space_after=3)

    def reference(self, n, text):
        p = self._para(WD_ALIGN_PARAGRAPH.JUSTIFY, 1)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        self._run(p, f"[{n}]\t", 8)
        self.rich(p, text, 8)

    def save(self, path):
        self.d.save(str(path))
