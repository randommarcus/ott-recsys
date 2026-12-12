"""Build the university capstone report (Word) from reports/capstone/: meta.json plus Markdown chapters.

    python scripts/build_capstone_docx.py                 # -> reports/capstone/Capstone_Report.docx
    python scripts/build_capstone_docx.py --out build/x.docx

Layout follows the Marwadi University MBA (BA) capstone guidelines: A4; margins left 1.5 in, right 0.75 in,
top and bottom 1 in; Times New Roman 12 pt; 1.5 line spacing; justified; no indentation; chapter headings
20 pt bold on a new page; sections 14 pt and subsections 12 pt bold; page numbers bottom centre, none on the
cover, Roman (ii, iii, ...) before Chapter 1 and Arabic from Chapter 1; footer "Marwadi University, Rajkot"
on the left. Figure and chart captions go below, table captions above, numbered by chapter.

Files in reports/capstone/chapters/:
    executive_summary.md   front matter, after the acknowledgement
    abbreviations.md       a pipe table (Abbreviation | Full form) for the list of abbreviations
    abstract.md            front matter, after the lists
    NN_*.md                main matter in order (chapters, publication details, annexures, references)

Markdown supported: # chapter, ## section, ### subsection, paragraphs, **bold**, *italic*, `code`,
bullets (- ), numbered lists (1. ), pipe tables, a table caption line "**Table 3.1** Title" just above a table,
images "![Figure 3.1 Title](../figures/x.png)" or "![Chart 3.1 Title](...)", equations
"[[EQ 3.1]] text of the equation", "*Source: ...*" lines, and "<!-- pagebreak -->".
The lists of figures, tables and charts are tables (Sr. No., Particulars, Page No.) whose page numbers are
Word fields: open the file in Word, press Ctrl+A then F9 to fill them in, as for the contents."""
import argparse
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
CAP = ROOT / "reports" / "capstone"
CHAP = CAP / "chapters"
TEXT_WIDTH_CM = 21.0 - 2.54 * (1.5 + 0.75)  # 15.285 cm
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)")
CAPTION = re.compile(r"^(Figure|Chart|Table) ([A-Z0-9]+\.\d+)\s+(.*)$")
TABLE_TITLE = re.compile(r"^\*\*(Table [A-Z0-9]+\.\d+)\*\*\s+(.*)$")
FONT = "Times New Roman"


# ---------- low-level helpers ----------

def set_font(style_or_run_font, name=FONT):
    style_or_run_font.name = name


def fix_style_fonts(style):
    """Times New Roman everywhere, black, no theme-font override (the default heading styles use Calibri Light)."""
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rfonts.attrib.pop(qn(attr), None)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), FONT)
    style.font.color.rgb = RGBColor(0, 0, 0)


def field(run, code, placeholder=""):
    """Append a Word field (PAGE, TOC, PAGEREF ...) to a run."""
    def fld(kind):
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        return el
    run._r.append(fld("begin"))
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {code} "
    run._r.append(instr)
    run._r.append(fld("separate"))
    t = OxmlElement("w:t")
    t.text = placeholder
    run._r.append(t)
    run._r.append(fld("end"))


def page_numbering(section, fmt, start):
    pg = section._sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        section._sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), str(start))


def set_margins(section):
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    section.left_margin, section.right_margin = Inches(1.5), Inches(0.75)
    section.top_margin = section.bottom_margin = Inches(1.0)
    section.header_distance = section.footer_distance = Cm(1.25)


def footer(section, left_text):
    section.footer.is_linked_to_previous = False
    section.header.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM / 2), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(f"{left_text}\t")
    r.font.size = Pt(10)
    r2 = p.add_run()
    r2.font.size = Pt(10)
    field(r2, "PAGE", "1")


def bookmark(par, name, bid):
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bid))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bid))
    par._p.insert(1 if par._p.pPr is not None else 0, start)
    par._p.append(end)


def add_runs(par, text, size=None, italic=False):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2])
            r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(10)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = par.add_run(part[1:-1])
            r.italic = True
        else:
            r = par.add_run(part)
        if italic:
            r.italic = True
        if size and not (part.startswith("`")):
            r.font.size = Pt(size)


def centered(doc, text="", size=12, bold=False, italic=False, after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after)
    if text:
        r = p.add_run(text)
        r.font.size, r.bold, r.italic = Pt(size), bold, italic
    return p


def title(doc, text, toc=True):
    """A front-matter page title: 20 pt bold, centred. In the contents only when toc is True."""
    p = doc.add_paragraph(text, style="Heading 1" if toc else "Front Title")
    return p


def no_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tbl_pr.append(borders)


def table_rows(doc, header, rows, widths=None, size=11):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate([header] + rows):
        tr_pr = t.rows[i]._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            par = cell.paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT
            par.paragraph_format.line_spacing = 1.0
            par.paragraph_format.space_after = Pt(2)
            if callable(val):
                val(par)
            else:
                add_runs(par, str(val), size=size)
            if i == 0:
                for r in par.runs:
                    r.bold = True
            # keep short tables in one piece, and never leave a header row alone at the foot of a page
            if i < len(rows) and (len(rows) <= 15 or i == 0):
                for cp in cell.paragraphs:
                    cp.paragraph_format.keep_with_next = True
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Cm(w)
    return t


def fixed_layout(table, widths_cm):
    """Fixed column widths that Word respects (autofit off, grid columns set)."""
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    w = OxmlElement("w:tblW")
    w.set(qn("w:w"), str(int(sum(widths_cm) / 2.54 * 1440)))
    w.set(qn("w:type"), "dxa")
    for old in tbl_pr.findall(qn("w:tblW")):
        tbl_pr.remove(old)
    tbl_pr.append(w)
    grid = table._tbl.tblGrid
    for gc, wc in zip(grid.findall(qn("w:gridCol")), widths_cm):
        gc.set(qn("w:w"), str(int(wc / 2.54 * 1440)))


# ---------- document setup ----------

def setup(doc):
    normal = doc.styles["Normal"]
    fix_style_fonts(normal)
    normal.font.size = Pt(12)
    pf = normal.paragraph_format
    pf.line_spacing, pf.space_after, pf.space_before = 1.5, Pt(6), Pt(0)
    pf.first_line_indent = Cm(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.widow_control = True
    for lvl, size, align in ((1, 20, WD_ALIGN_PARAGRAPH.CENTER), (2, 14, WD_ALIGN_PARAGRAPH.LEFT), (3, 12, WD_ALIGN_PARAGRAPH.LEFT)):
        st = doc.styles[f"Heading {lvl}"]
        fix_style_fonts(st)
        st.font.size, st.font.bold, st.font.italic = Pt(size), True, False
        st.paragraph_format.alignment = align
        st.paragraph_format.space_before = Pt(0 if lvl == 1 else 12)
        st.paragraph_format.space_after = Pt(12)
        st.paragraph_format.line_spacing = 1.15
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.page_break_before = lvl == 1
    front = doc.styles.add_style("Front Title", WD_STYLE_TYPE.PARAGRAPH)
    front.base_style = doc.styles["Heading 1"]
    front.paragraph_format.outline_level = 9  # body level: not picked up by the contents
    for name in ("Figure Caption", "Table Caption", "Chart Caption"):
        st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = normal
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        st.paragraph_format.line_spacing = 1.0
        st.paragraph_format.space_after = Pt(12 if name != "Table Caption" else 6)
    for name in ("List Bullet", "List Number"):
        doc.styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        doc.styles[name].paragraph_format.space_after = Pt(3)
    # No automatic hyphenation (no word breaking).
    settings = doc.settings.element
    hy = OxmlElement("w:autoHyphenation")
    hy.set(qn("w:val"), "false")
    settings.append(hy)
    sec = doc.sections[0]
    set_margins(sec)


# ---------- caption collection (first pass) ----------

def collect_captions(files):
    """Every figure, chart and table caption in the order it appears: (kind, number, text, bookmark)."""
    caps = []
    for f in files:
        for line in f.read_text().splitlines():
            s = line.strip()
            img = re.match(r"^!\[(.*)\]\((.*)\)$", s)
            tt = TABLE_TITLE.match(s)
            if img and CAPTION.match(img.group(1)):
                kind, num, text = CAPTION.match(img.group(1)).groups()
            elif tt:
                kind, num = tt.group(1).split(" ")
                text = tt.group(2)
            else:
                continue
            caps.append((kind, num, text.strip().strip("*"), f"cap_{kind.lower()}_{num.replace('.', '_')}"))
    return caps


# ---------- preliminary pages ----------

def cover(doc, m):
    centered(doc, "Capstone Project Report", 16, bold=True, after=18)
    p = centered(doc, after=18)
    p.add_run().add_picture(str(CAP / "assets" / "mu_logo.png"), width=Cm(7.14))
    centered(doc, m["title"], 20, bold=True, after=18)
    centered(doc, f"Problem Statement No. {m['problem_statement']}", 14, after=36)
    centered(doc, "Name of students and enrolment numbers", 13, bold=True, after=6)
    for s in m["students"]:
        centered(doc, f"{s['name']} – {s['enrolment']}", 13, after=4)
    for _ in range(4):
        centered(doc, after=0)
    centered(doc, m["programme"], 13, bold=True, after=4)
    centered(doc, m["faculty"], 12, after=4)
    centered(doc, m["address"], 12, after=18)
    centered(doc, f"Date of submission: {m['submission_date']}", 12, after=0)


def certificate(doc, m):
    p = centered(doc, after=18)
    p.add_run().add_picture(str(CAP / "assets" / "fms_banner.png"), width=Cm(14.29))
    title(doc, "Certificate of Completion").paragraph_format.page_break_before = False  # same page as the banner
    s1, s2 = m["students"]
    doc.add_paragraph(
        f"This is to certify that the Capstone project work presented in the report titled “{m['title']}” "
        f"has been successfully completed by {s1['honorific']} {s1['name']}, Enrolment No. {s1['enrolment']}, and "
        f"{s2['honorific']} {s2['name']}, Enrolment No. {s2['enrolment']}, at the Faculty of Management Studies, "
        "Marwadi University, as part of the partial fulfilment of the requirements for the MBA (Business Analytics) degree.")
    doc.add_paragraph(
        "The project was undertaken under the guidance and supervision of IBM and I hereby affirm that the work meets "
        "the expected academic standards and has been completed to my satisfaction.")
    doc.add_paragraph()
    doc.add_paragraph("Date _____ / _____ / 2027")
    for _ in range(3):
        doc.add_paragraph()
    t = doc.add_table(rows=3, cols=3)
    no_borders(t)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    people = (("Program Coordinator", m["program_coordinator"]), ("HOD", m["hod"]), ("Associate Dean", m["associate_dean"]))
    for j, (role, name) in enumerate(people):
        for i, text in enumerate(("____________________", role, name)):
            par = t.cell(i, j).paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.line_spacing = 1.0
            r = par.add_run(text)
            r.bold = i == 1


def declaration(doc, m):
    title(doc, "Declaration by Students")
    s1, s2 = m["students"]
    doc.add_paragraph(
        f"We hereby declare that the Capstone Project titled “{m['title']}”, submitted by {s1['name']} "
        f"(Enrolment No. {s1['enrolment']}) and {s2['name']} (Enrolment No. {s2['enrolment']}) to Marwadi University, "
        "is the result of our own work.")
    doc.add_paragraph(
        "We affirm that no part of this report has been copied or plagiarised, and that all sources, data and tools have "
        "been duly acknowledged. This report has not been submitted to any other institution for academic or "
        "professional purposes.")
    doc.add_paragraph()
    for s in m["students"]:
        doc.add_paragraph("Signature:")
        doc.add_paragraph(f"{s['name']} ({s['enrolment']})")
        doc.add_paragraph()
    doc.add_paragraph(f"Date: {m['declaration_date']}")


def acknowledgement(doc, m):
    title(doc, "Acknowledgement")
    doc.add_paragraph(
        f"We express our sincere gratitude to our IBM Mentor, {m['ibm_mentor']}, for academic guidance and continuous "
        "support throughout this capstone project.")
    doc.add_paragraph(
        f"We acknowledge the efforts of the Program Coordinator, {m['program_coordinator']}, and express our appreciation "
        f"to the HOD of the Faculty of Management Studies {m['hod']} and Associate Dean {m['associate_dean']} for their "
        "leadership and support.")
    doc.add_paragraph(
        "Lastly, we are grateful to Marwadi University for providing a platform to connect academic knowledge with "
        "business practice.")
    doc.add_paragraph()
    for s in m["students"]:
        p = doc.add_paragraph(s["name"])
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_after = Pt(0)


def contents(doc):
    title(doc, "Contents", toc=False)
    p = doc.add_paragraph()
    field(p.add_run(), 'TOC \\o "1-2" \\h \\z \\u', "Open in Word and press Ctrl+A, then F9, to fill in the contents.")


def caption_list(doc, heading, caps, kind):
    title(doc, heading)
    items = [c for c in caps if c[0] == kind]
    if not items:
        doc.add_paragraph(f"There are no {kind.lower()}s in this report.")
        return
    rows = []
    for i, (k, num, text, bm) in enumerate(items, 1):
        rows.append([str(i), f"{k} {num}  {text}", (lambda par, bm=bm: field(par.add_run(), f"PAGEREF {bm} \\h", "#"))])
    fixed_layout(table_rows(doc, ["Sr. No.", "Particulars", "Page No."], rows, widths=(1.6, 11.6, 2.0)), (1.6, 11.6, 2.0))


def abbreviations(doc):
    title(doc, "List of Abbreviations and Notations")
    path = CHAP / "abbreviations.md"
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip().startswith("|") and not re.match(r"^\s*\|?\s*:?-{3,}", line):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if cells[0].lower() != "abbreviation":
                    rows.append(cells[:2])
    rows.sort(key=lambda r: r[0].lower())
    fixed_layout(table_rows(doc, ["Sr. No.", "Abbreviation", "Full form"], [[str(i), a, b] for i, (a, b) in enumerate(rows, 1)],
                            widths=(1.6, 3.8, 9.8)), (1.6, 3.8, 9.8))


# ---------- Markdown body ----------

def restart_numbering(doc):
    numbering = doc.part.numbering_part.element
    base = doc.styles["List Number"].element.pPr.numPr.numId.val
    num = numbering.add_num(numbering.num_having_numId(base).abstractNumId.val)
    num.add_lvlOverride(ilvl=0).add_startOverride(1)
    return num.numId


def use_numbering(par, num_id):
    num_pr = par._p.get_or_add_pPr().get_or_add_numPr()
    num_pr.get_or_add_ilvl().val = 0
    num_pr.get_or_add_numId().val = num_id


class Body:
    def __init__(self, doc):
        self.doc = doc
        self.bid = 100

    def next_id(self):
        self.bid += 1
        return self.bid

    def md_table(self, rows):
        cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows if not re.match(r"^\s*\|?\s*:?-{3,}", r)]
        # Full text width; each column gets a share by the average length of its text (bounded), so long text columns get room.
        ncol = len(cells[0])
        mins, weights = [], []
        for j in range(ncol):
            col = [re.sub(r"[*`]", "", row[j]) for row in cells if j < len(row)]
            longest = max((len(w) * (0.235 if i == 0 else 0.205) for i, c in enumerate(col) for w in c.split()), default=1.0)
            mins.append(longest + 0.45)  # the longest word fits on one line (cell padding included)
            weights.append(sum(len(c) for c in col) / len(col))
        spare = max(TEXT_WIDTH_CM * 0.995 - sum(mins), 0)
        widths = [m + spare * w / sum(weights) for m, w in zip(mins, weights)]
        t = table_rows(self.doc, cells[0], cells[1:], widths=widths, size=10.5)
        fixed_layout(t, widths)
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0

    def caption(self, kind, num, text):
        style = {"Figure": "Figure Caption", "Chart": "Chart Caption", "Table": "Table Caption"}[kind]
        p = self.doc.add_paragraph(style=style)
        p.add_run(f"{kind} {num}").bold = True
        p.add_run(f"  {text}")
        bookmark(p, f"cap_{kind.lower()}_{num.replace('.', '_')}", self.next_id())
        if kind == "Table":
            p.paragraph_format.keep_with_next = True
        return p

    def render(self, path: Path):
        doc = self.doc
        lines = path.read_text().splitlines()
        table, para = [], []
        num_id = [None]
        hanging = "references" in path.name

        def flush():
            if para:
                text = " ".join(s.strip() for s in para)
                tt = TABLE_TITLE.match(text)
                if tt:
                    kind, num = tt.group(1).split(" ")
                    self.caption(kind, num, tt.group(2).strip().strip("*"))
                elif text.startswith("*Source:") or text.startswith("*Note:"):
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.line_spacing = 1.0
                    add_runs(p, text, size=10)
                elif hanging:
                    p = doc.add_paragraph()  # APA reference entry: hanging indent, left aligned (long URLs justify badly)
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    p.paragraph_format.left_indent = Inches(0.5)
                    p.paragraph_format.first_line_indent = Inches(-0.5)
                    p.paragraph_format.space_after = Pt(8)
                    add_runs(p, text)
                else:
                    add_runs(doc.add_paragraph(), text)
                para.clear()

        in_code = False
        for line in lines + [""]:
            s = line.strip()
            if s.startswith("```"):  # fenced code block: one left-aligned monospace paragraph per line
                flush()
                in_code = not in_code
                continue
            if in_code:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.left_indent = Inches(0.25)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(line.rstrip() or " ")
                r.font.name = "Courier New"
                r.font.size = Pt(9)
                continue
            if s.startswith("<!--") and s != "<!-- pagebreak -->":
                continue
            if s.startswith("|"):
                flush()
                table.append(line)
                continue
            if table:
                self.md_table(table)
                table = []
                num_id[0] = None
            h = re.match(r"^(#{1,3}) (.*)", line)
            img = re.match(r"^!\[(.*)\]\((.*)\)$", s)
            eq = re.match(r"^\[\[EQ ([A-Z0-9]+\.\d+)\]\]\s*(.*)$", s)
            if s == "<!-- pagebreak -->":
                flush()
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            elif h:
                flush()
                doc.add_heading(h.group(2), level=len(h.group(1)))
            elif img:
                flush()
                fpath = (path.parent / img.group(2)).resolve()
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.line_spacing = 1.0
                if fpath.exists():
                    p.add_run().add_picture(str(fpath), width=Cm(15.0))
                else:
                    p.add_run(f"[figure to be added: {img.group(2)}]").italic = True
                c = CAPTION.match(img.group(1))
                if c:
                    self.caption(*c.groups())
                else:
                    centered(doc, img.group(1), 11, italic=True)
            elif eq:
                flush()
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                tabs = p.paragraph_format.tab_stops
                tabs.add_tab_stop(Cm(TEXT_WIDTH_CM / 2), WD_TAB_ALIGNMENT.CENTER)
                tabs.add_tab_stop(Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT)
                p.add_run("\t")
                add_runs(p, eq.group(2))
                p.add_run(f"\t({eq.group(1)})")
            elif re.match(r"^\s*- ", line):
                flush()
                add_runs(doc.add_paragraph(style="List Bullet"), s[2:])
            elif re.match(r"^\s*\d+\. ", line):
                flush()
                item = doc.add_paragraph(style="List Number")
                if num_id[0] is None:
                    num_id[0] = restart_numbering(doc)
                use_numbering(item, num_id[0])
                add_runs(item, re.sub(r"^\s*\d+\. ", "", line))
                continue
            elif not s:
                flush()
                continue
            else:
                para.append(line)
            num_id[0] = None


# ---------- main ----------

def main(argv=None) -> int:
    global CHAP
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(CAP / "Capstone_Report.docx"))
    ap.add_argument("--chapters", default=str(CHAP), help="folder of Markdown chapters (default: reports/capstone/chapters)")
    args = ap.parse_args(argv)
    CHAP = Path(args.chapters).resolve()
    m = json.loads((CAP / "meta.json").read_text())
    main_files = sorted(CHAP.glob("[0-9][0-9]_*.md"))
    front_files = [CHAP / n for n in ("executive_summary.md", "abstract.md") if (CHAP / n).exists()]
    caps = collect_captions(main_files)

    doc = Document()
    setup(doc)
    body = Body(doc)

    # Section 1: cover page, no header, footer or number (it is page i).
    cover(doc, m)
    doc.sections[0].footer.is_linked_to_previous = False

    # Section 2: preliminary pages, Roman numbers from ii.
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    set_margins(sec)
    page_numbering(sec, "lowerRoman", 2)
    footer(sec, m["footer_left"])
    certificate(doc, m)
    declaration(doc, m)
    acknowledgement(doc, m)
    if (CHAP / "executive_summary.md").exists():
        body.render(CHAP / "executive_summary.md")
    contents(doc)
    caption_list(doc, "List of Figures", caps, "Figure")
    caption_list(doc, "List of Tables", caps, "Table")
    caption_list(doc, "List of Charts", caps, "Chart")
    abbreviations(doc)
    if (CHAP / "abstract.md").exists():
        body.render(CHAP / "abstract.md")

    # Section 3: main matter, Arabic numbers from 1.
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    set_margins(sec)
    page_numbering(sec, "decimal", 1)
    footer(sec, m["footer_left"])
    for f in main_files:
        body.render(f)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    n = {k: sum(1 for c in caps if c[0] == k) for k in ("Figure", "Table", "Chart")}
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: {len(main_files)} main file(s), "
          f"{n['Figure']} figures, {n['Table']} tables, {n['Chart']} charts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
