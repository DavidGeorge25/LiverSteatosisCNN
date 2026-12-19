"""Put the steatosis figures, legends and the software table into Dr. Wang's layout document.

    python figures/nature/fill_docx.py template.docx out.docx

Figures come from out/fig*.png, legends from legends/fig*.md. The template's own text is not changed.
"""
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

HERE = Path(__file__).resolve().parent
SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
U = Path(tempfile.mkdtemp()) / "u"
zipfile.ZipFile(SRC).extractall(U)
DOC, RELS, CT = U / "word/document.xml", U / "word/_rels/document.xml.rels", U / "[Content_Types].xml"
x, rels, ct = (p.read_text(encoding="utf-8") for p in (DOC, RELS, CT))
if 'Extension="jpg"' not in ct:
    CT.write_text(ct.replace("<Default ", '<Default Extension="jpg" ContentType="image/jpeg"/><Default ', 1), encoding="utf-8")
BLUE = "1F4E79"
_n = [9000]


def run(text, b=False, i=False, v=None, size=18, color=None):
    r = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
    r += "<w:b/><w:bCs/>" * b + "<w:i/><w:iCs/>" * i + (f'<w:color w:val="{color}"/>' if color else "")
    r += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>' + (f'<w:vertAlign w:val="{v}"/>' if v else "") + '<w:lang w:val="en-US"/>'
    return f'<w:r><w:rPr>{r}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def runs(md, **k):
    """**bold**, <sub>, <sup>; everything else as typed."""
    out, b, v = "", False, None
    for t in re.split(r"(\*\*|</?su[bp]>)", md):
        if t == "**":
            b = not b
        elif re.fullmatch(r"</?su[bp]>", t):
            v = None if t[1] == "/" else {"sub": "subscript", "sup": "superscript"}[t[1:4]]
        elif t:
            out += run(t, b=b, v=v, **k)
    return out


def para(md, before=0, after=80, keep=False, jc="both", **k):
    return (f'<w:p><w:pPr>{"<w:keepNext/>" * keep}<w:spacing w:before="{before}" w:after="{after}" w:line="240" w:lineRule="auto"/>'
            f'<w:jc w:val="{jc}"/></w:pPr>{runs(md, **k)}</w:p>')


def heading(text):
    return para(f"**{text}**", before=240, after=80, keep=True, size=24, color=BLUE)


def image(n, width_in=6.5, px=2600):
    global rels
    _n[0] += 1
    k, rid, name = _n[0], f"rIdSteatosis{_n[0]}", f"steatosis_fig{n}.jpg"
    im = Image.open(HERE / f"out/fig{n}.png").convert("RGB")
    w, h = im.size
    im.resize((px, round(px * h / w)), Image.LANCZOS).save(U / "word/media" / name, quality=93, subsampling=0, dpi=(400, 400))
    rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/></Relationships>')
    cx = int(width_in * 914400)
    cy = int(cx * h / w)
    a, pic = "http://schemas.openxmlformats.org/drawingml/2006/main", "http://schemas.openxmlformats.org/drawingml/2006/picture"
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="60" w:after="80"/><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:noProof/></w:rPr><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{k}" name="{name}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="{a}" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic xmlns:a="{a}"><a:graphicData uri="{pic}"><pic:pic xmlns:pic="{pic}"><pic:nvPicPr><pic:cNvPr id="{k}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')


def legend(n):
    text = (HERE / f"legends/fig{n}.md").read_text().strip()
    assert "@" not in text, f"legend {n} has an empty slot"
    return [para(p) for p in text.split("\n\n")]


def table(rows, widths):
    """Journal style: rules above and below the header and at the foot only."""
    line = lambda s, sz: f'<w:{s} w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
    o = ('<w:tbl><w:tblPr><w:tblW w:w="{}" w:type="dxa"/><w:tblBorders>{}{}</w:tblBorders><w:tblLayout w:type="fixed"/>'
         '<w:tblCellMar><w:left w:w="60" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>{}</w:tblGrid>').format(
        sum(widths), line("top", 8), line("bottom", 8), "".join(f'<w:gridCol w:w="{w}"/>' for w in widths))
    for i, r in enumerate(rows):
        o += "<w:tr><w:trPr><w:cantSplit/>" + "<w:tblHeader/>" * (i == 0) + "</w:trPr>"
        for w, c in zip(widths, r):
            bd = f'<w:tcBorders>{line("bottom", 4)}</w:tcBorders>' if i == 0 else ""
            o += f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{bd}</w:tcPr>{para(f"**{c}**" if i == 0 else c, before=30, after=30, jc="left", size=16)}</w:tc>'
        o += "</w:tr>"
    return o + "</w:tbl>"


FIG3_TABLE = [
    para((HERE / "legends/table1_title.md").read_text().strip(), before=240, keep=True),
    table([r.split(" | ") for r in (HERE / "legends/table1.md").read_text().strip().split("\n")], [1500, 1750, 1500, 1650, 1600, 1360]),
    para((HERE / "legends/table1_note.md").read_text().strip(), before=80),
]
FIG4_NOTE = para("**Still needed for this figure: **TN-MASH, FAT-MASH and the treatment groups (GDF15, semaglutide, resmetirom, EVT185). "
                 "The slides are already measured. I need the list of which slides belong to which group.", before=60)


SUPP = [
    heading("Steatosis, supplementary"), image("S1", 3.5, 1500), *legend("S1"), image("S2"), *legend("S2"),
    para("**Supplementary Table 1. Accuracy of every method on the test fields.** Pooled over all pixels of the fields, with 95% confidence intervals from "
         "10,000 bootstrap resamples of slides in brackets. Rows with 35 fields leave out one field that turned out to be lung. Differences are paired by slide, "
         "in percentage points for the false-negative rate (1 − I/R) and the false-discovery rate (1 − I/F), where I is the area called steatosis by both the method and the pathologist, R the pathologist's area and F the method's area. U-Net values are the mean of two training runs. Each field was scored by a U-Net or pixel classifier "
         "that had not seen its staining batch.", before=240, keep=True),
    table([(r.split(" | ") + [""] * 5)[:5] for r in (HERE / "legends/tableS1.md").read_text().strip().split("\n")], [3260, 640, 1760, 1850, 1850]),
]


def start_of(snippet):
    return x.rfind("<w:p ", 0, x.index(snippet))


FIG5_NOTE = [heading("Steatosis"),
             para("**Not started. **We have no human slides yet. Once a set with pathologist steatosis grades is in hand, the final U-Net can be run on it "
                  "as it is, and the agreement analysis of Figure 3 repeated on those slides. The model has only been tested on mouse liver, so this needs "
                  "its own held-out check before any human result is reported.", before=60)]

anchors = [start_of("The results of pseudo-labeling"), x.index('<w:p w14:paraId="7607BE45"'), start_of("Test in different experiments"),
           start_of("Extended to human liver"), x.index('<w:p w14:paraId="72143060"'), x.rindex("<w:sectPr")]
assert anchors == sorted(anchors)
blocks = [[heading("Steatosis model"), image(1), *legend(1)], [heading("Steatosis"), image(2), *legend(2)],
          [heading("Steatosis"), image(3), *legend(3), *FIG3_TABLE], [heading("Steatosis"), image(4), *legend(4), FIG4_NOTE],
          FIG5_NOTE, [heading("Steatosis"), image(6), *legend(6), *SUPP]]
for pos, content in sorted(zip(anchors, blocks), key=lambda t: -t[0]):
    x = x[:pos] + "".join(content) + x[pos:]
DOC.write_text(x, encoding="utf-8")
RELS.write_text(rels, encoding="utf-8")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.unlink(missing_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(U.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(U).as_posix())
print("wrote", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
