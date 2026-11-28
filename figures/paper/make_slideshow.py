"""The plain 'one picture, one caption' deck, built two ways from slides.json:
an offline HTML page (arrow keys / click) and a .pptx. Run after the figures exist.

    .venv/bin/python figures/paper/make_slideshow.py <out_dir>
"""
import base64
import html
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "slideshow"
OUT.mkdir(parents=True, exist_ok=True)
deck = json.loads((HERE / "slides.json").read_text())

INK, INK2, BG, ACCENT = "#14213D", "#4A5568", "#FBFBF8", "#2a78d6"


IMG = HERE / "slides_img"      # 2400 px copies of out/*.png


def img_path(stem):
    return next(IMG.glob(stem + ".*"))


def b64(p):
    mime = "jpeg" if p.suffix == ".jpg" else "png"
    return f"data:image/{mime};base64," + base64.b64encode(p.read_bytes()).decode()


# ---------------- HTML ----------------
S = []
S.append(f'<section class="title"><h1>{html.escape(deck["title"])}</h1>'
         f'<p>{html.escape(deck["subtitle"])}</p></section>')
for s in deck["slides"]:
    if s.get("image"):
        S.append(f'<section><div class="fig"><img src="{b64(img_path(s["image"]))}"></div>'
                 f'<p class="cap"><b>{html.escape(s["label"])}</b> {html.escape(s["caption"])}</p></section>')
    else:
        S.append(f'<section class="plan"><p class="eyebrow">{html.escape(s["label"])}</p>'
                 f'<p class="big">{html.escape(s["caption"])}</p></section>')

CSS = f"""
html,body{{margin:0;height:100%;background:#222;font-family:Inter,Helvetica,Arial,sans-serif}}
#deck{{position:absolute;left:50%;top:50%;width:1920px;height:1080px;transform-origin:center}}
section{{display:none;position:absolute;inset:0;background:{BG};color:{INK};padding:56px 96px 56px;box-sizing:border-box}}
section.on{{display:flex;flex-direction:column;justify-content:center;gap:28px}}
.fig{{flex:1;min-height:0;display:flex;justify-content:center;align-items:center}}
.fig img{{max-width:100%;max-height:100%;object-fit:contain}}
.cap{{font-size:34px;line-height:1.3;margin:0 auto;max-width:1600px;text-align:center;color:{INK2}}}
.cap b{{color:{INK}}}
section.title{{align-items:flex-start;padding:128px 160px}}
section.title h1{{font-size:84px;font-weight:600;line-height:1.1;margin:0;max-width:1500px}}
section.title p{{font-size:36px;color:{INK2};margin:0;max-width:1400px;line-height:1.35}}
section.plan{{padding:128px 160px;align-items:flex-start}}
.eyebrow{{font-size:30px;font-weight:600;color:{ACCENT};margin:0;letter-spacing:.04em;text-transform:uppercase}}
.big{{font-size:56px;line-height:1.25;margin:0;max-width:1500px}}
.num{{position:absolute;right:40px;bottom:24px;font-size:20px;color:#999}}
@media print{{body{{background:#fff}}#deck{{position:static;transform:none!important}}
section{{display:flex!important;position:relative;page-break-after:always;width:1920px;height:1080px}}}}
@page{{size:1920px 1080px;margin:0}}
"""
JS = """
const s=[...document.querySelectorAll('section')];let i=+(location.hash.slice(1)||1)-1;
s.forEach((x,k)=>{const n=document.createElement('div');n.className='num';n.textContent=k+1;x.appendChild(n)});
function show(){s.forEach((x,k)=>x.classList.toggle('on',k===i));history.replaceState(null,'','#'+(i+1))}
function fit(){const d=document.getElementById('deck'),z=Math.min(innerWidth/1920,innerHeight/1080);
d.style.transform=`translate(-50%,-50%) scale(${z})`}
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' ','Enter'].includes(e.key))i=Math.min(i+1,s.length-1);
else if(['ArrowLeft','PageUp','Backspace'].includes(e.key))i=Math.max(i-1,0);else if(e.key==='Home')i=0;
else if(e.key==='End')i=s.length-1;else if(e.key==='f')document.documentElement.requestFullscreen();show()});
addEventListener('click',e=>{i=e.clientX>innerWidth/3?Math.min(i+1,s.length-1):Math.max(i-1,0);show()});
addEventListener('resize',fit);fit();show();
"""
page = (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(deck['title'])}</title>"
        f"<style>{CSS}</style></head><body><div id='deck'>{''.join(S)}</div><script>{JS}</script></body></html>")
(OUT / "slideshow.html").write_text(page)
print("wrote", OUT / "slideshow.html", len(S), "slides")

# ---------------- PPTX ----------------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W, H = prs.slide_width, prs.slide_height
blank = prs.slide_layouts[6]


def rgb(h):
    h = h.lstrip("#"); return RGBColor(int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16))


def bg(slide):
    f = slide.background.fill; f.solid(); f.fore_color.rgb = rgb(BG)


def text(slide, x, y, w, h, runs, size, align=None):
    tb = slide.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    if align is not None:
        p.alignment = align
    for t, bold, color in runs:
        r = p.add_run(); r.text = t; r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = rgb(color); r.font.name = "Helvetica"
    return tb


from pptx.enum.text import PP_ALIGN  # noqa: E402

s = prs.slides.add_slide(blank); bg(s)
text(s, Inches(1.1), Inches(2.3), Inches(11), Inches(2), [(deck["title"], True, INK)], 40)
text(s, Inches(1.1), Inches(4.2), Inches(11), Inches(1.5), [(deck["subtitle"], False, INK2)], 20)
for sl in deck["slides"]:
    s = prs.slides.add_slide(blank); bg(s)
    if sl.get("image"):
        p = img_path(sl["image"])
        iw, ih = Image.open(p).size
        box_w, box_h = W - Inches(0.8), H - Inches(1.75)
        z = min(box_w / iw, box_h / ih)
        w, h = int(iw * z), int(ih * z)
        s.shapes.add_picture(str(p), int((W - w) / 2), Inches(0.3) + int((box_h - h) / 2), w, h)
        text(s, Inches(0.8), H - Inches(1.35), W - Inches(1.6), Inches(1.2),
             [(sl["label"] + " ", True, INK), (sl["caption"], False, INK2)], 17, PP_ALIGN.CENTER)
    else:
        text(s, Inches(1.1), Inches(2.0), Inches(11), Inches(0.6), [(sl["label"].upper(), True, ACCENT)], 16)
        text(s, Inches(1.1), Inches(2.7), Inches(11), Inches(3.5), [(sl["caption"], False, INK)], 30)
prs.save(OUT / "slideshow.pptx")
print("wrote", OUT / "slideshow.pptx")
