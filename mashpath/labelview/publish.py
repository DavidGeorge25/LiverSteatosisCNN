"""Turn an exported gallery into a single self-contained page for sharing.

The gallery `export.py` writes is served, not opened: `index.html` pulls its
manifest with `fetch('tiles.json')`, which a browser refuses to do from a
`file://` URL and which some hosted sandboxes refuse from anywhere. The tiles
themselves are ordinary relative `<img>` requests and travel fine; only the
manifest fetch is the problem.

So this inlines the manifest into the page as a literal and leaves everything
else -- markup, styles, behaviour -- byte-identical to `static/index.html`.
Sharing the gallery must not mean maintaining a second copy of the viewer that
can drift from the one in use.

    .venv/bin/python -m mashpath.labelview.publish \
        --gallery share/labelview --out share/labelview_page.html

The result still needs the `tiles/` directory alongside it; it is one page, not
one file. `--head` drops the `<meta>`/`<link>` tags for hosts that supply their
own document head and reject a nested one.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

STATIC = Path(__file__).parent / "static"

#: The exact call the viewer uses to load its manifest, and what replaces it.
#: Matched as a literal rather than by regex: if `index.html` is refactored and
#: this string stops appearing, the build must fail loudly rather than quietly
#: publish a page whose data never loads.
_FETCH = "fetch('tiles.json').then(r => r.json()).then(d => {"
_TAIL = "});\n</script>\n"
_TAIL_NEW = "})(MANIFEST);\n</script>\n"

#: Head-only tags, dropped under `--head none` because the host wraps the page
#: in its own `<head>`. `<title>` is kept either way -- hosts read it for the
#: tab and the gallery card.
_HEAD_TAGS = (
    '<meta charset="utf-8">\n',
    '<meta name="viewport" content="width=device-width, initial-scale=1">\n',
    '<link rel="icon" href="data:,">\n',
)


def _assets(gallery: Path) -> dict[str, str]:
    """Every tile image as a data URI, keyed by the path the viewer asks for.

    Base64 costs a third in size, which is the price of the page being one
    file. At gallery scale (30 tiles, ~3.5 MB of JPEG and PNG) that lands near
    5 MB -- large for a web page, unremarkable for something a collaborator
    opens once and can keep working offline.
    """
    out = {}
    for f in sorted((gallery / "tiles").iterdir()):
        if f.suffix not in (".jpg", ".png"):
            continue
        mime = "image/jpeg" if f.suffix == ".jpg" else "image/png"
        b64 = base64.b64encode(f.read_bytes()).decode("ascii")
        out[f"tiles/{f.name}"] = f"data:{mime};base64,{b64}"
    if not out:
        raise RuntimeError(f"{gallery}/tiles is empty -- run export.py first")
    return out


def build(gallery: Path, head: str = "keep", inline_tiles: bool = False) -> str:
    html = (STATIC / "index.html").read_text()
    manifest = json.loads((gallery / "tiles.json").read_text())

    if _FETCH not in html:
        raise RuntimeError(
            "static/index.html no longer contains the manifest fetch this "
            "script rewrites; update _FETCH before publishing")
    if not html.endswith(_TAIL):
        raise RuntimeError("static/index.html does not end with the fetch "
                           "callback; update _TAIL before publishing")

    # `</script>` inside a JSON string would close the block early. Nothing in
    # a manifest should contain one, but a slide named by a human eventually
    # contains anything, and the failure would be a blank page.
    data = json.dumps(manifest, separators=(",", ":")).replace("</", "<\\/")

    # `window.ASSETS` must exist before `render()` runs, and the viewer's
    # `ASSET()` falls back to the plain path when it does not -- so a page
    # built without `--inline-tiles` is byte-for-byte the served behaviour.
    assets = ""
    if inline_tiles:
        blob = json.dumps(_assets(gallery), separators=(",", ":"))
        assets = f"window.ASSETS = {blob};\n"

    html = html.replace(
        _FETCH,
        f"{assets}const MANIFEST = {data};\n"
        "// Inlined by mashpath.labelview.publish -- see that module for why.\n"
        "(d => {",
        1)
    html = html[: -len(_TAIL)] + _TAIL_NEW

    if head == "none":
        for tag in _HEAD_TAGS:
            html = html.replace(tag, "", 1)
    return html


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gallery", required=True,
                   help="directory export.py wrote (holds tiles.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--head", choices=("keep", "none"), default="keep",
                   help="'none' drops meta/link tags for hosts that supply "
                        "their own document head")
    p.add_argument("--inline-tiles", action="store_true",
                   help="embed every tile image as a data URI, producing one "
                        "file that needs nothing alongside it")
    a = p.parse_args(argv)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(Path(a.gallery), a.head, a.inline_tiles))
    mb = out.stat().st_size / 1024 / 1024
    print(f"{out}  ({mb:.1f} MB)  " + ("self-contained" if a.inline_tiles
                                       else f"— needs {a.gallery}/tiles/"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
