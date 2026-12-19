import openslide, json, sys
from pathlib import Path
out=Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
rows=[]
for line in Path(sys.argv[1]).read_text().split("\n"):
    p=Path(line.strip())
    if not p.is_file(): continue
    try: s=openslide.OpenSlide(str(p))
    except Exception as e: rows.append(dict(path=str(p), error=str(e))); continue
    pr={k:v for k,v in s.properties.items() if not k.startswith("openslide.level") and k not in ("openslide.comment",)}
    rows.append(dict(path=str(p), batch=p.parent.name, slide=p.stem, assoc=list(s.associated_images.keys()), **pr))
    for k in ("label","macro","thumbnail"):
        if k in s.associated_images:
            im=s.associated_images[k].convert("RGB"); im.thumbnail((900,900))
            im.save(out/f"{p.parent.name}__{p.stem}__{k}.jpg", quality=72)
    s.close()
Path(sys.argv[3]).write_text(json.dumps(rows, indent=1))
print(len(rows))
