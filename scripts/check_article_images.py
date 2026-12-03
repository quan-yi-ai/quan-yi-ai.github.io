#!/usr/bin/env python3
"""Check article image files, original checksums, SVG structure and zoom wrappers."""
import argparse, hashlib, json, re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

class ArticleImages(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.images = []
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "img":
            self.images.append((a, any(t == "button" and "asb-zoom-trigger" in c.split() for t,c in self.stack)))
        if tag not in {"img","br","hr","input","meta","link","source","wbr","area","base","embed","param","track","col"}:
            self.stack.append((tag, a.get("class","")))
    def handle_endtag(self, tag):
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

def check(root):
    public = root / "docs/public"
    originals = json.loads((public/"images/figures/checksums.json").read_text())["images"]
    preserved_paths = {item["path"] for item in originals}
    findings = []
    images = {}
    pages = {}
    for page in sorted((root / "docs/posts").glob("*.md")):
        body = page.read_text(encoding="utf-8")
        prose = re.sub(r"(?ms)^ *(`{3,}|~{3,})[^\n]*\n.*?^ *\1[ \t]*$", "", body)
        for href in re.findall(r'(?:\bhref="|\]\()([^"\s)]+)', prose):
            target = urlsplit(href)
            if target.scheme or target.netloc or not target.path:
                continue
            link_path = unquote(target.path)
            if link_path.startswith("/") or not (page.parent / link_path).is_file():
                findings.append(f"{page}: Markdown preview link cannot resolve: {href}")
        parser = ArticleImages()
        parser.feed(body)
        if not parser.images:
            continue
        pages[page.stem] = []
        for a, zoom in parser.images:
            src = a.get("src","")
            if not a.get("alt","").strip(): findings.append(f"{page}: missing alt: {src}")
            if not zoom: findings.append(f"{page}: missing zoom button: {src}")
            if not all(a.get(k, "").isdigit() and int(a[k]) > 0 for k in ("width", "height")):
                findings.append(f"{page}: missing intrinsic dimensions: {src}")
            if urlsplit(src).scheme:
                findings.append(f"{page}: remote image dependency: {src}")
                continue
            source_path = unquote(urlsplit(src).path)
            path = (page.parent / source_path).resolve()
            if not source_path.startswith("../public/") or not path.is_relative_to(public.resolve()):
                findings.append(f"{page}: image must resolve from the Markdown file: {src}")
                continue
            published_src = "/" + path.relative_to(public.resolve()).as_posix()
            if not path.is_file():
                findings.append(f"{page}: missing file: {src}")
                continue
            data = path.read_bytes()
            pages[page.stem].append(published_src)
            images[published_src] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            if path.suffix.lower() == ".svg":
                try:
                    svg = ET.fromstring(data)
                    if svg.tag != "{http://www.w3.org/2000/svg}svg": raise ValueError("not SVG")
                    if not svg.get("viewBox"): raise ValueError("missing viewBox")
                    if any(e.tag.rsplit("}",1)[-1] in {"image","script","foreignObject"} for e in svg.iter()):
                        raise ValueError("embedded raster or executable content")
                    if not svg.findtext("{http://www.w3.org/2000/svg}title") and published_src not in preserved_paths:
                        raise ValueError("missing title")
                except (ET.ParseError, ValueError) as exc:
                    findings.append(f"{path}: {exc}")
        # Markdown image references must also resolve.
        for src in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body):
            findings.append(f"{page}: image outside accessible figure wrapper: {src}")
    for im in originals:
        path = public / im["path"].lstrip("/")
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != im["sha256"]:
            findings.append(f"original checksum mismatch: {im['path']}")
        if im["path"] not in images: findings.append(f"unreferenced original: {im['path']}")
    return {"ok":not findings,"pages":pages,"images":images,"originals":len(originals),"errors":findings}

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("."))
    ap.add_argument("--output",type=Path)
    ap.add_argument("--live",action="store_true",help="Verify the deployed bytes of every article image")
    args=ap.parse_args()
    result=check(args.root)
    if args.live:
        import concurrent.futures, urllib.request, time
        def fetch(item):
            src, expected=item
            req=urllib.request.Request("https://quan-yi-ai.github.io"+src+"?assets="+str(time.time_ns()),
                headers={"User-Agent":"Article-Image-Check"})
            with urllib.request.urlopen(req,timeout=40) as response:
                digest=hashlib.sha256(response.read()).hexdigest()
                if digest != expected["sha256"]: raise ValueError("deployed checksum mismatch")
                return src
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures={pool.submit(fetch,item):item[0] for item in result["images"].items()}
            result["live_images"]=[]
            for f in concurrent.futures.as_completed(futures):
                try: result["live_images"].append(f.result())
                except Exception as exc: result["errors"].append(f"{futures[f]}: {type(exc).__name__}: {exc}")
        result["ok"]=not result["errors"]
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"ok":result["ok"],"pages":len(result["pages"]),"images":len(result["images"]),
          "originals":result["originals"],"live_images":len(result.get("live_images",[])),"errors":result["errors"]},ensure_ascii=False))
    raise SystemExit(0 if result["ok"] else 1)
