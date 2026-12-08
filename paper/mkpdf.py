import markdown, pathlib, base64, re
src = pathlib.Path("PAPER.md").read_text()
body = markdown.markdown(src, extensions=["tables","fenced_code","toc","sane_lists"])
# 内嵌图片为 base64，PDF 自包含
def emb(m):
    p = pathlib.Path(m.group(1))
    if not p.exists(): return m.group(0)
    b = base64.b64encode(p.read_bytes()).decode()
    return f'src="data:image/png;base64,{b}"'
body = re.sub(r'src="([^"]+\.png)"', emb, body)
css = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
       font-size: 10.5pt; line-height: 1.5; color: #111; }
h1 { font-size: 20pt; line-height: 1.22; margin: 0 0 4pt; }
h1 + h2 { font-size: 13pt; color: #444; font-weight: 600; border: none;
          margin: 0 0 14pt; padding: 0; }
h2 { font-size: 14pt; margin: 20pt 0 7pt; border-bottom: 1px solid #ddd; padding-bottom: 3pt; }
h3 { font-size: 11.5pt; margin: 14pt 0 5pt; }
img { max-width: 100%; display: block; margin: 12pt auto 4pt; }
p { margin-bottom: 8pt; }
table { border-collapse: collapse; width: 100%; margin: 9pt 0; font-size: 9pt;
        page-break-inside: avoid; break-inside: avoid; }
tr, thead { page-break-inside: avoid; break-inside: avoid; }
thead { display: table-header-group; }
img { page-break-inside: avoid; break-inside: avoid; }
h2, h3 { page-break-after: avoid; break-after: avoid; }
th, td { border: 1px solid #ccc; padding: 4pt 6pt; text-align: left; }
th { background: #f4f4f4; }
code { background: #f4f4f4; padding: 1pt 3pt; font-size: 9pt; }
pre { background: #f6f6f6; padding: 7pt; overflow-x: auto; font-size: 8.5pt; }
blockquote { border-left: 3px solid #ddd; margin-left: 0; padding-left: 10pt; color: #555; }
hr { border: none; border-top: 1px solid #ddd; margin: 14pt 0; }
li { margin: 2.5pt 0; }
"""
html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"
pathlib.Path("/tmp/paper_render.html").write_text(html)
print("ok", len(html))
