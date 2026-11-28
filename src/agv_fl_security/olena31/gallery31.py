"""Change 31 / figure gallery: one self-contained static page ``C31/gallery/index.html`` built from ``C31/figure_index.json``.

One card per figure: the PNG (relative link), links to the SVG, the plotted-numbers CSV and every evidence file, the caption, the fixed
selection rule, the protocol test(s) the figure illustrates and a DRAFT badge when the figure depends on partial Stage B data.  Inline CSS only
(light / dark through ``prefers-color-scheme``), no scripts, no external requests; all links are relative to ``gallery/`` and are checked.

    PYTHONPATH=src python -m agv_fl_security.olena31.gallery31 [--out-root C31] [--check]
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = Path(__file__).resolve().parents[3]
C31 = REPO / "research_artifacts" / "olena-new-benchmark" / "change31-quantile-lvc"

CSS = """
:root{color-scheme:light;--bg:#f9f9f7;--card:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e1e0d9;--accent:#2a78d6;--badge-bg:#fcfcfb;--badge-ink:#52514e}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#0d0d0d;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--line:#2c2c2a;--accent:#3987e5;--badge-bg:#1a1a19;--badge-ink:#c3c2b7}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0d0d0d;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--line:#2c2c2a;--accent:#3987e5;--badge-bg:#1a1a19;--badge-ink:#c3c2b7}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--ink2);margin:0 0 16px}
ul.nav{display:flex;flex-wrap:wrap;gap:6px 14px;margin:0 0 20px;padding:0;list-style:none}ul.nav a{color:var(--accent);text-decoration:none}ul.nav a:hover{text-decoration:underline}
.note{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:0 0 20px;color:var(--ink2)}
.note code{background:var(--bg);padding:1px 5px;border-radius:4px;font-size:13px;word-break:break-all}
article{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:0 0 24px}
article h2{font-size:17px;margin:0 0 10px;display:flex;flex-wrap:wrap;align-items:center;gap:8px}
.id{font-weight:700;color:var(--ink2)}
.badge{font-size:11px;font-weight:700;letter-spacing:.04em;border:1px solid var(--badge-ink);color:var(--badge-ink);background:var(--badge-bg);border-radius:6px;padding:1px 7px}
.final{border-color:var(--muted);color:var(--muted)}
img{max-width:100%;height:auto;display:block;border:1px solid var(--line);border-radius:8px;background:#fcfcfb}
.links{display:flex;flex-wrap:wrap;gap:6px 16px;margin:10px 0 6px;font-size:14px}.links a{color:var(--accent)}
.missing{color:var(--muted);text-decoration:line-through}
dl{margin:8px 0 0;display:grid;grid-template-columns:max-content 1fr;gap:4px 14px;font-size:14px}dt{color:var(--muted)}dd{margin:0;color:var(--ink2)}
.cap{margin:8px 0 0;color:var(--ink2)}
ul.src{margin:0;padding-left:18px}ul.src li{word-break:break-all}
@media (max-width:640px){dl{grid-template-columns:1fr}}
"""


def _link(href: str, label: str, base: Path, root: Path) -> Tuple[str, bool]:
    """(html, exists).  ``href`` is relative to the C31 root; the page lives in ``gallery/`` so it gets a ``../`` prefix."""
    target = (Path(root) / href)
    ok = target.exists()
    rel = "../" + href
    if ok:
        return f'<a href="{html.escape(rel)}">{html.escape(label)}</a>', True
    return f'<span class="missing" title="file not found">{html.escape(label)}</span>', False


def _src_item(src: str, root: Path) -> Tuple[str, bool]:
    p = Path(src)
    if src.startswith("repo:"):                           # repository file outside the C31 root (docs): shown as text, existence still checked
        return f"<li><code>{html.escape(src)}</code></li>", (REPO / src[5:]).exists()
    if p.is_absolute():
        return f"<li><code>{html.escape(src)}</code></li>", p.exists()
    if (Path(root) / src).exists():
        return f'<li><a href="../{html.escape(src)}"><code>{html.escape(src)}</code></a></li>', True
    return f'<li><span class="missing"><code>{html.escape(src)}</code></span></li>', False


def card(e: Dict[str, Any], root: Path) -> Tuple[str, List[str]]:
    miss: List[str] = []
    png, ok1 = _link(e["files"]["png"], "PNG", root, root)
    svg, ok2 = _link(e["files"]["svg"], "SVG", root, root)
    csv, ok3 = _link(e["data_csv"], f"plotted numbers (CSV, {e.get('n_data_rows', '?')} rows)", root, root)
    miss += [x for x, ok in ((e["files"]["png"], ok1), (e["files"]["svg"], ok2), (e["data_csv"], ok3)) if not ok]
    srcs = []
    for s in e.get("sources", []):
        h, ok = _src_item(s, root)
        srcs.append(h)
        if not ok:
            miss.append(s)
    badge = (f'<span class="badge" title="{html.escape(e.get("draft_reason", ""))}">DRAFT</span>' if e.get("draft") else '<span class="badge final">final data</span>')
    tests = ", ".join(html.escape(t) for t in e.get("protocol_tests", []))
    rule = html.escape(e.get("selection_rule", "") or "n/a")
    draft_row = f"<dt>draft reason</dt><dd>{html.escape(e.get('draft_reason', ''))}</dd>" if e.get("draft") else ""
    img_alt = html.escape(f"{e['id']} {e['title']}")
    h = f"""<article id="{html.escape(e['id'])}">
<h2><span class="id">{html.escape(e['id'])}</span> {html.escape(e['title'])} {badge}</h2>
<a href="../{html.escape(e['files']['png'])}"><img src="../{html.escape(e['files']['png'])}" alt="{img_alt}" loading="lazy"></a>
<div class="links">{png}{svg}{csv}</div>
<p class="cap">{html.escape(e.get('caption', ''))}</p>
<dl>
<dt>protocol test(s)</dt><dd>{tests or 'n/a'}</dd>
<dt>selection rule</dt><dd>{rule}</dd>
{draft_row}
<dt>evidence files</dt><dd><ul class="src">{''.join(srcs)}</ul></dd>
<dt>generated by</dt><dd><code>{html.escape(e.get('builder', ''))}</code> at {html.escape(e.get('generated_utc', ''))}</dd>
</dl>
</article>"""
    return h, miss


def build(out_root: Path = C31) -> Dict[str, Any]:
    out_root = Path(out_root)
    idx_path = out_root / "figure_index.json"
    idx = json.loads(idx_path.read_text())
    figs = sorted(idx["figures"], key=lambda e: e["id"])
    cards, missing = [], []
    for e in figs:
        h, m = card(e, out_root)
        cards.append(h)
        missing += [f"{e['id']}: {x}" for x in m]
    n_draft = sum(1 for e in figs if e.get("draft"))
    inp = idx.get("inputs", {})
    nav = "".join(f'<li><a href="#{html.escape(e["id"])}">{html.escape(e["id"])} {html.escape(e["title"])}{" (DRAFT)" if e.get("draft") else ""}</a></li>' for e in figs)
    note = (f"{len(figs)} figures, {n_draft} DRAFT (they depend on Stage B, which was incomplete when they were built). Stage B final: "
            f"<code>{html.escape(str(inp.get('stage_b_final')))}</code>"
            + (f" ({html.escape(str(inp.get('stage_b_note')))})" if inp.get("stage_b_note") else "")
            + f". Index generated {html.escape(str(idx.get('generated_utc', '')))}; stats dir <code>{html.escape(str(inp.get('stats_dir', '')))}</code>, collected dir "
              f"<code>{html.escape(str(inp.get('collected_dir', '')))}</code>.")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Change 31 figure gallery</title><style>{CSS}</style></head>
<body><main>
<h1>Change 31: Quantile + LVC reconstruction, figure gallery</h1>
<p class="sub">Run {html.escape(str(idx.get('run_id', '')))}. Every figure has its plotted numbers (CSV), its evidence files and the protocol test it illustrates; DRAFT figures are built on partial Stage B data and must be regenerated after the final Stage D.</p>
<div class="note">{note}</div>
<ul class="nav">{nav}</ul>
{''.join(cards)}
</main></body></html>
"""
    out = out_root / "gallery"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    return {"n_figures": len(figs), "n_draft": n_draft, "missing": missing, "path": str(out / "index.html")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Change 31 figure gallery")
    ap.add_argument("--out-root", default=str(C31))
    ap.add_argument("--check", action="store_true", help="exit 1 if any linked file is missing")
    a = ap.parse_args(argv)
    r = build(Path(a.out_root))
    print(json.dumps(r, indent=1))
    return 1 if (a.check and r["missing"]) else 0


if __name__ == "__main__":
    sys.exit(main())
