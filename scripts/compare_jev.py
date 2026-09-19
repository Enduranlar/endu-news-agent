#!/usr/bin/env python3
"""Score the agent's items with TypeSafe Jev and compare against haiku's verdicts.

Jev is a "decisions" model: it answers a question by returning a probability
distribution over criteria levels you define, plus the expected value of that
distribution as a continuous `score`. It is not a chat model — OpenRouter serves
it from /api/alpha/decisions and rejects it on /chat/completions:

    ~typesafe/jev-latest is a decisions model and cannot be used with the
    chat/completions endpoint. Use the /api/alpha/decisions endpoint instead.

WHY THIS COMPARISON IS SHAPED THE WAY IT IS

haiku already judged every item in the database: a boolean `relevant` and an
`importance` 1-5. Jev is asked the SAME question against the SAME business
context from interests.yaml, so the difference measured is the model, not the
prompt. Only rows with score_reason='model' are used — memory suppressions and
failed calls are not judgments and would measure dedup behaviour instead.

The two outputs are not the same shape, and that asymmetry is the interesting
part. haiku emits a hard boolean; Jev emits a continuous 0-2. Comparing them
needs a threshold, and the right threshold is not knowable in advance — so this
sweeps every threshold and reports the whole curve, plus the threshold-free AUC.
A high AUC with a mediocre kappa means Jev ranks items correctly and only needs
calibrating; a low AUC means it disagrees about the items themselves, which no
threshold can fix.

READ-ONLY on the agent database (opened mode=ro). Results are cached, so a
re-run costs nothing and the HTML can be regenerated freely.

Usage:
  python scripts/compare_jev.py                    # 400-item sample
  python scripts/compare_jev.py --limit 1000
  python scripts/compare_jev.py --all              # every judged item
  python scripts/compare_jev.py --out /tmp/jev.html
  python scripts/compare_jev.py --refresh          # ignore the cache

Needs OPENROUTER_API_KEY. Roughly $0.000018 and ~0.07s of wall clock per item at
the default concurrency.
"""

from __future__ import annotations

import argparse
import html as htmllib
import json
import math
import os
import random
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import settings  # noqa: E402
from src.config_loader import load_interests  # noqa: E402

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
MODEL = "~typesafe/jev-latest"

# Three levels, so the score lands on 0-2 and a threshold has somewhere to sit.
# A two-level question would collapse to a probability and lose the middle
# ground that makes the sweep below informative.
RELEVANCE_CRITERIA = [
    "Tamamen alakasız: reklam, çekiliş, genel motivasyon veya konu dışı içerik",
    "Kısmen alakalı: dayanıklılık sporlarıyla ilgili ama somut bir gelişme "
    "veya beslenme bilgisi taşımıyor",
    "Doğrudan alakalı: dayanıklılık sporları, sporcu beslenmesi, yarışlar, "
    "rakipler veya sektör hakkında somut bir gelişme",
]
IMPORTANCE_CRITERIA = [
    "Önemsiz", "Az önemli", "Orta derecede önemli", "Önemli", "Çok önemli",
]


# --- data --------------------------------------------------------------------


def load_items(db: Path, limit: int | None, seed: int) -> list[dict]:
    """haiku's judgments. Only score_reason='model' — see the module docstring."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows: list[dict] = []
    try:
        for table, key, title, body in (
            ("ig_posts", "post_id", "handle", "caption"),
            ("web_items", "item_id", "title", "text_excerpt"),
        ):
            try:
                cur = con.execute(
                    f"SELECT {key} AS k, {title} AS title, {body} AS body, url, "
                    f"relevant, importance, category, one_line "
                    f"FROM {table} WHERE score_reason='model'"
                )
            except sqlite3.OperationalError:
                continue
            for r in cur:
                text = " ".join(str(r["body"] or "").split())
                if len(text) < 40:
                    continue          # nothing to judge; would flatter both sides
                rows.append({
                    "id": f"{table}:{r['k']}",
                    "source": "ig" if table == "ig_posts" else "web",
                    "title": str(r["title"] or "")[:90],
                    "url": r["url"] or "",
                    "text": text[:1200],
                    "haiku_relevant": int(r["relevant"]),
                    "haiku_importance": int(r["importance"] or 1),
                    "haiku_category": r["category"] or "",
                    "haiku_one_line": r["one_line"] or "",
                })
    finally:
        con.close()
    rows.sort(key=lambda r: r["id"])          # deterministic before sampling
    if limit and limit < len(rows):
        # Random rather than stratified: kappa depends on the real base rate, so
        # rebalancing the sample would report an agreement the agent never sees.
        rows = random.Random(seed).sample(rows, limit)
    return rows


# --- jev ---------------------------------------------------------------------


def build_questions(context: str) -> dict:
    ctx = " ".join(context.split())
    return {
        "relevance": {
            "type": "score",
            "instructions": (
                f"İŞ BAĞLAMI: {ctx}\n\n"
                "Bu içerik, yukarıdaki iş bağlamına sahip bir haber bülteni için "
                "ne kadar alakalı?"
            ),
            "criteria": RELEVANCE_CRITERIA,
        },
        "importance": {
            "type": "score",
            "instructions": (
                f"İŞ BAĞLAMI: {ctx}\n\n"
                "Bu içerik, yukarıdaki iş bağlamındaki operatör için ne kadar önemli?"
            ),
            "criteria": IMPORTANCE_CRITERIA,
        },
    }


def score_one(client: httpx.Client, item: dict, questions: dict) -> dict:
    body = {"model": MODEL, "state": item["text"], "questions": questions}
    last = None
    for attempt in range(3):
        try:
            r = client.post(DECISIONS_URL, json=body, timeout=90)
        except httpx.HTTPError as exc:
            last = str(exc)
            time.sleep(1.5 * (2 ** attempt))
            continue
        if r.status_code == 200:
            d = r.json()
            if d.get("error"):
                return {"error": str(d["error"])[:200]}
            a = d.get("answers") or {}
            rel = a.get("relevance") or {}
            imp = a.get("importance") or {}
            return {
                "jev_relevance": float(rel.get("score", 0.0)),
                "jev_rel_conf": float(rel.get("confidence", 0.0)),
                "jev_importance": float(imp.get("score", 0.0)),
                "jev_imp_conf": float(imp.get("confidence", 0.0)),
                "cost": float((d.get("usage") or {}).get("cost") or 0.0),
                "resolved_model": d.get("model", ""),
            }
        if r.status_code in (429, 500, 502, 503, 504):
            last = f"{r.status_code}: {r.text[:120]}"
            time.sleep(1.5 * (2 ** attempt))
            continue
        return {"error": f"{r.status_code}: {r.text[:200]}"}
    return {"error": f"failed after retries: {last}"}


def score_all(items: list[dict], questions: dict, key: str,
              workers: int, cache: dict) -> tuple[list[dict], float]:
    todo = [it for it in items if it["id"] not in cache]
    print(f"  {len(items) - len(todo)} cached · {len(todo)} to score")
    spend = 0.0
    if todo:
        done = 0
        t0 = time.time()
        with httpx.Client(headers={"Authorization": f"Bearer {key}"}) as client:
            def run(it):
                return it["id"], score_one(client, it, questions)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for iid, res in pool.map(run, todo):
                    cache[iid] = res
                    spend += float(res.get("cost") or 0.0)
                    done += 1
                    if done % 50 == 0 or done == len(todo):
                        rate = done / max(time.time() - t0, 1e-6)
                        print(f"    {done}/{len(todo)}  {rate:4.1f}/s  "
                              f"${spend:.4f}", flush=True)
    merged, failed = [], 0
    for it in items:
        res = cache.get(it["id"]) or {}
        if res.get("error"):
            failed += 1
            continue
        merged.append({**it, **res})
    if failed:
        print(f"  {failed} item(s) failed and are excluded")
    return merged, spend


# --- statistics (stdlib only, per the repo's no-numpy rule) ------------------


def kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if not n:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def confusion(truth: list[int], pred: list[int]) -> dict:
    tp = sum(1 for t, p in zip(truth, pred) if t and p)
    tn = sum(1 for t, p in zip(truth, pred) if not t and not p)
    fp = sum(1 for t, p in zip(truth, pred) if not t and p)
    fn = sum(1 for t, p in zip(truth, pred) if t and not p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1,
            "accuracy": (tp + tn) / len(truth) if truth else 0.0}


def auc(scores: list[float], labels: list[int]) -> float:
    """Mann-Whitney U / rank AUC, ties averaged. Threshold-free: the chance a
    random haiku-relevant item outranks a random haiku-irrelevant one."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_pos = sum(r for r, l in zip(ranks, labels) if l)
    return (rank_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def spearman(x: list[float], y: list[float]) -> float:
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    if len(x) < 3:
        return float("nan")
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def sweep(rows: list[dict]) -> list[dict]:
    truth = [r["haiku_relevant"] for r in rows]
    out = []
    for i in range(0, 41):
        t = i * 0.05
        pred = [1 if r["jev_relevance"] >= t else 0 for r in rows]
        c = confusion(truth, pred)
        out.append({"threshold": round(t, 2), "kappa": kappa(truth, pred), **c})
    return out


def fleet_benchmark(reference: str = "haiku") -> list[tuple[str, float, int]]:
    """Cohen's kappa between `reference` and every archived fleet agent.

    Without this, Jev's kappa is a naked number. The archive holds the only
    honest yardstick: how well OTHER models agreed with haiku on the same task,
    and — from the duplicate agent — how well haiku agreed with ITSELF. A model
    cannot be expected to beat that self-agreement, so it is the ceiling, not a
    target. Returns [] when the archive is absent.
    """
    root = settings.STATE_DIR / "archive" / "fleet-2026-08" / "data" / "agents"
    if not root.is_dir():
        return []

    def verdicts(db: Path) -> dict:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        d = {}
        try:
            for t, k in (("ig_posts", "post_id"), ("web_items", "item_id")):
                try:
                    for r in con.execute(
                        f"SELECT {k},relevant FROM {t} WHERE score_reason='model'"
                    ):
                        d[(t, r[0])] = r[1]
                except sqlite3.OperationalError:
                    continue
        finally:
            con.close()
        return d

    dbs = {p.stem: p for p in sorted(root.glob("*.db"))}
    if reference not in dbs:
        return []
    ref = verdicts(dbs[reference])
    out = []
    for name, path in dbs.items():
        if name == reference:
            continue
        other = verdicts(path)
        keys = [k for k in ref if k in other]
        if len(keys) < 50:
            continue
        n = len(keys)
        po = sum(1 for k in keys if ref[k] == other[k]) / n
        pa = sum(ref[k] for k in keys) / n
        pb = sum(other[k] for k in keys) / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        if pe >= 1:
            continue
        out.append((name, (po - pe) / (1 - pe), n))
    return sorted(out, key=lambda r: -r[1])


# --- html --------------------------------------------------------------------

def _esc(s) -> str:
    return htmllib.escape(str(s), quote=True)


def render_html(rows, stats, meta) -> str:
    best = stats["best"]
    hist = stats["hist"]
    sweep_rows = stats["sweep"]
    imp = stats["importance_grid"]

    # --- score distribution: two series, haiku's verdict as identity ---
    hmax = max([v for pair in hist["bins"] for v in pair] + [1])
    bars = []
    for idx, (lo, (n_no, n_yes)) in enumerate(zip(hist["edges"], hist["bins"])):
        h_no = 100 * n_no / hmax
        h_yes = 100 * n_yes / hmax
        bars.append(f'''<div class="bingrp" style="--i:{idx}">
  <div class="bin">
    <div class="bar b-no"  style="height:{h_no:.1f}%"
         data-tip="Jev {lo:.2f}–{lo + hist['width']:.2f} · haiku: alakasız · {n_no} öğe"></div>
    <div class="bar b-yes" style="height:{h_yes:.1f}%"
         data-tip="Jev {lo:.2f}–{lo + hist['width']:.2f} · haiku: alakalı · {n_yes} öğe"></div>
  </div>
  <div class="xt">{lo:.1f}</div>
</div>''')

    # --- threshold sweep: kappa + F1, both 0-1 so one axis ---
    def poly(field):
        pts = []
        for s in sweep_rows:
            x = s["threshold"] / 2.0 * 100
            y = 100 - max(0.0, min(1.0, s[field])) * 100
            pts.append(f"{x:.2f},{y:.2f}")
        return " ".join(pts)

    bx = best["threshold"] / 2.0 * 100
    sweep_dots = "".join(
        f'<circle class="hot" cx="{s["threshold"] / 2.0 * 100:.2f}" '
        f'cy="{100 - max(0.0, min(1.0, s["kappa"])) * 100:.2f}" r="2.4" '
        f'data-tip="eşik {s["threshold"]:.2f} · κ {s["kappa"]:.3f} · '
        f'F1 {s["f1"]:.3f} · doğruluk {100 * s["accuracy"]:.0f}%"></circle>'
        for s in sweep_rows)

    # --- importance grid: sequential blue, one hue ---
    gmax = max([c for row in imp for c in row] + [1])
    cells = []
    for hi in range(5):
        for ji in range(5):
            n = imp[hi][ji]
            a = (n / gmax) ** 0.65
            cells.append(
                f'<div class="cell" style="--a:{a:.3f}" '
                f'data-tip="haiku {hi + 1} · Jev {ji + 1} · {n} öğe">'
                f'{n if n else ""}</div>')

    dis = "".join(f'''<tr>
  <td class="mono">{_esc(d['source'])}</td>
  <td>{_esc(d['title'])}<div class="sub">{_esc(d['haiku_one_line'][:110])}</div></td>
  <td class="num">{d['jev_relevance']:.2f}</td>
  <td class="num">{d['jev_rel_conf']:.2f}</td>
  <td><span class="pill {'yes' if d['haiku_relevant'] else 'no'}">
      {'alakalı' if d['haiku_relevant'] else 'alakasız'}</span></td>
  <td>{f'<a href="{_esc(d["url"])}" target="_blank" rel="noopener">aç</a>' if d['url'] else ''}</td>
</tr>''' for d in stats["disagreements"])

    # --- benchmark: where Jev's kappa sits among models that did this job ---
    bench = stats.get("bench") or []
    bench_html = ""
    if bench:
        rows_b = sorted(bench + [("Jev", stats["best"]["kappa"], meta["n"], True)],
                        key=lambda r: -r[1])
        top = max(r[1] for r in rows_b) or 1.0
        items_b = []
        for entry in rows_b:
            name, kv, nn = entry[0], entry[1], entry[2]
            me = len(entry) > 3
            ceil = name == "haiku-control"
            label = ("haiku-control (haiku'nun kendisi)" if ceil else name)
            cls = "me" if me else ("ceil" if ceil else "")
            items_b.append(
                f'<div class="bname {"me" if me else ""}">{_esc(label)}</div>'
                f'<div class="btrack" data-tip="{_esc(label)} · κ {kv:.3f} · n={nn}">'
                f'<div class="bfill {cls}" style="width:{100 * kv / top:.1f}%"></div></div>'
                f'<div class="bval {"me" if me else ""}">{kv:.3f}</div>')
        bench_html = f'''
<h2>Bu κ iyi mi? Aynı işi yapmış modellerle kıyas</h2>
<p class="note">Tek başına κ {stats["best"]["kappa"]:.3f} bir şey ifade etmez.
  Arşivdeki filo, aynı öğeler üzerinde aynı işi yapmış modellerin haiku ile
  uyumunu veriyor — ve <b>haiku-control</b> haiku'nun kendi kopyası olduğu için
  ulaşılabilir tavan o, hedef değil. Hiçbir model haiku'nun kendisiyle
  uyumundan fazlasını yakalayamaz.</p>
<div class="card">
  <div class="legend">
    <span><span class="swatch" style="background:var(--series-1)"></span>Jev</span>
    <span><span class="swatch" style="background:var(--series-2)"></span>
      haiku'nun kendi kopyası (tavan)</span>
    <span><span class="swatch" style="background:var(--line)"></span>arşivdeki LLM'ler</span>
  </div>
  <div class="bench">{"".join(items_b)}</div>
  <div class="note" style="margin-top:10px">Cohen κ, haiku ile uyum.
    Arşiv: <code>archive/fleet-2026-08/</code>, 2026-08-10 → 09-08.</div>
</div>'''
    stats = {**stats, "bench_html": bench_html}

    c = best
    cm_max = max(c["tp"], c["tn"], c["fp"], c["fn"], 1)

    def cmcell(n, label, kind):
        a = (n / cm_max) ** 0.65
        return (f'<div class="cmcell {kind}" style="--a:{a:.3f}">'
                f'<div class="cmn">{n}</div><div class="cml">{label}</div></div>')

    verdict = stats["verdict"]
    return f'''<!doctype html>
<html lang="tr" data-palette="#2a78d6,#eb6834">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jev ↔ haiku skor karşılaştırması</title>
<style>
:root {{
  color-scheme: light dark;
  --surface-1:#fcfcfb; --surface-2:#f4f3f0; --line:#e3e1dc;
  --text-primary:#0b0b0b; --text-secondary:#52514e; --text-muted:#78766f;
  --series-1:#2a78d6; --series-2:#eb6834;
  --seq:#2a78d6;
  --good:#0ca30c; --warning:#fab219; --critical:#d03b3b;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --surface-1:#1a1a19; --surface-2:#232321; --line:#383835;
    --text-primary:#ffffff; --text-secondary:#c3c2b7; --text-muted:#8f8d84;
    --series-1:#3987e5; --series-2:#d95926; --seq:#3987e5;
  }}
}}
:root[data-theme="dark"] {{
  --surface-1:#1a1a19; --surface-2:#232321; --line:#383835;
  --text-primary:#ffffff; --text-secondary:#c3c2b7; --text-muted:#8f8d84;
  --series-1:#3987e5; --series-2:#d95926; --seq:#3987e5;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:28px 20px 64px; background:var(--surface-1);
  color:var(--text-primary);
  font:14px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; }}
.wrap {{ max-width:1080px; margin:0 auto; }}
h1 {{ font-size:25px; margin:0 0 4px; letter-spacing:-.02em; }}
h2 {{ font-size:16px; margin:38px 0 4px; letter-spacing:-.01em; }}
p.sub {{ color:var(--text-secondary); margin:0 0 6px; }}
.note {{ color:var(--text-muted); font-size:12.5px; margin:2px 0 14px; max-width:74ch; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(158px,1fr));
  gap:10px; margin:20px 0 6px; }}
.tile {{ background:var(--surface-2); border:1px solid var(--line);
  border-radius:10px; padding:13px 14px; }}
.tile .k {{ font-size:11px; text-transform:uppercase; letter-spacing:.07em;
  color:var(--text-muted); }}
.tile .v {{ font-size:26px; font-weight:640; letter-spacing:-.03em; margin-top:3px;
  font-variant-numeric:tabular-nums; }}
.tile .d {{ font-size:12px; color:var(--text-secondary); margin-top:1px; }}
.card {{ background:var(--surface-2); border:1px solid var(--line);
  border-radius:12px; padding:18px 18px 12px; margin-top:10px; }}
.legend {{ display:flex; gap:16px; flex-wrap:wrap; margin:0 0 12px;
  font-size:12.5px; color:var(--text-secondary); }}
.swatch {{ width:10px; height:10px; border-radius:3px; display:inline-block;
  margin-right:6px; vertical-align:-1px; }}
/* distribution */
.chart {{ display:flex; align-items:flex-end; gap:3px; height:210px;
  padding-top:8px; }}
.bingrp {{ flex:1; display:flex; flex-direction:column; height:100%; }}
.bin {{ flex:1; display:flex; align-items:flex-end; gap:2px; }}
.bar {{ flex:1; min-height:2px; border-radius:4px 4px 0 0; transition:filter .12s; }}
.b-no {{ background:var(--series-2); }}
.b-yes {{ background:var(--series-1); }}
.bar:hover {{ filter:brightness(1.18); }}
.xt {{ text-align:center; font-size:10px; color:var(--text-muted);
  padding-top:5px; font-variant-numeric:tabular-nums; }}
/* sweep */
svg {{ width:100%; height:240px; display:block; overflow:visible; }}
.grid {{ stroke:var(--line); stroke-width:.6; }}
.axis {{ fill:var(--text-muted); font-size:3.4px; }}
.ln {{ fill:none; stroke-width:2; vector-effect:non-scaling-stroke; }}
.ln-k {{ stroke:var(--series-1); }}
.ln-f {{ stroke:var(--series-2); stroke-dasharray:4 3; }}
.best {{ stroke:var(--text-muted); stroke-width:.8; stroke-dasharray:3 3; }}
circle.hot {{ fill:var(--series-1); opacity:0; }}
circle.hot:hover {{ opacity:1; }}
/* confusion */
.cm {{ display:grid; grid-template-columns:repeat(2,1fr); gap:6px; max-width:460px; }}
.cmcell {{ border-radius:10px; padding:14px; border:1px solid var(--line);
  background:color-mix(in srgb, var(--seq) calc(var(--a)*100%), var(--surface-1)); }}
.cmcell.bad {{ background:color-mix(in srgb, var(--critical)
  calc(var(--a)*72%), var(--surface-1)); }}
.cmn {{ font-size:24px; font-weight:640; font-variant-numeric:tabular-nums; }}
.cml {{ font-size:11.5px; color:var(--text-secondary); }}
/* importance grid */
.gridwrap {{ display:grid; grid-template-columns:auto repeat(5,1fr); gap:3px;
  max-width:460px; align-items:center; }}
.cell {{ aspect-ratio:1.5; border-radius:6px; display:flex; align-items:center;
  justify-content:center; font-size:11.5px; font-variant-numeric:tabular-nums;
  color:var(--text-primary); border:1px solid var(--line);
  background:color-mix(in srgb, var(--seq) calc(var(--a)*100%), var(--surface-1)); }}
.glab {{ font-size:11px; color:var(--text-muted); text-align:center; }}
table {{ width:100%; border-collapse:collapse; margin-top:8px; font-size:13px; }}
th {{ text-align:left; font-weight:600; color:var(--text-secondary);
  border-bottom:1px solid var(--line); padding:7px 8px; font-size:12px; }}
td {{ border-bottom:1px solid var(--line); padding:8px; vertical-align:top; }}
td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
td.mono {{ font-family:ui-monospace,monospace; font-size:11.5px;
  color:var(--text-muted); }}
.sub {{ color:var(--text-muted); font-size:11.5px; margin-top:2px; }}
.pill {{ display:inline-block; padding:1px 8px; border-radius:99px; font-size:11.5px;
  border:1px solid var(--line); white-space:nowrap; }}
.pill.yes {{ color:var(--series-1); }}
.pill.no {{ color:var(--series-2); }}
.verdict {{ border-left:3px solid var(--{verdict['tone']}); padding:12px 16px;
  background:var(--surface-2); border-radius:0 10px 10px 0; margin:18px 0 4px; }}
.verdict b {{ font-size:15px; }}
[data-tip] {{ position:relative; cursor:default; }}
[data-tip]:hover::after {{ content:attr(data-tip); position:absolute; z-index:9;
  left:50%; bottom:100%; transform:translate(-50%,-6px); white-space:nowrap;
  background:var(--text-primary); color:var(--surface-1); font-size:11.5px;
  padding:5px 9px; border-radius:6px; pointer-events:none; }}
details {{ margin-top:10px; }} summary {{ cursor:pointer; color:var(--text-secondary);
  font-size:12.5px; }}
.scroll {{ overflow-x:auto; }}
.bench {{ display:grid; grid-template-columns:auto 1fr auto; gap:5px 10px;
  align-items:center; }}
.bname {{ font-size:12.5px; color:var(--text-secondary); white-space:nowrap; }}
.bname.me {{ color:var(--text-primary); font-weight:640; }}
.btrack {{ background:var(--surface-1); border:1px solid var(--line);
  border-radius:5px; height:17px; position:relative; }}
.bfill {{ height:100%; border-radius:4px; background:var(--line); }}
.bfill.me {{ background:var(--series-1); }}
.bfill.ceil {{ background:var(--series-2); }}
.bval {{ font-size:12px; font-variant-numeric:tabular-nums;
  color:var(--text-secondary); min-width:3.2em; text-align:right; }}
.bval.me {{ color:var(--text-primary); font-weight:640; }}
</style>
</head>
<body>
<div class="wrap">

<h1>Jev ↔ haiku skor karşılaştırması</h1>
<p class="sub">{meta['n']} öğe · {meta['generated']} · Jev modeli
  <code>{_esc(meta['resolved_model'])}</code></p>
<p class="note">haiku'nun veritabanındaki kararları referans alınıyor
  (yalnızca <code>score_reason='model'</code>; hafıza baskılamaları ve hatalı
  çağrılar karar sayılmaz). Jev'e aynı <code>interests.yaml</code> iş bağlamıyla
  aynı soru soruldu, dolayısıyla ölçülen fark model farkı.</p>

<div class="verdict"><b>{_esc(verdict['headline'])}</b><br>
  <span style="color:var(--text-secondary)">{_esc(verdict['detail'])}</span></div>

<div class="tiles">
  <div class="tile"><div class="k">AUC</div><div class="v">{stats['auc']:.3f}</div>
    <div class="d">eşikten bağımsız sıralama</div></div>
  <div class="tile"><div class="k">en iyi κ</div>
    <div class="v">{best['kappa']:.3f}</div>
    <div class="d">eşik {best['threshold']:.2f}</div></div>
  <div class="tile"><div class="k">doğruluk</div>
    <div class="v">{100 * best['accuracy']:.1f}%</div>
    <div class="d">P {100 * best['precision']:.0f}% · R {100 * best['recall']:.0f}%</div></div>
  <div class="tile"><div class="k">Jev maliyeti</div>
    <div class="v">${meta['jev_per_item']:.6f}</div><div class="d">öğe başına</div></div>
  <div class="tile"><div class="k">haiku maliyeti</div>
    <div class="v">${meta['haiku_per_item']:.6f}</div><div class="d">öğe başına</div></div>
  <div class="tile"><div class="k">ucuzluk</div>
    <div class="v">{meta['cheaper']:.0f}×</div>
    <div class="d">yıllık ≈ ${meta['annual_saving']:.0f} tasarruf</div></div>
</div>

<h2>Jev skorunun dağılımı, haiku'nun kararına göre</h2>
<p class="note">Tek önemli grafik bu. İki dağılım ne kadar ayrışıyorsa Jev
  haiku'nun kararını o kadar iyi yeniden üretiyor. Örtüşen bölge, hiçbir eşiğin
  çözemeyeceği gerçek anlaşmazlık.</p>
<div class="card">
  <div class="legend">
    <span><span class="swatch" style="background:var(--series-1)"></span>
      haiku: alakalı ({stats['n_pos']})</span>
    <span><span class="swatch" style="background:var(--series-2)"></span>
      haiku: alakasız ({stats['n_neg']})</span>
  </div>
  <div class="chart">{''.join(bars)}</div>
  <div class="note" style="margin-top:8px">Jev alaka skoru (0 = alakasız,
    2 = doğrudan alakalı)</div>
</div>

<h2>Eşik taraması</h2>
<p class="note">haiku ikili karar veriyor, Jev sürekli skor. Karşılaştırmak için
  bir eşik gerekiyor ve doğru eşik önceden bilinemez — bu yüzden hepsi taranıyor.
  Kesikli çizgi en iyi κ'nın yeri.</p>
<div class="card">
  <div class="legend">
    <span><span class="swatch" style="background:var(--series-1)"></span>Cohen κ</span>
    <span><span class="swatch" style="background:var(--series-2)"></span>F1</span>
  </div>
  <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-label="eşik taraması">
    <line class="grid" x1="0" y1="0" x2="100" y2="0"></line>
    <line class="grid" x1="0" y1="50" x2="100" y2="50"></line>
    <line class="grid" x1="0" y1="100" x2="100" y2="100"></line>
    <line class="best" x1="{bx:.2f}" y1="0" x2="{bx:.2f}" y2="100"></line>
    <polyline class="ln ln-f" points="{poly('f1')}"></polyline>
    <polyline class="ln ln-k" points="{poly('kappa')}"></polyline>
    {sweep_dots}
  </svg>
  <div style="display:flex;justify-content:space-between;font-size:11px;
    color:var(--text-muted);padding-top:4px">
    <span>eşik 0.0</span><span>1.0</span><span>2.0</span></div>
</div>

<h2>En iyi eşikte karışıklık matrisi</h2>
<div class="card">
  <div class="cm">
    {cmcell(c['tp'], 'ikisi de alakalı', 'ok')}
    {cmcell(c['fn'], 'haiku alakalı, Jev kaçırdı', 'bad')}
    {cmcell(c['fp'], 'Jev alakalı, haiku değil', 'bad')}
    {cmcell(c['tn'], 'ikisi de alakasız', 'ok')}
  </div>
  <div class="note" style="margin-top:10px">Kırmızı hücreler anlaşmazlık.
    Sol üstten sağ alta köşegen anlaşma.</div>
</div>

<h2>Önem derecesi (1–5)</h2>
<p class="note">Yalnızca ikisinin de alakalı saydığı {stats['imp_n']} öğe.
  Spearman ρ = <b>{stats['spearman']:.3f}</b>, ortalama mutlak fark
  <b>{stats['imp_mae']:.2f}</b> basamak. Köşegende yoğunlaşma iyi.</p>
<div class="card">
  <div class="gridwrap">
    <div></div>{''.join(f'<div class="glab">J{i + 1}</div>' for i in range(5))}
    {''.join(f'<div class="glab">h{hi + 1}</div>' + ''.join(cells[hi * 5:hi * 5 + 5]) for hi in range(5))}
  </div>
  <div class="note" style="margin-top:10px">satır = haiku önem, sütun = Jev önem</div>
</div>

{stats['bench_html']}

<h2>En büyük anlaşmazlıklar</h2>
<p class="note">Elle okunması gereken kısım: Jev'in yüksek güvenle haiku'dan
  ayrıldığı öğeler. Hangisinin haklı olduğuna istatistik karar veremez.</p>
<div class="card scroll">
  <table>
    <tr><th>kaynak</th><th>öğe</th><th>Jev</th><th>güven</th>
        <th>haiku</th><th></th></tr>
    {dis}
  </table>
</div>

<details><summary>Yöntem ve sınırlar</summary>
<div class="note">
Örneklem rastgele (seed {meta['seed']}), tabakalı değil: κ taban orana bağlı
olduğundan dengelenmiş bir örneklem ajanın hiç görmediği bir uyum oranı
raporlardı. 40 karakterden kısa metinler atıldı. Jev iki soruyu tek çağrıda
yanıtlıyor. Maliyet karşılaştırması haiku'nun kendi <code>llm_usage</code>
kayıtlarından öğe başına türetildi ve haiku'nun skorlama dışındaki işleri
(kaynak doğrulama, rapor yazımı) de içerdiğinden haiku aleyhine bir miktar
yanlıdır. AUC yüksek ama κ düşükse Jev sıralamayı doğru yapıyor, yalnızca
kalibrasyon gerekiyor; AUC de düşükse anlaşmazlık öğelerin kendisinde ve
hiçbir eşik bunu düzeltmez.
</div></details>

</div>
</body>
</html>'''


# --- main --------------------------------------------------------------------


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Compare Jev scores against haiku's.")
    ap.add_argument("--limit", type=int, default=400, help="sample size (default 400)")
    ap.add_argument("--all", action="store_true", help="score every judged item")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="jev-comparison.html")
    ap.add_argument("--cache", default=".jev-cache.json")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache")
    args = ap.parse_args(argv)

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        from dotenv import load_dotenv
        load_dotenv(settings.ROOT / ".env")
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        print("OPENROUTER_API_KEY is required (Jev is served through OpenRouter).",
              file=sys.stderr)
        return 1

    db = settings.DB_FILE
    if not db.exists():
        print(f"No database at {db}.", file=sys.stderr)
        return 1

    items = load_items(db, None if args.all else args.limit, args.seed)
    if len(items) < 20:
        print(f"Only {len(items)} judged items — too few to compare.", file=sys.stderr)
        return 1
    print(f"haiku-judged items selected: {len(items)}")

    cache_path = Path(args.cache)
    cache = {}
    if cache_path.exists() and not args.refresh:
        try:
            cache = json.loads(cache_path.read_text())
        except (OSError, json.JSONDecodeError):
            cache = {}

    questions = build_questions(load_interests().context)
    rows, spend = score_all(items, questions, key, args.workers, cache)
    cache_path.write_text(json.dumps(cache))
    if len(rows) < 20:
        print("Too few successful scores to compare.", file=sys.stderr)
        return 1

    # --- stats ---
    truth = [r["haiku_relevant"] for r in rows]
    scores = [r["jev_relevance"] for r in rows]
    sw = sweep(rows)
    best = max(sw, key=lambda s: s["kappa"])

    width = 0.1
    edges = [i * width for i in range(21)]
    bins = [[0, 0] for _ in edges]
    for r in rows:
        b = min(int(r["jev_relevance"] / width), len(edges) - 1)
        bins[b][1 if r["haiku_relevant"] else 0] += 1

    both = [r for r in rows
            if r["haiku_relevant"] and r["jev_relevance"] >= best["threshold"]]
    # Jev importance is 0-4 over five levels; haiku's is 1-5.
    imp_grid = [[0] * 5 for _ in range(5)]
    for r in both:
        hi = max(0, min(4, r["haiku_importance"] - 1))
        ji = max(0, min(4, int(round(r["jev_importance"]))))
        imp_grid[hi][ji] += 1
    imp_h = [float(r["haiku_importance"]) for r in both]
    imp_j = [r["jev_importance"] + 1 for r in both]
    imp_mae = (sum(abs(a - b) for a, b in zip(imp_h, imp_j)) / len(imp_h)
               if imp_h else float("nan"))

    # Both directions, interleaved. Ranking purely by confident distance from the
    # threshold buries one side completely: haiku-says-yes/Jev-says-0 is the
    # louder failure, so a single sorted list showed nothing else. The two error
    # types have different costs — a miss loses a story, a false positive only
    # adds noise — so the operator needs to see both.
    def loudness(r):
        return abs(r["jev_relevance"] - best["threshold"]) * r["jev_rel_conf"]

    misses = sorted((r for r in rows if r["haiku_relevant"]
                     and r["jev_relevance"] < best["threshold"]),
                    key=lambda r: -loudness(r))
    extras = sorted((r for r in rows if not r["haiku_relevant"]
                     and r["jev_relevance"] >= best["threshold"]),
                    key=lambda r: -loudness(r))
    dis = [x for pair in zip(misses[:13], extras[:13]) for x in pair]
    dis += misses[len(dis) // 2:13] if len(extras) < 13 else []
    dis += extras[len(dis) // 2:13] if len(misses) < 13 else []
    dis = dis[:26]

    a = auc(scores, truth)
    bench = fleet_benchmark("haiku")
    ceiling = next((k for n, k, _ in bench if n == "haiku-control"), None)
    peers = [(n, k) for n, k, _ in bench if n != "haiku-control"]
    beaten = [n for n, k in peers if best["kappa"] > k]

    # The verdict is framed against the archive, not against abstract kappa
    # bands: "moderate agreement" means nothing until you know that haiku only
    # agrees with ITSELF at `ceiling`, and that real LLMs on this same task
    # landed where `peers` landed.
    rank = 1 + sum(1 for _, k in peers if k > best["kappa"])
    if ceiling and best["kappa"] >= ceiling - 0.05:
        v = {"tone": "good",
             "headline": "Jev, haiku'nun kendi kopyasıyla uyumu kadar iyi.",
             "detail": "Bu pratikte tavan. Geçiş savunulabilir; eşiği sabitleyip "
                       "birkaç gün gölge modda doğrulamak yeterli."}
    elif peers and rank <= len(peers):
        worse_than = len(peers) - len(beaten)
        v = {"tone": "warning" if rank <= (len(peers) + 1) / 2 + 1 else "critical",
             "headline": (f"Jev, haiku ile uyumda {len(peers)} LLM arasında "
                          f"{rank}. sırada — {len(beaten)} modelden iyi, "
                          f"{worse_than} modelden kötü."),
             "detail": ((f"haiku'nun kendi kopyasıyla uyumu κ {ceiling:.2f}; "
                         f"Jev κ {best['kappa']:.2f}. Yani Jev haiku'nun kendisi "
                         "değil — ama hiçbir model değil. Pahalı LLM'lerle aynı "
                         "bantta ve çok daha ucuz; karar, haiku'nun kendine özgü "
                         "kararının fiyat farkına değip değmediği."
                         ) if ceiling else "Arşivdeki LLM'lerle aynı bantta.")}
    else:
        v = {"tone": "critical",
             "headline": "Jev, arşivdeki her LLM'den daha az uyumlu.",
             "detail": ("AUC düşükse anlaşmazlık öğelerin kendisinde ve hiçbir "
                        "eşik bunu düzeltmez. Kriter metinlerini gözden "
                        "geçirmeden geçiş yapmayın.")}

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    hk_cost = con.execute(
        "SELECT COALESCE(SUM(cost_usd),0) FROM llm_usage WHERE call_type='score'"
    ).fetchone()[0]
    hk_items = con.execute(
        "SELECT (SELECT COUNT(*) FROM ig_posts WHERE score_reason='model') + "
        "(SELECT COUNT(*) FROM web_items WHERE score_reason='model')"
    ).fetchone()[0]
    con.close()
    hk_per = (hk_cost / hk_items) if hk_items else 0.0
    jev_per = (sum(float(cache[r["id"]].get("cost") or 0) for r in rows) / len(rows))

    stats = {
        "auc": a, "best": best, "sweep": sw,
        "hist": {"edges": edges, "bins": bins, "width": width},
        "n_pos": sum(truth), "n_neg": len(truth) - sum(truth),
        "importance_grid": imp_grid, "imp_n": len(both),
        "spearman": spearman(imp_h, imp_j) if len(imp_h) > 2 else float("nan"),
        "imp_mae": imp_mae, "disagreements": dis, "verdict": v,
        "bench": bench,
    }
    meta = {
        "n": len(rows), "seed": args.seed,
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "resolved_model": next((cache[r["id"]].get("resolved_model")
                                for r in rows if cache[r["id"]].get("resolved_model")),
                               MODEL),
        "jev_per_item": jev_per, "haiku_per_item": hk_per,
        "cheaper": (hk_per / jev_per) if jev_per else 0.0,
        "annual_saving": max(0.0, (hk_per - jev_per)) * 70 * 365,
    }

    Path(args.out).write_text(render_html(rows, stats, meta), encoding="utf-8")
    print(f"\n  AUC {a:.3f} · best kappa {best['kappa']:.3f} at threshold "
          f"{best['threshold']:.2f} · accuracy {100 * best['accuracy']:.1f}%")
    print(f"  Jev ${jev_per:.6f}/item vs haiku ${hk_per:.6f}/item "
          f"({meta['cheaper']:.0f}x cheaper) · this run spent ${spend:.4f}")
    print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
