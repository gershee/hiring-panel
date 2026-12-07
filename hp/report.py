"""Aggregate a run into tables + LLM-clustered themes, and render REPORT_<label>.md / reports/COMPARE_<a>_vs_<b>.md."""
from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from .config import BULK_MODEL, JDS_DIR, PERSONAS, ROLES, ROOT, RUNS_DIR, SOURCES
from .judge import read_jsonl
from .llm import Gemini
from .stats import fmt_rate, fmt_score, summarize, wilson

THEME_TOP = 12
_MD_ESCAPE_RE = re.compile(r"([\\`*_~|\[\]()!#])")


def escape_md(text: str) -> str:
    """Escape Markdown and HTML control characters and collapse newlines for safe report rendering."""
    s = re.sub(r"[\r\n\t]+", " ", str(text)).strip()
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _MD_ESCAPE_RE.sub(r"\\\1", s)


# --- loading --------------------------------------------------------------
def jid(r: dict) -> str:
    return f"{r['role']}|{r['persona']}|{r['source']}|{r['trial']}"


def load_run(label: str) -> dict:
    d = RUNS_DIR / label
    if not (d / "manifest.json").exists():
        raise SystemExit(f"no run named {label!r} (looked in {d})")
    recs = read_jsonl(d / "judgments.jsonl")
    best: dict[str, dict] = {}  # latest valid record per cell id (resume-safe)
    for r in recs:
        if r.get("judgment"):
            best[jid(r)] = r
    errors = [r for r in recs if not r.get("judgment") and jid(r) not in best]
    cc = {jid(r): r for r in read_jsonl(d / "crosscheck.jsonl") if r.get("judgment")}
    ctl = {jid(r): r for r in read_jsonl(d / "controls.jsonl") if r.get("judgment")}
    return {"label": label, "dir": d, "manifest": json.loads((d / "manifest.json").read_text()),
            "valid": list(best.values()), "errors": errors, "crosscheck": list(cc.values()), "controls": list(ctl.values())}


def select(rows, **kw):
    return [r["judgment"] for r in rows if all(r[k] == v for k, v in kw.items())]


# --- theme clustering (LLM, temperature 0, cached) -------------------------
KIND_HELP = {
    "red_flags": ("red flags / gaps screeners noted about a candidate for a job",
                  "Themes name the underlying concern (e.g. 'No public proof of shipped LLM systems'). Keep themes specific; "
                  "do not use catch-all themes."),
    "fixes": ("concrete fixes screeners suggested for a candidate's document (resume / website / LinkedIn)",
              "Themes name a specific ACTION (e.g. 'Add a public case study of the agent system with architecture and metrics'). "
              "Items are tagged with the document they refer to; do not merge fixes that would be applied to different documents "
              "unless the action is identical. Keep themes specific; no catch-all themes."),
    "identity": ("one-line descriptions of who a screener thinks a candidate is",
                 "Themes are distinct identities/archetypes (e.g. 'Solo indie product builder, not an AI engineer'). Keep them distinct."),
}

STAGE1_SCHEMA = {"type": "OBJECT", "properties": {"themes": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "id": {"type": "STRING"}, "label": {"type": "STRING"}, "definition": {"type": "STRING"}},
    "required": ["id", "label", "definition"]}}}, "required": ["themes"]}
STAGE2_SCHEMA = {"type": "OBJECT", "properties": {"assignments": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "i": {"type": "INTEGER"}, "theme_id": {"type": "STRING"}}, "required": ["i", "theme_id"]}}}, "required": ["assignments"]}


def _line(n: int, it: dict, with_source: bool) -> str:
    return f"{n}. {'[' + it['source'] + '] ' if with_source else ''}{it['text']}"


def cluster_items(client: Gemini, kind: str, items: list[dict], max_themes: int = 16) -> dict:
    """items: [{'jid','source','text',...}]. Two-stage coding: build a codebook, then assign every item to one theme."""
    desc, rules = KIND_HELP[kind]
    with_source = kind == "fixes"
    sys1 = ("You are a careful qualitative-coding assistant. You build a theme codebook from short free-text items. "
            "Be faithful to the data; do not invent themes not supported by several items.")
    usr1 = (f"Below are {len(items)} {desc}. Create a codebook of at most {max_themes} themes that together cover the items. "
            f"{rules}\nEach theme: id (T1, T2, ...), a short label (<= 12 words), and a one-sentence definition.\n\nITEMS\n"
            + "\n".join(_line(n, it, with_source) for n, it in enumerate(items)))
    themes = client.generate_obj(sys1, usr1, STAGE1_SCHEMA, 0.0, seed=1)["themes"]
    ids = {t["id"] for t in themes}
    book = "\n".join(f"{t['id']}: {t['label']}. {t['definition']}" for t in themes)
    assign = ["Other"] * len(items)
    batch = 70

    def run_batch(start):
        chunk = items[start:start + batch]
        usr2 = (f"Codebook:\n{book}\n\nAssign each numbered item to the single best-matching theme id from the codebook "
                f"(only ids from the codebook; if none fits, use the closest). Return one assignment per item, using the "
                f"item numbers shown.\n\nITEMS\n" + "\n".join(_line(start + n, it, with_source) for n, it in enumerate(chunk)))
        sys2 = "You are a careful qualitative-coding assistant. Assign items to themes strictly by meaning."
        return client.generate_obj(sys2, usr2, STAGE2_SCHEMA, 0.0, seed=2, thinking_level="low")["assignments"]

    with ThreadPoolExecutor(max_workers=4) as ex:
        for out in ex.map(run_batch, range(0, len(items), batch)):
            for a in out:
                if isinstance(a.get("i"), int) and 0 <= a["i"] < len(items) and a.get("theme_id") in ids:
                    assign[a["i"]] = a["theme_id"]
    return {"themes": themes, "assign": assign}


def collect_items(valid: list[dict], kind: str) -> list[dict]:
    items = []
    for r in sorted(valid, key=jid):
        j = r["judgment"]
        texts = ([j["what_i_think_this_person_is"]] if kind == "identity"
                 else j["red_flags"] if kind == "red_flags" else j["fixes_to_flip"])
        for t in texts:
            items.append({"jid": jid(r), "source": r["source"], "role": r["role"], "persona": r["persona"], "text": t})
    return items


def get_clusters(run: dict, recluster: bool = False) -> dict:
    path = run["dir"] / "clusters.json"
    n_valid = len(run["valid"])
    if path.exists() and not recluster:
        cached = json.loads(path.read_text())
        if cached.get("n_valid") == n_valid:
            return cached
    client = Gemini(BULK_MODEL)
    out = {"n_valid": n_valid, "model": BULK_MODEL, "temperature": 0.0, "kinds": {}}
    for kind in ("red_flags", "fixes", "identity"):
        items = collect_items(run["valid"], kind)
        out["kinds"][kind] = {"items": items, **cluster_items(client, kind, items)}
        print(f"  clustered {kind}: {len(items)} items -> {len(out['kinds'][kind]['themes'])} themes")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


def rank_themes(block: dict, n_valid: int) -> list[dict]:
    """Rank themes by number of DISTINCT judgments raising them."""
    labels = {t["id"]: t for t in block["themes"]}
    labels["Other"] = {"label": "Other / uncategorised", "definition": ""}
    acc: dict[str, dict] = {}
    for it, tid in zip(block["items"], block["assign"]):
        d = acc.setdefault(tid, {"judges": set(), "by_source": defaultdict(set), "examples": Counter()})
        d["judges"].add(it["jid"])
        d["by_source"][it["source"]].add(it["jid"])
        d["examples"][it["text"]] += 1
    rows = [{"id": tid, "label": labels[tid]["label"], "definition": labels[tid].get("definition", ""),
             "n": len(d["judges"]), "share": len(d["judges"]) / n_valid if n_valid else 0,
             "by_source": {s: len(d["by_source"].get(s, ())) for s in SOURCES},
             "example": d["examples"].most_common(1)[0][0]} for tid, d in acc.items()]
    rows.sort(key=lambda r: (-r["n"], r["label"]))
    return rows


# --- tables ---------------------------------------------------------------
def role_source_table(valid) -> list[str]:
    lines = ["| Role | Source | n | Advance rate [95% Wilson CI] | Mean score [95% bootstrap CI] |", "|---|---|---|---|---|"]
    for role in ROLES:
        for source in list(SOURCES) + ["ALL"]:
            js = select(valid, role=role) if source == "ALL" else select(valid, role=role, source=source)
            s = summarize(js)
            lines.append(f"| {ROLES[role]['label']} | {'**all sources**' if source == 'ALL' else source} | {s['n']} | {fmt_rate(s)} | {fmt_score(s)} |")
    for source in SOURCES:
        s = summarize(select(valid, source=source))
        lines.append(f"| **both roles** | {source} | {s['n']} | {fmt_rate(s)} | {fmt_score(s)} |")
    s = summarize([r["judgment"] for r in valid])
    lines.append(f"| **both roles** | **all sources** | {s['n']} | {fmt_rate(s)} | {fmt_score(s)} |")
    return lines


def cell_table(valid) -> list[str]:
    lines = ["| Role | Persona | Source | n | Advance | Mean score | SD |", "|---|---|---|---|---|---|---|"]
    for role, persona, source in product(ROLES, PERSONAS, SOURCES):
        s = summarize(select(valid, role=role, persona=persona, source=source))
        if s["n"]:
            lines.append(f"| {role} | {persona} | {source} | {s['n']} | {s['advance_k']}/{s['n']} | {s['mean_score']:.1f} | {s['sd_score']:.1f} |")
    return lines


def persona_table(valid) -> list[str]:
    lines = ["| Persona | n | Advance rate [95% CI] | Mean score [95% CI] |", "|---|---|---|---|"]
    for persona in PERSONAS:
        s = summarize(select(valid, persona=persona))
        lines.append(f"| {PERSONAS[persona]['label']} | {s['n']} | {fmt_rate(s)} | {fmt_score(s)} |")
    return lines


def crosscheck_table(valid, cc) -> list[str]:
    lines = ["| Role | Source | bulk model: advance, mean score | strict model: advance, mean score (n=3) |", "|---|---|---|---|"]
    for role, source in product(ROLES, SOURCES):
        a, b = summarize(select(valid, role=role, source=source)), summarize(select(cc, role=role, source=source))
        if b["n"]:
            lines.append(f"| {ROLES[role]['label']} | {source} | {a['advance_k']}/{a['n']} ({a['advance_rate']*100:.0f}%), {a['mean_score']:.1f} | "
                         f"{b['advance_k']}/{b['n']}, {b['mean_score']:.1f} |")
    a, b = summarize([r["judgment"] for r in valid]), summarize([r["judgment"] for r in cc])
    if b["n"]:
        lines.append(f"| **all** | **all** | {a['advance_k']}/{a['n']} ({a['advance_rate']*100:.0f}%), {a['mean_score']:.1f} | "
                     f"{b['advance_k']}/{b['n']} ({b['advance_rate']*100:.0f}%), {b['mean_score']:.1f} |")
    return lines


def controls_table(ctl) -> list[str]:
    lines = ["| Role | Control (synthetic resume) | n | Advance rate [95% CI] | Mean score [95% CI] |", "|---|---|---|---|---|"]
    for role, c in product(ROLES, ("control_strong", "control_weak")):
        s = summarize(select(ctl, role=role, source=c))
        if s["n"]:
            lines.append(f"| {ROLES[role]['label']} | {c.replace('control_', '')} | {s['n']} | {fmt_rate(s)} | {fmt_score(s)} |")
    return lines


def quality_stats(run: dict) -> dict:
    valid = run["valid"]
    incons = sum(1 for r in valid if (r["judgment"]["advance"] == "yes" and r["judgment"]["score"] <= 4)
                 or (r["judgment"]["advance"] == "no" and r["judgment"]["score"] >= 8))
    mixed = cells = 0
    for role, persona, source in product(ROLES, PERSONAS, SOURCES):
        js = select(valid, role=role, persona=persona, source=source)
        if js:
            cells += 1
            mixed += len({j["advance"] for j in js}) > 1
    return {"valid": len(valid), "errors": len(run["errors"]), "advance_vs_score_inconsistent": incons,
            "cells_with_mixed_decisions": mixed, "cells": cells}


def _theme_table(rows, top) -> list[str]:
    lines = ["| # | Theme | Judges | Share | resume | website | linkedin |", "|---|---|---|---|---|---|---|"]
    for k, r in enumerate([x for x in rows if x["id"] != "Other"][:top], 1):
        bs = r["by_source"]
        lines.append(f"| {k} | {escape_md(r['label'])} | {r['n']} | {r['share']*100:.0f}% | {bs['resume']} | {bs['website']} | {bs['linkedin']} |")
    return lines


# --- report ---------------------------------------------------------------
def write_report(label: str, recluster: bool = False) -> Path:
    run = load_run(label)
    valid, m = run["valid"], run["manifest"]
    clusters = get_clusters(run, recluster)
    n = len(valid)
    rf, fx, idn = (rank_themes(clusters["kinds"][k], n) for k in ("red_flags", "fixes", "identity"))
    q, tot = quality_stats(run), m.get("totals", {})
    cl_calls_note = "the ~15 small theme-coding calls are not included in the cost"
    jd_meta = {r: json.loads((JDS_DIR / cfg["jd_file"].replace(".txt", ".meta.json")).read_text()) for r, cfg in ROLES.items()}

    L = [f"# Hiring Panel report: `{label}`", "",
         f"Run: {m.get('started', '?')} to {m.get('finished', '?')} · panel v{m.get('panel_version')} · git `{m.get('git_commit')}`  ",
         f"Bulk model `{m['model']}` at temperature {m['temperature']}, {m['trials']} trials per cell · strict cross-check `{m.get('crosscheck_model')}` (1 trial per cell)  ",
         f"Inputs: `inputs/{m['input_snapshot']}` · LinkedIn completeness: **{m.get('input_completeness', {}).get('linkedin', 'full')}**  ",
         f"Judge calls: {tot.get('calls')} ({tot.get('valid')} valid) · tokens in/out/thinking {tot.get('prompt_tokens')}/{tot.get('output_tokens')}/{tot.get('thought_tokens')} · est. cost **${tot.get('cost_usd')}** ({cl_calls_note})",
         "", "Roles judged (real postings fetched 2026-12-03):"]
    for r, cfg in ROLES.items():
        L.append(f"- **{cfg['label']}**: {jd_meta[r]['title']}, {jd_meta[r]['company']} ({jd_meta[r]['location']}). {jd_meta[r]['url']}")
    L += ["", "## 1. Headline: role x source", "",
          "Each judge sees ONE source plus the JD. n = 3 personas x 5 trials = 15 per role x source. "
          "Advance-rate CI: Wilson 95%. Mean-score CI: percentile bootstrap 95% (4000 resamples).", ""]
    L += role_source_table(valid)
    L += ["", "### By persona (pooled over roles and sources)", ""] + persona_table(valid)
    L += ["", "### Every cell (role x persona x source, 5 trials each)", ""] + cell_table(valid)
    if run["crosscheck"]:
        L += ["", f"## 2. Strict cross-check (`{m.get('crosscheck_model')}`, one trial per cell)", ""] + crosscheck_table(valid, run["crosscheck"])
        L += ["", "Tiny n (3 per row): a sanity check on direction, not an estimate."]
    if run["controls"]:
        L += ["", "### Calibration controls (can the panel say yes at all?)", "",
              "Synthetic resumes in `controls/` run through the same panel (3 trials per role x persona). A usable judge should "
              "advance the strong one and reject the weak one; if not, the panel's floor/ceiling is the problem, not the candidate.", ""]
        L += controls_table(run["controls"])
    L += ["", f"## 3. Most common red flags ({n} judgments; each judgment counted once per theme)", ""] + _theme_table(rf, THEME_TOP)
    L += ["", "Most-repeated wording per theme:", ""]
    L += [f"- **{escape_md(r['label'])}**: \"{escape_md(r['example'])}\"" for r in [x for x in rf if x["id"] != "Other"][:6]]
    L += ["", '## 4. Consensus "what they think he is"', ""] + _theme_table(idn, 8)
    L += ["", "Verbatim:", ""] + [f"- ({r['n']}/{n}) \"{escape_md(r['example'])}\"" for r in [x for x in idn if x["id"] != "Other"][:5]]
    L += ["", "## 5. Top 10 fixes, ranked by number of judges who raised them", ""] + _theme_table(fx, 10)
    L += ["", "What each fix means (definition from the coding pass, plus a verbatim example):", ""]
    for i, r in enumerate([x for x in fx if x["id"] != "Other"][:10], 1):
        L.append(f"{i}. **{escape_md(r['label'])}** ({r['n']}/{n}). {escape_md(r['definition'])} e.g. \"{escape_md(r['example'])}\"")
    L += ["", "## 6. Method, reliability, caveats", "",
          f"- Valid judgments: {q['valid']} · failed after retries: {q['errors']} · advance/score disagreements (yes with score<=4, or no with score>=8): {q['advance_vs_score_inconsistent']} · "
          f"cells whose 5 trials disagreed on advance: {q['cells_with_mixed_decisions']}/{q['cells']}.",
          "- Trials are repeated samples from one judge model at temperature 0.7, so the CIs measure judge sampling noise only. They do NOT cover persona-prompt wording, JD choice or model choice. Differences smaller than the CI half-widths are noise.",
          "- Observations are not independent (same document and JD judged repeatedly), so pooled-row intervals are optimistic.",
          "- Theme counts come from an LLM coding pass (temperature 0, cached in `runs/<label>/clusters.json`); a judgment counts once per theme. Raw items are in that file and in `judgments.jsonl` for audit.",
          "- The LinkedIn source is a partial public view (see manifest). Missing content there is not proof the live profile lacks it.",
          f"- Prompt template hash `{m.get('prompt_template_sha256')}`; input and JD hashes are in `runs/{label}/manifest.json`.",
          "- Each judge sees one source only, so a resume-only 'no' does not imply a combined-footprint 'no'. The panel measures each artifact's standalone screening strength.", ""]
    path = ROOT / f"REPORT_{label}.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


# --- compare --------------------------------------------------------------
def newcombe_diff(k1, n1, k2, n2):
    """Newcombe-Wilson 95% CI for p1 - p2 (method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def boot_diff(a, b, iters=4000, seed=11):
    rng = random.Random(seed)
    ds = sorted(mean(rng.choices(a, k=len(a))) - mean(rng.choices(b, k=len(b))) for _ in range(iters))
    return mean(a) - mean(b), ds[int(0.025 * iters)], ds[int(0.975 * iters) - 1]


def _arrow(lo, hi):
    return "↑" if lo > 0 else "↓" if hi < 0 else "·"


def _row(base_js, new_js):
    sb, sn = summarize(base_js), summarize(new_js)
    if not sb["n"] or not sn["n"]:
        return None
    d, lo, hi = newcombe_diff(sn["advance_k"], sn["n"], sb["advance_k"], sb["n"])
    ds, slo, shi = boot_diff([j["score"] for j in new_js], [j["score"] for j in base_js])
    return (f"{sb['advance_rate']*100:.0f}% → {sn['advance_rate']*100:.0f}% ({d*100:+.0f}pp [{lo*100:+.0f},{hi*100:+.0f}]) {_arrow(lo, hi)}",
            f"{sb['mean_score']:.1f} → {sn['mean_score']:.1f} ({ds:+.1f} [{slo:+.1f},{shi:+.1f}]) {_arrow(slo, shi)}")


def write_compare(base: str, other: str) -> Path:
    A, B = load_run(base), load_run(other)
    ma, mb = A["manifest"], B["manifest"]
    L = [f"# Hiring Panel compare: `{base}` → `{other}`", "",
         "↑ / ↓ = the 95% interval of the difference excludes zero (advance rate: Newcombe-Wilson; score: bootstrap). · = within noise.", ""]
    changed = [k for k in ("model", "temperature", "trials", "prompt_template_sha256") if ma.get(k) != mb.get(k)]
    for k in ("input_sha256", "jd_sha256"):
        for key in sorted(set(ma.get(k, {})) | set(mb.get(k, {}))):
            if ma.get(k, {}).get(key) != mb.get(k, {}).get(key):
                changed.append(f"{k}.{key}")
    L.append(f"Changed between runs: {', '.join(changed) if changed else 'nothing'}.")
    if any(c in ("model", "temperature", "prompt_template_sha256") or c.startswith("jd_sha256") for c in changed):
        L += ["", "**WARNING**: judge model, temperature, prompt or JD differ between runs, so deltas mix 'content improved' with 'judge changed'."]
    L += ["", "| Role | Source | Advance rate (base → new) | Mean score (base → new) |", "|---|---|---|---|"]
    for role in ROLES:
        for source in list(SOURCES) + ["ALL"]:
            sel = {"role": role} if source == "ALL" else {"role": role, "source": source}
            row = _row(select(A["valid"], **sel), select(B["valid"], **sel))
            if row:
                L.append(f"| {ROLES[role]['label']} | {'**all**' if source == 'ALL' else source} | {row[0]} | {row[1]} |")
    for source in list(SOURCES) + ["ALL"]:
        sel = {} if source == "ALL" else {"source": source}
        row = _row(select(A["valid"], **sel), select(B["valid"], **sel))
        if row:
            L.append(f"| **both roles** | {'**all**' if source == 'ALL' else source} | {row[0]} | {row[1]} |")
    for title, kind in (("Red flags", "red_flags"), ("Fixes still being asked for", "fixes")):
        L += ["", f"## {title}: top 8 themes per run", ""]
        for run in (A, B):
            cpath = run["dir"] / "clusters.json"
            if not cpath.exists():
                L.append(f"`{run['label']}`: no clusters.json yet (run `python panel.py report {run['label']}`).")
                continue
            rows = [r for r in rank_themes(json.loads(cpath.read_text())["kinds"][kind], len(run["valid"])) if r["id"] != "Other"][:8]
            L.append(f"`{run['label']}` ({len(run['valid'])} judgments):")
            L += [f"{i}. {escape_md(r['label'])} ({r['n']}, {r['share']*100:.0f}%)" for i, r in enumerate(rows, 1)] + [""]
    L.append("Theme labels come from a separate coding pass per run, so wording differs; compare meaning, not strings.")
    path = ROOT / "reports" / f"COMPARE_{base}_vs_{other}.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:26]))
    return path
