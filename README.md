# Hiring Panel

[![CI](https://github.com/gershee/hiring-panel/actions/workflows/ci.yml/badge.svg)](https://github.com/gershee/hiring-panel/actions/workflows/ci.yml)

A small, reproducible LLM eval harness that answers one question: **would this person get past screening for this role, judged from a single public artifact at a time?**

It simulates three screeners (technical recruiter doing a 6-second skim, hiring manager, senior-engineer interviewer) reading one source (resume, personal website, or public LinkedIn view) plus a real job description, and emits a strict JSON verdict. Every (role x persona x source) cell is sampled repeatedly so results come with confidence intervals instead of a single anecdote.

Stdlib + `requests` (pinned in `requirements.txt`) + optional `pymupdf`/`pypdf` for the resume PDF. No numpy.

## Design

```
inputs/<date>/{resume,website,linkedin}.txt   frozen plain-text snapshots + meta.json (hashes, fetch method, completeness)
jds/<role>.txt, <role>.meta.json              real job postings (text + url + sha256)
controls/{strong,weak}_resume.txt             synthetic calibration documents
hp/                                           package: config, snapshot, llm, judge, stats, report
panel.py                                      CLI
runs/<label>/judgments.jsonl                  raw outputs, one line per call (incl. raw model text, usage, cost, seed)
runs/<label>/crosscheck.jsonl                 strict-model pass (1 trial per cell)
runs/<label>/controls.jsonl                   calibration controls
runs/<label>/clusters.json                    theme-coding pass (cached; raw items + assignments)
runs/<label>/manifest.json                    model, temperature, trials, input/JD/prompt hashes, git commit, totals
REPORT_<label>.md                             the report
reports/COMPARE_<a>_vs_<b>.md                 diffs between runs
```

Grid: 2 roles x 3 personas x 3 sources x N trials (default 5) = 90 judge calls at temperature 0.7, plus 18 calls to a stricter model (1 trial per cell) and 36 calibration-control calls.

Each judgment is JSON, enforced with a response schema and re-validated locally (invalid output is regenerated up to 3 times, then recorded as an error and excluded):

```json
{"advance": "yes|no", "score": 1-10, "strengths": [3], "red_flags": [3],
 "what_i_think_this_person_is": "one line", "fixes_to_flip": [2-5 concrete changes to that document]}
```

## Usage

```bash
PY=python3        # python 3.10+
$PY -m pip install -r requirements.txt   # plus pymupdf or pypdf if extracting a resume PDF

# 1. freeze the inputs (never overwrites an existing snapshot; takes the next -2, -3 suffix)
$PY panel.py snapshot --linkedin-capture inputs/captures/linkedin_public_2026-12-03.txt \
    --jds cohere:b0bcef37:applied_fde ramp:d204e136:agent_infra

# 2. run the panel (+ strict cross-check + controls) and write REPORT_<label>.md
$PY panel.py run --label baseline

# 3. after rewriting the resume / site / LinkedIn: re-snapshot, re-run, diff
$PY panel.py snapshot --linkedin-capture <new capture file>
$PY panel.py run --label after_rewrite
$PY panel.py compare baseline after_rewrite     # -> reports/COMPARE_baseline_vs_after_rewrite.md

$PY panel.py report <label> [--recluster]       # rebuild a report from stored runs
$PY -m unittest discover -s tests               # offline unit tests (stats, validation, snapshot helpers)
```

The Gemini key is read from `GEMINI_API_KEY` inside `hp/llm.py`. To load it from an env file instead (for example `~/.hermes/.env`), opt in explicitly with `HP_ENV_FILE=/path/to/.env`. It is never printed, logged or written; error strings are scrubbed. Runs are resumable: re-running the same label only fills missing/invalid cells.

## Statistics

- **Advance rate**: Wilson score 95% interval.
- **Mean score**: percentile bootstrap 95% (4000 resamples, seeded).
- **compare**: advance-rate difference uses Newcombe-Wilson; score difference uses a bootstrap of the mean difference. Arrows mark intervals that exclude zero.
- **Themes** (red flags, fixes, "what they think he is"): an LLM coding pass at temperature 0 builds a codebook and assigns every item to one theme. Rankings count the number of *distinct judgments* raising a theme. Raw items and assignments are saved so counts are auditable.

## Reproducibility

Each run records the model, temperature, per-call seeds, SHA-256 of every input and JD, a hash of the prompt template, and the git commit. `compare` warns when the judge model, prompt or JD changed between runs, because then score deltas no longer isolate "the content improved". Generation is not bit-deterministic even with a seed, which is why every cell has multiple trials.

## Calibration controls

A judge that always says "no" is useless. Every run also scores two synthetic resumes (a strong applied-AI engineer and a retail cashier) through the same personas and JDs. The strong one should advance and the weak one should not; the report prints both so a floor or ceiling effect is visible.

## Limitations (read before quoting numbers)

- CIs capture judge sampling noise only. They do not cover persona wording, JD choice or the model family; swapping the JD can move scores a lot. The baseline uses one real posting per role.
- Judges are LLMs with no hiring ground truth. Treat the panel as a consistent instrument for before/after comparison and for surfacing recurring objections, not as a prediction of real hiring outcomes.
- Observations are not independent (same document and JD judged repeatedly), so pooled intervals are optimistic.
- The LinkedIn source is a logged-out public view, which is partial by nature; the snapshot's `meta.json` records how it was obtained. The input is a crawler capture, not a live fetch (LinkedIn blocks logged-out scraping).
- Each judge sees one source. The panel measures each artifact's standalone screening strength, not the combined footprint a human would see.
- Dollar costs use list prices on the date of the run (`hp/config.py: PRICES`). `gemini-4-argon` had no published price at the time, so the Gemini 4 Neon rate is used as a proxy.

## Privacy

Snapshots mask phone numbers (`[phone number]`). No credentials are stored in the repo. The inputs are the candidate's own public documents and public job postings.

## Job descriptions

`jds/*.meta.json` keeps each posting's URL and sha256. The posting text itself is not redistributed: `panel.py snapshot --jds ...` fetches it into `jds/<role>.txt` locally.
