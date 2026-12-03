"""Static configuration: paths, models, personas, roles, sources, output schema."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS_DIR = ROOT / "inputs"
JDS_DIR = ROOT / "jds"
RUNS_DIR = ROOT / "runs"

# --- models ---------------------------------------------------------------
BULK_MODEL = "gemini-3.8-flash"
STRICT_MODEL = "gemini-4-argon"
TEMPERATURE = 0.7
DEFAULT_TRIALS = 5
BASE_SEED = 20261203

# USD per 1M tokens (input, output). Source: ai.google.com pricing page, 2026-12-03.
# gemini-3.8-flash: promo rate through 2026-12-31. gemini-4-argon: no published price was found, so the
# Gemini 4 Neon list price is used as a conservative proxy. Treat dollar figures as estimates.
PRICES = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-argon": (3.00, 15.00),
}

# --- design ---------------------------------------------------------------
SOURCES = {
    "resume": "RESUME: the candidate's resume (text extracted from the PDF).",
    "website": "WEBSITE: the text of the candidate's personal website (gershee.com), including the text of pages it links to on the same site.",
    "linkedin": (
        "LINKEDIN: the candidate's public, logged-out LinkedIn profile as captured by a crawler. "
        "It may be partial or truncated (some sections are hidden from logged-out viewers); judge only what is shown."
    ),
}

PERSONAS = {
    "recruiter": {
        "label": "Technical recruiter (6-second skim)",
        "brief": (
            "You are a technical recruiter doing a 6-second skim of a stack of candidates for this role. "
            "You do NOT read deeply. You look at the headline/title, current and recent roles, company names, "
            "recency, obvious keyword match against the job description, seniority fit, and location. "
            "If the fit is not obvious in a quick skim, you move on. "
            "'advance' means: you would forward this candidate to the hiring manager / book a recruiter screen."
        ),
    },
    "hiring_manager": {
        "label": "Hiring manager",
        "brief": (
            "You are the hiring manager for this role. You read the material carefully, looking for evidence that "
            "this person can do this job: scope and ownership, shipped outcomes, relevant production experience, "
            "customer-facing ability, communication, seniority fit, and risk. "
            "'advance' means: you would invite this candidate into the interview loop."
        ),
    },
    "senior_engineer": {
        "label": "Senior engineer interviewer",
        "brief": (
            "You are a senior engineer on the team who will interview candidates and give a thumbs up or down. "
            "You are skeptical of buzzwords and look for technical depth, concrete systems, verifiable artifacts "
            "(repos, demos, write-ups), real production ownership, and sound engineering judgment. "
            "'advance' means: you would spend an hour interviewing this candidate and believe they have a real "
            "chance of passing."
        ),
    },
}

ROLES = {
    "applied_fde": {
        "label": "Applied AI / Forward-Deployed Engineer",
        "jd_file": "applied_fde.txt",
    },
    "agent_infra": {
        "label": "AI Engineer (agents / LLM infra)",
        "jd_file": "agent_infra.txt",
    },
}

# --- structured output ----------------------------------------------------
# Gemini responseSchema (OpenAPI subset). Also used to validate responses locally.
JUDGMENT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "advance": {"type": "STRING", "enum": ["yes", "no"]},
        "score": {"type": "INTEGER"},
        "strengths": {"type": "ARRAY", "items": {"type": "STRING"}},
        "red_flags": {"type": "ARRAY", "items": {"type": "STRING"}},
        "what_i_think_this_person_is": {"type": "STRING"},
        "fixes_to_flip": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": [
        "advance",
        "score",
        "strengths",
        "red_flags",
        "what_i_think_this_person_is",
        "fixes_to_flip",
    ],
}
