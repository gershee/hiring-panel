#!/usr/bin/env python3
"""Hiring Panel CLI.

  python panel.py snapshot                      # capture resume / website / linkedin / JDs into inputs/<date>/ and jds/
  python panel.py run --label baseline          # run the full grid (and the strict cross-check pass)
  python panel.py report baseline               # write REPORT_<label>.md from runs/<label>/
  python panel.py compare baseline after_rewrite
"""
from __future__ import annotations

import argparse
from pathlib import Path

from hp.config import BULK_MODEL, DEFAULT_TRIALS, STRICT_MODEL


def cmd_snapshot(a):
    from hp import snapshot as S

    S.snapshot_all(Path(a.resume).expanduser(), a.website, Path(a.dist).expanduser() if a.dist else None,
                   a.linkedin, Path(a.linkedin_capture).expanduser() if a.linkedin_capture else None, a.date)
    if a.jds:
        # board:job-id-prefix:output-name, e.g. cohere:b0bcef37:applied_fde
        for spec in a.jds:
            board, jid, name = spec.split(":")
            print(name, S.snapshot_ashby_jd(board, jid, name)["url"])


def cmd_run(a):
    from hp.judge import run_panel

    run_panel(a.label, trials=a.trials, model=a.model, crosscheck_model=None if a.no_crosscheck else a.crosscheck_model,
              workers=a.workers, input_date=a.inputs, limit=a.limit, controls=not a.no_controls)
    if not a.no_report:
        from hp.report import write_report

        print("report:", write_report(a.label))


def cmd_report(a):
    from hp.report import write_report

    print("report:", write_report(a.label, recluster=a.recluster))


def cmd_compare(a):
    from hp.report import write_compare

    print("compare:", write_compare(a.base, a.other))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("snapshot", help="capture inputs as plain text")
    s.add_argument("--resume", required=True, help="path to the resume PDF")
    s.add_argument("--website", default="https://gershee.com")
    s.add_argument("--dist", default=None, help="local build used to cross-check / as fallback")
    s.add_argument("--linkedin", default="https://www.linkedin.com/in/gershee")
    s.add_argument("--linkedin-capture", help="pre-captured public view, used only if the live logged-out fetch is blocked")
    s.add_argument("--date", help="snapshot folder name (default today)")
    s.add_argument("--jds", nargs="*", help="ashby JDs as board:job-id-prefix:name (e.g. cohere:b0bcef37:applied_fde)")
    s.set_defaults(fn=cmd_snapshot)

    r = sub.add_parser("run", help="run the panel")
    r.add_argument("--label", required=True)
    r.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    r.add_argument("--model", default=BULK_MODEL)
    r.add_argument("--crosscheck-model", default=STRICT_MODEL)
    r.add_argument("--no-crosscheck", action="store_true")
    r.add_argument("--no-controls", action="store_true", help="skip the synthetic strong/weak calibration controls")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--inputs", help="inputs/<date> folder to use (default: latest)")
    r.add_argument("--limit", type=int, help="only run the first N pending calls (smoke test)")
    r.add_argument("--no-report", action="store_true")
    r.set_defaults(fn=cmd_run)

    rp = sub.add_parser("report", help="(re)generate REPORT_<label>.md")
    rp.add_argument("label")
    rp.add_argument("--recluster", action="store_true", help="redo the theme clustering call")
    rp.set_defaults(fn=cmd_report)

    c = sub.add_parser("compare", help="diff two runs")
    c.add_argument("base")
    c.add_argument("other")
    c.set_defaults(fn=cmd_compare)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
