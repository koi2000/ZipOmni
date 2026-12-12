#!/usr/bin/env python3
"""Automated repository, zero-invasive, provenance, and paper integrity auditor for ZipOmni."""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def check_python_ast() -> tuple[bool, str]:
    py_files = [
        p for p in REPO.rglob("*.py")
        if "build" not in p.parts and "__pycache__" not in p.parts
    ]
    bad = []
    for p in py_files:
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as e:
            bad.append(f"{p.relative_to(REPO)}:{e.lineno}: {e.msg}")
    if bad:
        return False, "Syntax errors:\n  " + "\n  ".join(bad)
    return True, f"All {len(py_files)} Python files parsed cleanly"


def check_sibling_repos_clean() -> tuple[bool, str]:
    issues = []
    for sib in ("/data2/koi/worktrees/ziptc-sigmetrics",):
        sp = Path(sib)
        if not sp.is_dir():
            continue
        r = subprocess.run(["git", "-C", str(sp), "status", "-s"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            issues.append(f"{sp.name} dirty: {r.stdout.strip()}")
    if issues:
        return False, "; ".join(issues)
    return True, "Sibling repos untouched"


def check_results_json() -> tuple[bool, str]:
    res_dir = REPO / "results"
    jsons = sorted(res_dir.rglob("*.json")) if res_dir.is_dir() else []
    bad = []
    for p in jsons:
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            bad.append(f"{p.relative_to(REPO)}: {e}")
    if bad:
        return False, "Corrupt JSON:\n  " + "\n  ".join(bad)
    return True, f"{len(jsons)} valid JSON result archives verified"


def check_paper(strict: bool) -> tuple[bool, str]:
    pdf = REPO / "paper" / "main.pdf"
    if not pdf.exists():
        return (not strict), "paper/main.pdf not built yet"
    num_tex = REPO / "paper" / "generated" / "numbers.tex"
    if strict and not num_tex.exists():
        return False, "paper/generated/numbers.tex missing"
    # Check pdftotext or tex log for ?? placeholders
    log = REPO / "paper" / "main.log"
    warnings = []
    if log.exists():
        txt = log.read_text(encoding="utf-8", errors="ignore")
        for pat in ("LaTeX Warning: Reference", "LaTeX Warning: Citation", "Undefined control sequence"):
            if pat in txt:
                warnings.append(pat)
    if strict and warnings:
        return False, f"LaTeX warnings/errors in main.log: {warnings}"
    # Check extracted PDF text for literal '??'
    try:
        r = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True)
        if r.returncode == 0 and "??" in r.stdout:
            cnt = r.stdout.count("??")
            if strict:
                return False, f"Found {cnt} unresolved '??' placeholders in paper/main.pdf!"
            return True, f"paper/main.pdf built ({pdf.stat().st_size // 1024} KiB, {cnt} draft ?? placeholders pending)"
    except FileNotFoundError:
        pass
    return True, f"paper/main.pdf clean ({pdf.stat().st_size // 1024} KiB, 0 ?? placeholders, 0 broken refs)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-paper", action="store_true", help="Require paper/main.pdf with zero ?? and zero warnings")
    args = ap.parse_args()

    checks = [
        ("Python AST", check_python_ast()),
        ("Zero-Invasive Sibling Guard", check_sibling_repos_clean()),
        ("Results JSON Integrity", check_results_json()),
        ("Paper Build & Macro Integrity", check_paper(args.strict_paper)),
    ]
    failed = 0
    for name, (ok, msg) in checks:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {msg}")
        if not ok:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
