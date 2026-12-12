#!/usr/bin/env python3
"""Resilient ModelScope snapshot downloader with proxy stripping and automatic retries."""

from __future__ import annotations

import argparse
import os
import sys
import time

# Defense-in-depth: strip all proxy variables
for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
    os.environ.pop(k, None)

os.environ.setdefault("MODELSCOPE_CACHE", "/data2/koi/omni_models/.ms_cache")

from modelscope import snapshot_download  # noqa: E402
from modelscope.hub.api import HubApi  # noqa: E402


def verify_repo(repo_id: str, local_dir: str) -> tuple[bool, list[str]]:
    """Verify all expected files from ModelScope exist locally with exact byte sizes."""
    api = HubApi()
    files = api.get_model_files(repo_id, recursive=True)
    missing_or_bad: list[str] = []
    for f in files:
        rel = f.get("Path")
        expected_sz = f.get("Size", 0)
        if not rel or expected_sz == 0:
            continue
        p = os.path.join(local_dir, rel)
        if not os.path.exists(p):
            missing_or_bad.append(f"MISSING:{rel}")
        else:
            actual_sz = os.path.getsize(p)
            if actual_sz != expected_sz:
                missing_or_bad.append(f"SIZE_MISMATCH:{rel}({actual_sz}!={expected_sz})")
    return (len(missing_or_bad) == 0), missing_or_bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id")
    ap.add_argument("local_dir")
    ap.add_argument("--max-workers", type=int, default=6)
    ap.add_argument("--retries", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.local_dir, exist_ok=True)
    os.makedirs(os.environ["MODELSCOPE_CACHE"], exist_ok=True)

    t0 = time.time()
    for attempt in range(1, args.retries + 1):
        try:
            print(f"[{args.repo_id}] Attempt {attempt}/{args.retries} -> {args.local_dir}", flush=True)
            p = snapshot_download(
                args.repo_id,
                local_dir=args.local_dir,
                max_workers=args.max_workers,
            )
            ok, issues = verify_repo(args.repo_id, args.local_dir)
            if ok:
                print(f"DONE {args.repo_id} -> {p} VERIFIED_OK in {time.time() - t0:.1f}s", flush=True)
                return 0
            print(f"[{args.repo_id}] Verification found {len(issues)} issues: {issues[:5]}", flush=True)
        except Exception as e:
            print(f"[{args.repo_id}] Attempt {attempt} failed: {type(e).__name__}: {e}", flush=True)
        if attempt < args.retries:
            wait_s = min(30, 3 * attempt)
            print(f"[{args.repo_id}] Retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)

    print(f"FAILED {args.repo_id} after {args.retries} attempts", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
