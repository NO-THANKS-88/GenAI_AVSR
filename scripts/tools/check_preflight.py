#!/usr/bin/env python3
"""Pre-flight hard gate for AV-HuBERT experiments: verifies branch, clean git tree, OpenSpec change, and unit tests."""

import argparse
import os
import subprocess
import sys

REPO_DIR = "/workspace/GenAI_AVSR"
AVHUBERT_PY = "/opt/conda/envs/avhubert/bin/python"
UNIT_TEST = "/workspace/exp_v4/scripts/test_aug_pipeline.py"


def run_git(args):
    return subprocess.check_output(["git", "-C", REPO_DIR] + args, text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-exp-branch", action="store_true", help="Require current branch to start with exp/")
    parser.add_argument("--change", default=None, help="OpenSpec change folder name under openspec/changes/")
    parser.add_argument("--skip-tests", action="store_true", help="Skip augmentation unit tests")
    args = parser.parse_args()

    branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    if branch == "main":
        print("FAIL: refusing preflight on `main` branch. Checkout `avi-dev` or an `exp/<id>` branch.", file=sys.stderr)
        sys.exit(1)
    if args.require_exp_branch and not branch.startswith("exp/"):
        print(f"FAIL: --require-exp-branch is set, got branch `{branch}`.", file=sys.stderr)
        sys.exit(1)

    dirty = run_git(["status", "--porcelain"])
    if dirty:
        print(f"FAIL: git working tree is dirty. Commit or stash changes first:\n{dirty}", file=sys.stderr)
        sys.exit(1)

    sha = run_git(["rev-parse", "--short", "HEAD"])

    if args.change:
        change_dir = os.path.join(REPO_DIR, "openspec", "changes", args.change)
        if not os.path.isdir(change_dir):
            print(f"FAIL: OpenSpec change directory missing: {change_dir}", file=sys.stderr)
            sys.exit(1)
        val = subprocess.run(["openspec", "validate", args.change], cwd=REPO_DIR)
        if val.returncode != 0:
            print(f"FAIL: openspec validate {args.change} failed.", file=sys.stderr)
            sys.exit(1)

    if not args.skip_tests:
        res = subprocess.run([AVHUBERT_PY, UNIT_TEST])
        if res.returncode != 0:
            print("FAIL: test_aug_pipeline.py failed.", file=sys.stderr)
            sys.exit(1)

    print(f"PREFLIGHT PASS: branch={branch}, sha={sha}, change={args.change or 'N/A'}")


if __name__ == "__main__":
    main()
