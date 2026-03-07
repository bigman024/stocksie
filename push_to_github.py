#!/usr/bin/env python3
"""
push_to_github.py
=================
Applies the valuation patch and pushes everything to GitHub.

Usage (run from stock_predictor directory):
    python3 push_to_github.py

Requirements:
    git must be installed and configured with your credentials.
    The repo must already be cloned locally (git remote already set).

What it does:
    1. Runs apply_valuation_patch.py  →  patches main.py
    2. git add valuation_engine.py apply_valuation_patch.py main.py
    3. git commit -m "feat: add 5-method stock valuation engine (overpriced/underpriced)"
    4. git push origin main  (or master — auto-detected)
"""

import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def run(cmd, cwd=None, check=True):
    """Run a shell command, print output, return CompletedProcess."""
    print(f"\n$ {cmd}")
    result = subprocess.run(
        cmd, shell=True, cwd=cwd or SCRIPT_DIR,
        capture_output=False, text=True
    )
    if check and result.returncode != 0:
        print(f"ERROR: command exited with code {result.returncode}")
        sys.exit(result.returncode)
    return result


def main():
    print("=" * 60)
    print("  Stock Predictor — Valuation Feature GitHub Push")
    print("=" * 60)

    # ── Step 1: Apply the patch ───────────────────────────────────
    print("\n[Step 1] Applying valuation patch to main.py...")
    run(f'python3 "{os.path.join(SCRIPT_DIR, "apply_valuation_patch.py")}"')

    # ── Step 2: Check git status ──────────────────────────────────
    print("\n[Step 2] Checking git repository status...")
    result = run("git status", check=False)
    if result.returncode != 0:
        print("WARNING: Not a git repository, or git not configured.")
        print("Please initialize the repo first:")
        print("  git init")
        print("  git remote add origin https://github.com/YOUR_USER/YOUR_REPO.git")
        sys.exit(1)

    # ── Step 3: Detect default branch ────────────────────────────
    print("\n[Step 3] Detecting default branch...")
    r = subprocess.run(
        "git symbolic-ref --short HEAD",
        shell=True, cwd=SCRIPT_DIR, capture_output=True, text=True
    )
    branch = r.stdout.strip() if r.returncode == 0 else "main"
    print(f"  Branch: {branch}")

    # ── Step 4: Stage the valuation files ─────────────────────────
    print("\n[Step 4] Staging changed files...")
    files_to_stage = [
        "main.py",
        "valuation_engine.py",
        "apply_valuation_patch.py",
        "push_to_github.py",
        "main.py.bak",   # optional backup — git may ignore if in .gitignore
    ]
    # Stage all changed files
    run("git add main.py valuation_engine.py apply_valuation_patch.py push_to_github.py")

    # ── Step 5: Commit ────────────────────────────────────────────
    print("\n[Step 5] Committing...")
    commit_msg = (
        "feat: add 5-method stock valuation engine\n\n"
        "Adds a new Valuation tab to the Stock Predictor app that determines\n"
        "whether a stock is overpriced or underpriced using five methods:\n\n"
        "  1. P/E Ratio Analysis     (25% weight)\n"
        "     - Compares actual P/E to sector-average P/E benchmark\n"
        "     - Fair value = EPS x sector average P/E\n\n"
        "  2. Simplified DCF          (25% weight)\n"
        "     - 10-year discounted cash flow at 10% WACC\n"
        "     - Growth tapers from revenue growth rate to 3% terminal rate\n"
        "     - Includes Gordon Growth Model terminal value\n\n"
        "  3. PEG Ratio (Peter Lynch)  (20% weight)\n"
        "     - Fair PEG = 1.0  =>  Fair value = EPS x growth_rate\n"
        "     - PEG < 1.0 = undervalued, PEG > 2.0 = overvalued\n\n"
        "  4. Price/Book Ratio        (15% weight)\n"
        "     - Compares actual P/B to sector-average P/B benchmark\n"
        "     - Fair value = book_value_per_share x sector avg P/B\n\n"
        "  5. Graham Number           (15% weight)\n"
        "     - Benjamin Graham formula: sqrt(22.5 x EPS x Book/Share)\n"
        "     - Maximum fair price for a defensive investor\n\n"
        "Composite formula: 0.25*PE + 0.25*DCF + 0.20*PEG + 0.15*PB + 0.15*Graham\n\n"
        "Verdict thresholds:\n"
        "  > +40%  SIGNIFICANTLY OVERVALUED\n"
        "  > +15%  OVERVALUED\n"
        "  > + 5%  SLIGHTLY OVERVALUED\n"
        "  -5% to +5%  FAIRLY VALUED\n"
        "  < - 5%  SLIGHTLY UNDERVALUED\n"
        "  < -15%  UNDERVALUED\n"
        "  < -35%  SIGNIFICANTLY UNDERVALUED\n\n"
        "New files:\n"
        "  valuation_engine.py        — standalone valuation module\n"
        "  apply_valuation_patch.py   — one-time patcher for main.py\n\n"
        "Changes to main.py:\n"
        "  - Added 'Valuation' tab to notebook\n"
        "  - Valuation runs automatically on every stock analysis\n"
        "  - 'Refresh Valuation' button for on-demand re-fetch\n"
        "  - Color-coded verdict banner (red=overvalued, green=undervalued)\n"
        "  - Five method breakdown cards with fair-value per method\n"
        "  - Full text report with fundamentals table\n"
    )

    # Write commit message to a temp file to handle multi-line
    msg_file = os.path.join(SCRIPT_DIR, ".commit_msg_tmp")
    with open(msg_file, "w") as f:
        f.write(commit_msg)

    run(f'git commit -F "{msg_file}"')
    os.remove(msg_file)

    # ── Step 6: Push ──────────────────────────────────────────────
    print(f"\n[Step 6] Pushing to origin/{branch}...")
    run(f"git push origin {branch}")

    print("\n" + "=" * 60)
    print("  SUCCESS! Valuation feature pushed to GitHub.")
    print("=" * 60)
    print("\nSummary of changes pushed:")
    print("  • main.py         — patched with Valuation tab")
    print("  • valuation_engine.py — 5-method valuation module (720 lines)")
    print("  • apply_valuation_patch.py — patch utility")
    print("  • push_to_github.py — this script")
    print("\nThe app now has a 'Valuation' tab that shows:")
    print("  • Whether the stock is OVERPRICED or UNDERPRICED")
    print("  • Composite fair value estimate")
    print("  • Potential upside/downside % to fair value")
    print("  • Breakdown across 5 valuation methods")


if __name__ == "__main__":
    main()
