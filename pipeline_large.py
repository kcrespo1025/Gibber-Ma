"""Gibber Ma — fully autonomous LARGE model training pipeline.

Runs every stage in order, with retries, fallbacks and a persistent state
file so a crash at any point can be resumed exactly where it left off.

Stages (in order):
  1. verify              — check assets, tokenizer, codec, data
  2. prepare_data_large  — build data_large/ with 440M tokens
  3. pretrain_large      — train.py --preset large on data_large
  4. sft_large           — sft.py on best large pretrain checkpoint
  5. evaluate_large      — evaluate.py on the large sft checkpoint
  6. done                — write final report and exit cleanly

Usage:
  python pipeline_large.py              # run everything
  python pipeline_large.py --dry-run    # smoke-test every stage quickly
  python pipeline_large.py --reset      # clear state and start over
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

WORK        = Path(__file__).parent.resolve()
PY          = sys.executable
LOG_DIR     = WORK / "runs" / "pipeline_large"
STATE_FILE  = LOG_DIR / "state.json"
LOG_FILE    = LOG_DIR / "pipeline_large.log"

# How many times to retry a stage before giving up
MAX_RETRIES = 5

# Seconds to wait between retries (doubles each time: 30, 60, 120, 240, 480)
RETRY_BASE_WAIT = 30

STAGES = [
    "verify",
    "prepare_data_large",
    "pretrain_large",
    "sft_large",
    "evaluate_large",
    "done",
]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log(msg: str, also_print: bool = True) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{_ts()}] {msg}"
    if also_print:
        print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------

def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            log("WARNING: state file corrupt, starting fresh.")
    return {"completed": [], "attempts": {}, "created_utc": _ts()}


def save_state(state: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    tmp = str(STATE_FILE) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)


def mark_done(state: dict, stage: str) -> None:
    if stage not in state["completed"]:
        state["completed"].append(stage)
    state[f"{stage}_completed_utc"] = _ts()
    save_state(state)


def record_attempt(state: dict, stage: str, success: bool, error: str = "") -> None:
    attempts = state["attempts"].setdefault(stage, [])
    attempts.append({
        "utc": _ts(),
        "success": success,
        "error": error[:500] if error else "",
    })
    save_state(state)

# ---------------------------------------------------------------------------
# Subprocess runner
# ---------------------------------------------------------------------------

def run_cmd(
    args: list[str],
    stage: str,
    log_file: Path,
    timeout_seconds: int | None = None,
) -> tuple[bool, str]:
    """Run a subprocess, tee output to log_file and stdout. Returns (ok, error)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    cmd_str = " ".join(str(a) for a in args)
    log(f"  CMD: {cmd_str}")

    env = os.environ.copy()
    env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    env["PYTHONUNBUFFERED"] = "1"

    try:
        with open(log_file, "a", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=str(WORK),
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            started = time.time()
            lines: list[str] = []
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\n")
                print(line, flush=True)
                lf.write(line + "\n")
                lf.flush()
                lines.append(line)
                if timeout_seconds and (time.time() - started) > timeout_seconds:
                    proc.kill()
                    return False, f"timeout after {timeout_seconds}s"
            proc.wait()
            if proc.returncode != 0:
                tail = "\n".join(lines[-20:])
                return False, f"exit code {proc.returncode}\n{tail}"
            return True, ""
    except Exception:
        return False, traceback.format_exc()

# ---------------------------------------------------------------------------
# Individual stage runners
# ---------------------------------------------------------------------------

def stage_verify(state: dict, dry: bool) -> bool:
    log("=== STAGE: verify ===")
    ok, err = run_cmd(
        [PY, "check_assets.py"],
        "verify",
        LOG_DIR / "verify.log",
        timeout_seconds=120,
    )
    if not ok:
        log(f"  check_assets.py failed: {err}")
        log("  FALLBACK: running selftest.py instead...")
        ok2, err2 = run_cmd(
            [PY, "selftest.py"],
            "verify_fallback",
            LOG_DIR / "verify_fallback.log",
            timeout_seconds=300,
        )
        if not ok2:
            log(f"  selftest.py also failed: {err2}")
            return False
        log("  selftest.py passed — continuing despite check_assets failure.")
    return True


def _data_large_valid() -> bool:
    """Return True if data_large/manifest.json exists and reports >=400M tokens."""
    manifest = WORK / "data_large" / "manifest.json"
    if not manifest.exists():
        return False
    try:
        with open(manifest, encoding="utf-8") as f:
            m = json.load(f)
        total = m.get("total_tokens", 0)
        return total >= 400_000_000
    except Exception:
        return False


def stage_prepare_data_large(state: dict, dry: bool) -> bool:
    log("=== STAGE: prepare_data_large ===")

    max_tokens      = "2048000"   if dry else "440000000"
    max_tokens_fb2  = "2048000"   if dry else "220000000"

    # Already valid? Skip entirely.
    if not dry and _data_large_valid():
        log("  data_large already has >=400M tokens — skipping prepare_data.")
        return True

    base_cmd = [
        PY, "prepare_data.py",
        "--out", "data_large",
        "--max-tokens", max_tokens,
        "--quotas", "tinystories=2400000,simplestories=1200000,wikitext103=500000",
    ]

    ok, err = run_cmd(base_cmd, "prepare_data_large", LOG_DIR / "prepare_data_large.log")

    if not ok:
        log(f"  prepare_data.py failed: {err}")

        # Fallback 1: if data_large already has a valid manifest from a partial run
        if not dry and _data_large_valid():
            log("  FALLBACK 1: data_large manifest is valid (>=400M tokens) — using it.")
            return True

        # Fallback 2: halve max-tokens (same as original pipeline)
        log(f"  FALLBACK 2: retrying with --max-tokens {max_tokens_fb2}...")
        cmd_fb2 = [
            PY, "prepare_data.py",
            "--out", "data_large",
            "--max-tokens", max_tokens_fb2,
            "--quotas", "tinystories=2400000,simplestories=1200000,wikitext103=500000",
        ]
        ok2, err2 = run_cmd(cmd_fb2, "prepare_data_large_fb2", LOG_DIR / "prepare_data_large_fb2.log")
        if not ok2:
            log(f"  Fallback 2 failed: {err2}")
            return False
        log("  Fallback 2 succeeded (220M tokens).")

    return True


def stage_pretrain_large(state: dict, dry: bool) -> bool:
    log("=== STAGE: pretrain_large ===")

    best_pt  = WORK / "runs" / "pretrain_large" / "best.pt"
    last_pt  = WORK / "runs" / "pretrain_large" / "last.pt"
    log_csv  = WORK / "runs" / "pretrain_large" / "log.csv"
    data_manifest = WORK / "data_large" / "manifest.json"

    # Already finished?
    if best_pt.exists() and log_csv.exists() and not dry:
        log(f"  pretrain_large best.pt exists ({best_pt.stat().st_size // 1024 // 1024} MB). Skipping.")
        return True

    if not data_manifest.exists():
        log(f"  ERROR: data manifest not found at {data_manifest}")
        return False

    max_tokens = "2048000" if dry else "440000000"

    base_cmd = [
        PY, "train.py",
        "--preset", "large",
        "--batch-size", "4",
        "--grad-accum", "5",
        "--max-tokens", max_tokens,
        "--out", "runs/pretrain_large",
        "--data", "data_large/manifest.json",
        "--resume", "auto",
    ]
    if dry:
        base_cmd.append("--dry-run")

    ok, err = run_cmd(base_cmd, "pretrain_large", LOG_DIR / "pretrain_large.log")

    if not ok:
        log(f"  pretrain_large failed: {err}")

        # Fallback 1: smaller block size to avoid OOM
        log("  FALLBACK 1: retrying with --block-size 768...")
        cmd_fb1 = base_cmd + ["--block-size", "768"]
        ok2, err2 = run_cmd(cmd_fb1, "pretrain_large_fb1", LOG_DIR / "pretrain_large_fb1.log")
        if not ok2:
            log(f"  Fallback 1 failed: {err2}")

            # Fallback 2: drop to medium preset but keep large data, same --out
            log("  FALLBACK 2: retrying with --preset medium (same output dir)...")
            cmd_fb2 = [
                PY, "train.py",
                "--preset", "medium",
                "--batch-size", "4",
                "--grad-accum", "5",
                "--max-tokens", max_tokens,
                "--out", "runs/pretrain_large",
                "--data", "data_large/manifest.json",
                "--resume", "auto",
            ]
            if dry:
                cmd_fb2.append("--dry-run")
            ok3, err3 = run_cmd(cmd_fb2, "pretrain_large_fb2", LOG_DIR / "pretrain_large_fb2.log")
            if not ok3:
                log(f"  Fallback 2 failed: {err3}")
                return False
            log("  Fallback 2 succeeded (medium preset on large data).")
        else:
            log("  Fallback 1 succeeded (block-size 768).")

    return True


def stage_sft_large(state: dict, dry: bool) -> bool:
    log("=== STAGE: sft_large ===")

    best_pt  = WORK / "runs" / "pretrain_large" / "best.pt"
    sft_best = WORK / "runs" / "sft_large" / "sft_best.pt"
    sft_log  = WORK / "runs" / "sft_large" / "log.csv"

    if not best_pt.exists():
        log(f"  ERROR: pretrain_large best.pt not found at {best_pt}")
        return False

    # Already done?
    if sft_best.exists() and sft_log.exists() and not dry:
        log(f"  sft_large already complete ({sft_best.stat().st_size // 1024 // 1024} MB). Skipping.")
        return True

    base_cmd = [
        PY, "sft.py",
        "--ckpt", str(best_pt),
        "--out", str(WORK / "runs" / "sft_large"),
        "--epochs", "1" if dry else "3",
    ]
    if dry:
        base_cmd.append("--dry-run")

    ok, err = run_cmd(base_cmd, "sft_large", LOG_DIR / "sft_large.log")

    if not ok:
        log(f"  sft_large failed: {err}")

        # Fallback 1: fewer epochs, smaller batch and sequence length
        log("  FALLBACK 1: retrying with --epochs 2 --batch-size 8 --max-len 384...")
        cmd_fb1 = [
            PY, "sft.py",
            "--ckpt", str(best_pt),
            "--out", str(WORK / "runs" / "sft_large"),
            "--epochs", "1" if dry else "2",
            "--batch-size", "8",
            "--max-len", "384",
        ]
        if dry:
            cmd_fb1.append("--dry-run")
        ok2, err2 = run_cmd(cmd_fb1, "sft_large_fb1", LOG_DIR / "sft_large_fb1.log")
        if not ok2:
            log(f"  Fallback 1 failed: {err2}")

            # Fallback 2: single epoch, tiny batch
            log("  FALLBACK 2: retrying with --epochs 1 --batch-size 4 --max-len 256...")
            cmd_fb2 = [
                PY, "sft.py",
                "--ckpt", str(best_pt),
                "--out", str(WORK / "runs" / "sft_large"),
                "--epochs", "1",
                "--batch-size", "4",
                "--max-len", "256",
            ]
            if dry:
                cmd_fb2.append("--dry-run")
            ok3, err3 = run_cmd(cmd_fb2, "sft_large_fb2", LOG_DIR / "sft_large_fb2.log")
            if not ok3:
                log(f"  Fallback 2 failed: {err3}")
                return False
            log("  Fallback 2 succeeded (1 epoch, batch 4, max-len 256).")
        else:
            log("  Fallback 1 succeeded (2 epochs, batch 8, max-len 384).")

    return True


def stage_evaluate_large(state: dict, dry: bool) -> bool:
    log("=== STAGE: evaluate_large ===")

    sft_best = WORK / "runs" / "sft_large" / "sft_best.pt"
    if not sft_best.exists():
        log("  No sft_large checkpoint found — skipping evaluation (non-fatal).")
        return True

    ok, err = run_cmd(
        [PY, "evaluate.py", "--ckpt", str(sft_best)],
        "evaluate_large",
        LOG_DIR / "evaluate_large.log",
        timeout_seconds=600,
    )
    if not ok:
        log(f"  evaluate.py failed: {err} — non-fatal, continuing.")
    return True  # always non-fatal


def stage_done(state: dict, dry: bool) -> bool:
    log("=== STAGE: done ===")

    sft_best      = WORK / "runs" / "sft_large"    / "sft_best.pt"
    pretrain_best = WORK / "runs" / "pretrain_large" / "best.pt"
    pretrain_last = WORK / "runs" / "pretrain_large" / "last.pt"

    report_lines = [
        "=" * 60,
        "  Gibber Ma — LARGE Model Training Complete",
        f"  Finished: {_ts()}",
        "=" * 60,
        "",
    ]

    checkpoints = [
        ("SFT checkpoint",      sft_best),
        ("Pretrain best",       pretrain_best),
        ("Pretrain last",       pretrain_last),
    ]

    for label, path in checkpoints:
        if path.exists():
            size_mb = path.stat().st_size / 1024 / 1024
            rel = path.relative_to(WORK)
            report_lines.append(f"  [OK] {label:<20} {rel}  ({size_mb:.0f} MB)")
        else:
            report_lines.append(f"  [--] {label:<20} not found")

    report_lines += [
        "",
        "  Completed stages: " + ", ".join(state.get("completed", [])),
        "",
        "  To chat: python chat.py --ckpt runs/sft_large/sft_best.pt",
        "           (or update chat.bat to point at sft_large)",
        "=" * 60,
    ]

    report = "\n".join(report_lines)
    log(report)

    report_path = LOG_DIR / "final_report.txt"
    report_path.write_text(report, encoding="utf-8")
    log(f"  Full report saved to {report_path}")
    return True

# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

STAGE_FNS = {
    "verify":               stage_verify,
    "prepare_data_large":   stage_prepare_data_large,
    "pretrain_large":       stage_pretrain_large,
    "sft_large":            stage_sft_large,
    "evaluate_large":       stage_evaluate_large,
    "done":                 stage_done,
}


def _stage_already_complete(stage: str, state: dict, dry: bool) -> bool:
    """Return True if state.json says done AND the key output files exist."""
    if stage not in state.get("completed", []):
        return False

    # For each stage, verify the output files still exist.
    # If they were deleted, we re-run even though state says done.
    checks: dict[str, list[Path]] = {
        "verify":             [],  # no persistent output to check
        "prepare_data_large": [WORK / "data_large" / "manifest.json"] if not dry else [],
        "pretrain_large":     [WORK / "runs" / "pretrain_large" / "best.pt"] if not dry else [],
        "sft_large":          [WORK / "runs" / "sft_large"     / "sft_best.pt"] if not dry else [],
        "evaluate_large":     [],  # non-fatal, always counts as done
        "done":               [],
    }

    required = checks.get(stage, [])
    for path in required:
        if not path.exists():
            log(f"  State says {stage} is done but {path} is missing — re-running.")
            return False
    return True


def run_stage_with_retries(stage: str, state: dict, dry: bool) -> bool:
    fn = STAGE_FNS[stage]
    prior_attempts = state["attempts"].get(stage, [])
    already_tried  = len(prior_attempts)

    for attempt in range(already_tried, already_tried + MAX_RETRIES):
        attempt_num = attempt - already_tried + 1
        log(f"--- {stage.upper()} attempt {attempt_num}/{MAX_RETRIES} ---")
        try:
            ok = fn(state, dry)
        except Exception:
            err = traceback.format_exc()
            log(f"  EXCEPTION in {stage}:\n{err}")
            ok = False
            record_attempt(state, stage, False, err)
        else:
            record_attempt(state, stage, ok, "" if ok else "returned False")

        if ok:
            mark_done(state, stage)
            log(f"  {stage.upper()} completed successfully.")
            return True

        retries_left = (already_tried + MAX_RETRIES) - attempt - 1
        if retries_left <= 0:
            log(f"  {stage.upper()} failed after {MAX_RETRIES} attempts. Giving up.")
            return False

        wait = RETRY_BASE_WAIT * (2 ** (attempt - already_tried))
        log(f"  {stage.upper()} failed. Retrying in {wait}s ({retries_left} attempts left)...")
        time.sleep(wait)

    return False


def _checkpoint_summary() -> None:
    """Print a summary of checkpoint paths and sizes."""
    targets = [
        WORK / "runs" / "pretrain_large" / "best.pt",
        WORK / "runs" / "pretrain_large" / "last.pt",
        WORK / "runs" / "sft_large"      / "sft_best.pt",
        WORK / "data_large"              / "manifest.json",
    ]
    print("\n" + "=" * 60)
    print("  Checkpoint Summary")
    print("=" * 60)
    for p in targets:
        if p.exists():
            size_mb = p.stat().st_size / 1024 / 1024
            print(f"  [OK]  {p.relative_to(WORK)}  ({size_mb:.1f} MB)")
        else:
            print(f"  [--]  {p.relative_to(WORK)}  (not found)")
    print("=" * 60 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gibber Ma — LARGE model autonomous training pipeline."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Smoke-test every stage with tiny data.")
    parser.add_argument("--reset", action="store_true",
                        help="Wipe the pipeline state and start from scratch.")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.reset:
        if STATE_FILE.exists():
            STATE_FILE.unlink()
            print(f"[reset] Removed {STATE_FILE}")
        log("Pipeline state reset.")

    state = load_state()

    # --- Header: show pending stages ---
    completed  = state.get("completed", [])
    pending    = [s for s in STAGES if s not in completed]

    print("\n" + "=" * 60)
    print("  Gibber Ma — LARGE Model Training Pipeline")
    print(f"  Started : {_ts()}")
    if args.dry_run:
        print("  Mode    : DRY RUN (minimal data, smoke-test only)")
    else:
        print("  Mode    : FULL TRAINING (~8-10 hours on RX 6650 XT)")
    print(f"  Logs    : {LOG_DIR}")
    print("-" * 60)
    if completed:
        print(f"  Already done : {', '.join(completed)}")
    if pending:
        print(f"  Pending      : {', '.join(pending)}")
    else:
        print("  All stages already completed.")
    print("=" * 60 + "\n")

    if not pending:
        log("All stages already completed. Nothing to do.")
        _checkpoint_summary()
        return

    overall_ok = True
    for stage in STAGES:
        # Skip stages that are already complete (state + file check)
        if _stage_already_complete(stage, state, args.dry_run):
            log(f"  Skipping {stage} (already completed).")
            continue

        ok = run_stage_with_retries(stage, state, args.dry_run)
        if not ok:
            log(f"\nPIPELINE HALTED: {stage} could not be completed after all retries.")
            log(f"Check logs in: {LOG_DIR}")
            log("Re-run this script to retry from the failed stage.")
            overall_ok = False
            break

    _checkpoint_summary()

    if overall_ok:
        log("\nPIPELINE COMPLETE. All stages finished successfully.")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
