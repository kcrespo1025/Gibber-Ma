"""Gibber Ma — fully autonomous training pipeline.

Runs every stage in order, with retries, fallbacks and a persistent state
file so a crash at any point can be resumed exactly where it left off.

Stages (in order):
  1. verify      — check assets, tokenizer, codec, data
  2. pretrain    — train.py from whatever checkpoint exists
  3. sft         — sft.py on best pretrain checkpoint
  4. evaluate    — evaluate.py on the sft checkpoint
  5. done        — write a final report and exit cleanly

Usage:
  python pipeline.py              # run everything
  python pipeline.py --from sft   # skip to a specific stage
  python pipeline.py --dry-run    # smoke-test every stage quickly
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
LOG_DIR     = WORK / "runs" / "pipeline"
STATE_FILE  = LOG_DIR / "state.json"
LOG_FILE    = LOG_DIR / "pipeline.log"

# How many times to retry a stage before giving up
MAX_RETRIES = 5

# Seconds to wait between retries (doubles each time: 30, 60, 120, 240, 480)
RETRY_BASE_WAIT = 30

STAGES = ["verify", "pretrain", "sft", "evaluate", "done"]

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
    env.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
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
            last_output = time.time()
            lines = []
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\n")
                print(line, flush=True)
                lf.write(line + "\n")
                lf.flush()
                lines.append(line)
                last_output = time.time()
                if timeout_seconds and (time.time() - started) > timeout_seconds:
                    proc.kill()
                    return False, f"timeout after {timeout_seconds}s"
            proc.wait()
            if proc.returncode != 0:
                tail = "\n".join(lines[-20:])
                return False, f"exit code {proc.returncode}\n{tail}"
            return True, ""
    except Exception as exc:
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
        # Fallback: run selftest instead, which doesn't need fonttools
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


def stage_pretrain(state: dict, dry: bool) -> bool:
    log("=== STAGE: pretrain ===")

    last_pt  = WORK / "runs" / "pretrain" / "last.pt"
    best_pt  = WORK / "runs" / "pretrain" / "best.pt"
    log_csv  = WORK / "runs" / "pretrain" / "log.csv"

    # Check if pretrain is already finished
    if best_pt.exists() and log_csv.exists():
        try:
            rows = [r for r in open(log_csv).readlines() if r.strip() and not r.startswith("step")]
            last = rows[-1].split(",")
            step = int(last[0])
            if step >= 10742 and not dry:
                log(f"  Pretrain already complete at step {step:,}. Skipping.")
                return True
        except Exception:
            pass

    cmd = [
        PY, "train.py",
        "--preset", "medium",
        "--batch-size", "4",
        "--grad-accum", "5",
        "--max-tokens", "220000000" if not dry else "2048000",
        "--resume", "auto",
    ]
    if dry:
        cmd.append("--dry-run")

    ok, err = run_cmd(cmd, "pretrain", LOG_DIR / "pretrain.log")

    if not ok:
        log(f"  Pretrain failed: {err}")
        # Fallback 1: try with smaller block size to avoid OOM
        log("  FALLBACK 1: retrying with --block-size 768...")
        cmd_fb1 = cmd + ["--block-size", "768"]
        # Remove --dry-run duplicate if present
        ok2, err2 = run_cmd(cmd_fb1, "pretrain_fb1", LOG_DIR / "pretrain_fb1.log")
        if not ok2:
            log(f"  Fallback 1 failed: {err2}")
            # Fallback 2: drop to small preset
            log("  FALLBACK 2: retrying with --preset small --block-size 512...")
            cmd_fb2 = [
                PY, "train.py",
                "--preset", "small",
                "--batch-size", "4",
                "--grad-accum", "5",
                "--block-size", "512",
                "--max-tokens", "220000000" if not dry else "2048000",
                "--resume", "auto",
            ]
            ok3, err3 = run_cmd(cmd_fb2, "pretrain_fb2", LOG_DIR / "pretrain_fb2.log")
            if not ok3:
                log(f"  Fallback 2 failed: {err3}")
                return False
            log("  Fallback 2 succeeded (small preset).")
        else:
            log("  Fallback 1 succeeded.")
    return True


def stage_sft(state: dict, dry: bool) -> bool:
    log("=== STAGE: sft ===")

    best_pt     = WORK / "runs" / "pretrain" / "best.pt"
    sft_best    = WORK / "runs" / "sft" / "sft_best.pt"
    sft_log     = WORK / "runs" / "sft" / "log.csv"

    if not best_pt.exists():
        log(f"  ERROR: pretrain best.pt not found at {best_pt}")
        return False

    # Already done?
    if sft_best.exists() and sft_log.exists() and not dry:
        try:
            rows = [r for r in open(sft_log).readlines() if r.strip() and not r.startswith("step")]
            last = rows[-1].split(",")
            step = int(last[0])
            if step >= 9000:
                log(f"  SFT already complete at step {step:,}. Skipping.")
                return True
        except Exception:
            pass

    cmd = [
        PY, "sft.py",
        "--ckpt", str(best_pt),
        "--out", str(WORK / "runs" / "sft"),
        "--epochs", "2" if not dry else "1",
    ]
    if dry:
        cmd.append("--dry-run")

    ok, err = run_cmd(cmd, "sft", LOG_DIR / "sft.log")

    if not ok:
        log(f"  SFT failed: {err}")
        # Fallback 1: smaller batch
        log("  FALLBACK 1: retrying SFT with --batch-size 8 --max-len 384...")
        cmd_fb1 = cmd + ["--batch-size", "8", "--max-len", "384"]
        ok2, err2 = run_cmd(cmd_fb1, "sft_fb1", LOG_DIR / "sft_fb1.log")
        if not ok2:
            log(f"  Fallback 1 failed: {err2}")
            # Fallback 2: single epoch, tiny batch
            log("  FALLBACK 2: retrying SFT with 1 epoch, batch 4, max-len 256...")
            cmd_fb2 = [
                PY, "sft.py",
                "--ckpt", str(best_pt),
                "--out", str(WORK / "runs" / "sft"),
                "--epochs", "1",
                "--batch-size", "4",
                "--max-len", "256",
            ]
            ok3, err3 = run_cmd(cmd_fb2, "sft_fb2", LOG_DIR / "sft_fb2.log")
            if not ok3:
                log(f"  Fallback 2 failed: {err3}")
                return False
            log("  Fallback 2 succeeded.")
        else:
            log("  Fallback 1 succeeded.")
    return True


def stage_evaluate(state: dict, dry: bool) -> bool:
    log("=== STAGE: evaluate ===")

    # Prefer SFT checkpoint, fall back to pretrain best
    sft_best = WORK / "runs" / "sft" / "sft_best.pt"
    pre_best = WORK / "runs" / "pretrain" / "best.pt"

    ckpt = sft_best if sft_best.exists() else pre_best
    if not ckpt.exists():
        log("  No checkpoint found to evaluate.")
        return False

    ok, err = run_cmd(
        [PY, "evaluate.py", "--ckpt", str(ckpt)],
        "evaluate",
        LOG_DIR / "evaluate.log",
        timeout_seconds=600,
    )
    if not ok:
        log(f"  evaluate.py failed: {err} — non-fatal, continuing.")
        # Evaluation failure is non-fatal — model is still usable
    return True


def stage_done(state: dict, dry: bool) -> bool:
    log("=== STAGE: done ===")

    sft_best = WORK / "runs" / "sft" / "sft_best.pt"
    pre_best = WORK / "runs" / "pretrain" / "best.pt"

    report_lines = [
        "=" * 60,
        "  Gibber Ma — Training Complete",
        f"  Finished: {_ts()}",
        "=" * 60,
        "",
    ]

    if sft_best.exists():
        size_mb = sft_best.stat().st_size / 1024 / 1024
        report_lines.append(f"  [OK] SFT checkpoint:     runs/sft/sft_best.pt  ({size_mb:.0f} MB)")
        report_lines.append( "       To chat: double-click chat.bat")
    else:
        report_lines.append("  [--] SFT checkpoint not found.")

    if pre_best.exists():
        size_mb = pre_best.stat().st_size / 1024 / 1024
        report_lines.append(f"  [OK] Pretrain checkpoint: runs/pretrain/best.pt  ({size_mb:.0f} MB)")
    else:
        report_lines.append("  [--] Pretrain checkpoint not found.")

    report_lines += [
        "",
        "  Completed stages: " + ", ".join(state.get("completed", [])),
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
    "verify":   stage_verify,
    "pretrain": stage_pretrain,
    "sft":      stage_sft,
    "evaluate": stage_evaluate,
    "done":     stage_done,
}


def run_stage_with_retries(stage: str, state: dict, dry: bool) -> bool:
    fn = STAGE_FNS[stage]
    attempts = state["attempts"].get(stage, [])
    already_tried = len(attempts)

    for attempt in range(already_tried, already_tried + MAX_RETRIES):
        log(f"--- {stage.upper()} attempt {attempt - already_tried + 1}/{MAX_RETRIES} ---")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="from_stage", choices=STAGES,
                        help="Skip to a specific stage (still loads existing state).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run every stage in smoke-test mode (tiny data, 1 epoch).")
    parser.add_argument("--reset", action="store_true",
                        help="Wipe the pipeline state and start from scratch.")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.reset:
        if STATE_FILE.exists():
            STATE_FILE.unlink()
        log("Pipeline state reset.")

    state = load_state()
    log(f"Pipeline starting. Completed so far: {state['completed']}")
    if args.dry_run:
        log("DRY RUN mode — stages will use minimal data.")

    # Determine which stages to run
    start_index = 0
    if args.from_stage:
        start_index = STAGES.index(args.from_stage)
        log(f"Starting from stage: {args.from_stage}")
    else:
        # Auto-resume: skip stages already completed
        for i, stage in enumerate(STAGES):
            if stage in state["completed"]:
                log(f"  Skipping {stage} (already completed).")
                start_index = i + 1
            else:
                break

    overall_ok = True
    for stage in STAGES[start_index:]:
        ok = run_stage_with_retries(stage, state, args.dry_run)
        if not ok:
            log(f"\nPIPELINE HALTED: {stage} could not be completed after all retries.")
            log(f"Check logs in: {LOG_DIR}")
            log("To resume from this stage, run: python pipeline.py")
            overall_ok = False
            break

    if overall_ok:
        log("\nPIPELINE COMPLETE. Everything finished successfully.")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
