"""Print a plain-English training progress report."""
import os, sys

WORK = os.path.dirname(os.path.abspath(__file__))

def tail(path, n):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return "".join(lines[-n:])

def file_mb(path):
    if not os.path.exists(path):
        return None
    return os.path.getsize(path) / 1024 / 1024

print("=" * 60)
print("  Gibber Ma - Progress Report")
print("=" * 60)

# --- pretrain stdout ---
pt_log = os.path.join(WORK, "runs", "pretrain", "train_stdout.txt")
t = tail(pt_log, 25)
if t:
    print("\n[Pretrain - last 25 lines]")
    print(t)
else:
    print("\n[Pretrain] No output log found yet.")

# --- pretrain csv for quick step count ---
csv_path = os.path.join(WORK, "runs", "pretrain", "log.csv")
if os.path.exists(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        rows = [r for r in f.readlines() if r.strip() and not r.startswith("step")]
    if rows:
        last = rows[-1].split(",")
        try:
            step = int(last[0])
            print(f"  --> Last logged step: {step:,} / 10,742  ({step/10742*100:.1f}%)")
        except Exception:
            pass

# --- SFT stdout ---
sft_log = os.path.join(WORK, "runs", "sft", "sft_stdout.txt")
t = tail(sft_log, 10)
if t:
    print("\n[SFT - last 10 lines]")
    print(t)
else:
    print("\n[SFT] Not started yet.")

# --- checkpoint files ---
print("\n[Checkpoints]")
files = {
    "runs/pretrain/best.pt":  "pretrain best  (saved on new val loss record)",
    "runs/pretrain/last.pt":  "pretrain last  (saved every 500 steps)",
    "runs/sft/sft_best.pt":   "SFT best       <-- ready to chat when this exists!",
}
for rel, label in files.items():
    full = os.path.join(WORK, rel)
    mb = file_mb(full)
    if mb is not None:
        print(f"  [OK]  {rel}  ({mb:.0f} MB)  {label}")
    else:
        print(f"  [--]  {rel}  (not saved yet)")

print("\n" + "=" * 60)
