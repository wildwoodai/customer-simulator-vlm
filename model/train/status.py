"""Live training progress & ETA checker for CustomerVLM SFT + DPO (reads mlx_vlm native JSONL)."""

from __future__ import annotations

import json
from pathlib import Path

from customerlm.config import ARTIFACTS_DIR


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def summarize(label: str, progress_path: Path, default_total: int) -> None:
    if not progress_path.exists():
        print(f"[{label}] Not started yet")
        return
    rows = [json.loads(l) for l in progress_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        print(f"[{label}] Initializing…")
        return

    # Slice from the latest "start" event so earlier test runs never pollute ETA
    start_idx = 0
    for idx, r in enumerate(rows):
        if r.get("event") == "start":
            start_idx = idx
    run_rows = rows[start_idx:]
    start_ev = run_rows[0]
    total = int(start_ev.get("iters") or default_total)

    train_evs = [r for r in run_rows if r.get("event") in ("train", "end")]
    val_evs = [r for r in run_rows if r.get("event") == "validation"]
    ended = any(r.get("event") == "end" for r in run_rows)

    if not train_evs:
        print(f"[{label}]   0.0%  (0/{total})  Loading model / compiling first batch…")
        return

    latest = train_evs[-1]
    step = int(latest.get("iteration") or 0)
    pct = round(float(latest.get("progress", step / max(1, total))) * 100.0, 1)
    loss = latest.get("train_loss")
    elapsed = latest.get("elapsed_time")
    remaining = latest.get("remaining_time")
    peak_mem = latest.get("peak_memory")
    extra = ""
    if val_evs:
        v = val_evs[-1]
        if v.get("val_loss") is not None:
            extra += f"  val_loss={v['val_loss']:.3f}"
        if v.get("val_reward_accuracy") is not None:
            extra += f"  val_acc={v['val_reward_accuracy']*100:.0f}%"

    status_tag = "DONE" if ended else f"ETA={fmt_duration(remaining) if remaining is not None else 'calculating…'}"
    loss_str = f"{loss:.3f}" if isinstance(loss, (int, float)) else "n/a"
    mem_str = f"  mem={peak_mem:.1f}GB" if isinstance(peak_mem, (int, float)) else ""
    el_str = fmt_duration(elapsed) if isinstance(elapsed, (int, float)) else "n/a"

    print(f"[{label}] {pct:5.1f}%  (step {step}/{total})  loss={loss_str}{extra}{mem_str}  elapsed={el_str}  {status_tag}")


def main() -> None:
    summarize("Stage 1 · SFT", ARTIFACTS_DIR / "adapters" / "sft" / "train_progress.jsonl", 400)
    summarize("Stage 2 · DPO", ARTIFACTS_DIR / "adapters" / "dpo" / "dpo_progress.jsonl", 160)
    fused = ARTIFACTS_DIR / "customervlm-7b-mlx"
    print(f"[Fused Export] {'READY -> ' + str(fused) if fused.exists() and any(fused.iterdir()) else 'Pending'}")


if __name__ == "__main__":
    main()
