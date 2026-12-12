#!/usr/bin/env python3
"""What a play.log says about where the frame time goes (design/PERF-RESEARCH.md, section 1).

Usage: neo_perf_report.py <play.log> [...] [--json] [--draws N]

Reads the GPU layer's periodic lines of one run, in the world only (5 s windows with N draws a frame or
more, 1500 unless --draws says otherwise), from a Neo or a regular build's log:
  the frame line        fps, ms a frame, "ms preparing" (the one submitting thread), "ms on the GPU" (that
                        thread standing, waiting for the card), draws a frame, the card's busy share
  times between presents  99th percentile and the change from one to the next
  card memory           the system's budget and the use of the card's own memory, the PC's shared memory
  Reflex                how long the title's update thread was held before a tick
  streamed memory       the pager's refusals a minute
  pipelines             draws that waited for their pipeline in play; the start's time for the kept ones
and says which of these limits the run. It is a reading of counters, not a profile: a window is called
card-limited only where a thread of ours stood waiting for the card. The frame line's "busy" share counts
every moment a host queue holds work of ours, also while that queue stands at a wait for the other one, so
a high share alone decides nothing; the verdict says so instead of guessing.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Sequence

ANSI = re.compile(r"\x1b\[[0-9;]*m")
FRAME = re.compile(
    r"([\d.]+) fps, ([\d.]+) ms/frame \(([\d.]+) ms preparing: copies [\d.]+ ms [\d.]+ MB; "
    r"([\d.]+) ms on the GPU; [\d.]+ ms copying back [\d.]+ MB\), (\d+) draws/frame(.*)"
)
BUSY = re.compile(r"the card about (\d+)% busy")
PRESENTS = re.compile(
    r"times between presents over \d+ frames: shortest [\d.]+ ms, median ([\d.]+), 95th percentile [\d.]+, "
    r"99th ([\d.]+), longest ([\d.]+)(?:; change from one to the next: median [\d.]+ ms, 95th percentile ([\d.]+))?"
)
MEMORY = re.compile(
    r"card's own in use (\d+) MB of a budget of (\d+) MB, the PC's shared with the card in use (\d+) MB"
)
REFLEX = re.compile(r"Reflex: \d+ sleeps before a game tick since the last line, ([\d.]+) ms on average")
PAGER = re.compile(r"streamed memory: (\d+) refusals of [\d.]+ MB in all .*? in the last 60 s")
WAIT = re.compile(r"waited for its pipeline in play ms=(\d+)")
BUILD = re.compile(r"larp build (\S+)")
ADAPTER = re.compile(r"selected high-performance adapter adapter=\"?(.+?)\"? vendor=")
QUEUED = re.compile(r"^(\S+?)Z? .*creations in earlier runs are queued listed=(\d+)")
MADE = re.compile(r"^(\S+?)Z? .*every queued one is made.*?loaded_with_blob=(\d+).*?workers_making_s=([\d.]+)")
# Pipelines the start compiled for want of a blob (a first start, a new driver); older logs do not say it.
COMPILED = re.compile(r"created_without_blob=(\d+)")
STAMP = re.compile(r"T(\d+):(\d+):([\d.]+)")

# A window is card-limited where a thread of ours stood this share of the frame waiting for the card.
STOOD = 0.10
# Below this busy share the card had nothing of ours queued for a good part of the frame.
IDLE_BUSY = 75


def percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def seconds(stamp: str) -> float | None:
    m = STAMP.search(stamp)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None


def analyze(log_text: str, draws: int = 1500) -> dict:
    """A JSON-serializable summary of one log's in-world windows, with its findings."""
    windows: list[dict] = []
    pending = None  # the presents line comes before the frame line it belongs to
    refusals: list[int] = []
    waits: list[int] = []
    build = adapter = None
    queued_at = start = None
    heap_line = perf_lines = 0
    for raw in log_text.splitlines():
        line = ANSI.sub("", raw)
        if build is None and (m := BUILD.search(line)):
            build = m.group(1)
        if adapter is None and (m := ADAPTER.search(line)):
            adapter = m.group(1)
        if line.startswith("nvidia") and "shader heap" in line:
            heap_line += 1
        if "larp::perf" in line:
            perf_lines += 1
        if m := PRESENTS.search(line):
            pending = (float(m.group(2)), float(m.group(4)) if m.group(4) else None, float(m.group(1)))
            continue
        if m := FRAME.search(line):
            busy = BUSY.search(m.group(6))
            windows.append(
                {
                    "fps": float(m.group(1)),
                    "ms": float(m.group(2)),
                    "preparing": float(m.group(3)),
                    "stood": float(m.group(4)),
                    "draws": int(m.group(5)),
                    "busy": int(busy.group(1)) if busy else None,
                    "p99": pending[0] if pending else None,
                    "step95": pending[1] if pending else None,
                    "hold": None,
                    "use": None,
                    "budget": None,
                    "shared": None,
                }
            )
            pending = None
            continue
        if m := QUEUED.search(line):
            queued_at = seconds(m.group(1))
            continue
        if (m := MADE.search(line)) and start is None:
            at = seconds(m.group(1))
            blobs = int(m.group(2))
            compiled = int(c.group(1)) if (c := COMPILED.search(line)) else 0
            worker_ms = 1000 * float(m.group(3))
            start = {
                "seconds": round(at - queued_at, 1) if at is not None and queued_at is not None else None,
                "loaded_with_blob": blobs,
                "created_without_blob": compiled,
                # The workers' time is the blobs' alone only when nothing was compiled beside them.
                "worker_ms_per_blob": round(worker_ms / blobs, 1) if blobs and not compiled else None,
                "worker_ms_per_pipeline": round(worker_ms / (blobs + compiled), 1) if blobs + compiled else None,
            }
            continue
        if m := PAGER.search(line):
            refusals.append(int(m.group(1)))
            continue
        if m := WAIT.search(line):
            waits.append(int(m.group(1)))
            continue
        if not windows:
            continue
        if m := MEMORY.search(line):
            windows[-1].update(use=int(m.group(1)), budget=int(m.group(2)), shared=int(m.group(3)))
        elif m := REFLEX.search(line):
            windows[-1]["hold"] = float(m.group(1))

    world = [w for w in windows if w["draws"] >= draws]

    def column(key: str) -> list[float]:
        return [w[key] for w in world if w[key] is not None]

    def limited(w: dict) -> bool:
        return w["stood"] >= STOOD * w["ms"] or (w["hold"] or 0.0) >= STOOD * w["ms"]

    def share(count: int) -> int:
        return round(100 * count / len(world)) if world else 0

    with_memory = [w for w in world if w["budget"]]
    over = [w for w in with_memory if w["use"] >= w["budget"]]
    result = {
        "build": build,
        "adapter": adapter,
        "windows": len(windows),
        "in_world": len(world),
        "fps_median": percentile(column("fps"), 0.5),
        "fps_p10": percentile(column("fps"), 0.1),
        "frame_ms_median": percentile(column("ms"), 0.5),
        "draws_median": percentile(column("draws"), 0.5),
        "preparing_ms_median": percentile(column("preparing"), 0.5),
        "preparing_share_pct": percentile([100 * w["preparing"] / w["ms"] for w in world if w["ms"]], 0.5),
        "stood_ms_median": percentile(column("stood"), 0.5),
        "reflex_hold_ms_median": percentile(column("hold"), 0.5),
        "busy_pct_median": percentile(column("busy"), 0.5),
        "card_limited_pct": share(sum(1 for w in world if limited(w))),
        "present_p99_ms_median": percentile(column("p99"), 0.5),
        "present_step_p95_ms_median": percentile(column("step95"), 0.5),
        "budget_low_mb": min((w["budget"] for w in with_memory), default=None),
        "use_high_mb": max((w["use"] for w in with_memory), default=None),
        "shared_high_mb": max((w["shared"] for w in with_memory), default=None),
        "over_budget_pct": round(100 * len(over) / len(with_memory)) if with_memory else None,
        "pager_refusals_a_minute_median": percentile(refusals, 0.5),
        "pager_refusals_a_minute_most": max(refusals, default=None),
        "pipeline_waits_in_play": len(waits),
        "pipeline_wait_longest_ms": max(waits, default=None),
        "start": start,
        "shader_heap_line": bool(heap_line),
        "perf_lines": perf_lines,
        "findings": [],
    }

    def finding(code: str, message: str) -> None:
        result["findings"].append({"code": code, "message": message})

    if not world:
        finding("NO_WORLD_WINDOWS", "No 5 s window in the world: nothing to say about frame time.")
        return result
    busy = result["busy_pct_median"]
    if result["card_limited_pct"] >= 50:
        finding(
            "CARD_LIMITED",
            f"In {result['card_limited_pct']}% of the windows a thread stood {round(STOOD * 100)}% of the frame "
            "or more waiting for the card (the submitting thread, or the update thread held by Reflex).",
        )
    elif busy is not None and busy < IDLE_BUSY:
        finding(
            "CPU_CHAIN_LIMITED",
            f"The card had nothing of ours queued {100 - round(busy)}% of the frame and nothing stood waiting "
            "for it: the limit is the title's threads and the submitting thread "
            f"(preparing is {round(result['preparing_share_pct'])}% of the frame). LARP_PERF_LOG=1 names the thread.",
        )
    else:
        finding(
            "UNDECIDED",
            "Nothing of ours stood waiting for the card in most windows, yet a host queue held work most of "
            "the frame"
            + (f" ({round(busy)}%)" if busy is not None else " (no card clock in this log)")
            + ": the counters cannot tell card work from queues waiting for each other. "
            "LARP_CARD_TIMES=1 with LARP_LOG=info,larp_gpu::host=debug says which.",
        )
    if result["over_budget_pct"] is not None and result["over_budget_pct"] >= 10:
        finding(
            "OVER_CARD_BUDGET",
            f"The card's own memory was at or over the system's budget in {result['over_budget_pct']}% of the "
            f"windows (use up to {result['use_high_mb']} MB, budget down to {result['budget_low_mb']} MB): "
            "the system moves the excess to the PC's memory.",
        )
    if refusals and result["pager_refusals_a_minute_median"] >= 1_000_000:
        finding(
            "PAGER_SPIN",
            f"The pager refused {result['pager_refusals_a_minute_median'] / 1e6:.1f} million requests a minute "
            f"(median; most {result['pager_refusals_a_minute_most'] / 1e6:.1f} million): a title thread retries "
            "at once on a lock.",
        )
    if waits:
        finding(
            "PIPELINE_WAITS",
            f"{len(waits)} draws or dispatches waited 250 ms or more for their pipeline in play, "
            f"the longest {max(waits)} ms.",
        )
    if start and start["worker_ms_per_blob"] is not None and start["loaded_with_blob"] >= 1000 \
            and start["worker_ms_per_blob"] >= 100:
        finding(
            "SLOW_PIPELINE_LOADS",
            f"The start made {start['loaded_with_blob']} pipelines from their blobs at "
            f"{start['worker_ms_per_blob']} ms of worker time each (30 to 50 is usual): the driver's own cache "
            "or shader heap, or the drive.",
        )
    return result


def render_text(report: dict) -> str:
    def n(value, unit: str = "") -> str:
        return "-" if value is None else f"{value:g}{unit}"

    lines = [
        f"build {report['build'] or '?'}, card {report['adapter'] or '?'}: "
        f"{report['in_world']} of {report['windows']} windows in the world"
    ]
    if report["in_world"]:
        lines += [
            f"  fps median {n(report['fps_median'])}, 10th percentile {n(report['fps_p10'])}; "
            f"{n(report['frame_ms_median'], ' ms')} a frame at {n(report['draws_median'])} draws",
            f"  preparing {n(report['preparing_ms_median'], ' ms')} ({n(round(report['preparing_share_pct']), '%')} "
            f"of the frame); the submitting thread stood {n(report['stood_ms_median'], ' ms')} waiting for the "
            f"card; Reflex held the update thread {n(report['reflex_hold_ms_median'], ' ms')}; "
            f"card busy {n(report['busy_pct_median'], '%')}",
            f"  between presents: 99th percentile {n(report['present_p99_ms_median'], ' ms')}, change to the "
            f"next 95th percentile {n(report['present_step_p95_ms_median'], ' ms')}",
            f"  card memory: budget down to {n(report['budget_low_mb'], ' MB')}, use up to "
            f"{n(report['use_high_mb'], ' MB')}, over in {n(report['over_budget_pct'], '%')} of the windows; "
            f"shared up to {n(report['shared_high_mb'], ' MB')}",
        ]
    start = report["start"]
    if start:
        if start["created_without_blob"]:
            lines.append(
                f"  start: {n(start['seconds'], ' s')} for the queued pipelines, {start['loaded_with_blob']} from "
                f"blobs and {start['created_without_blob']} compiled, {n(start['worker_ms_per_pipeline'], ' ms')} "
                "of worker time each"
            )
        else:
            lines.append(
                f"  start: {n(start['seconds'], ' s')} for the queued pipelines, {start['loaded_with_blob']} from "
                f"blobs at {n(start['worker_ms_per_blob'], ' ms')} of worker time each"
            )
    for finding in report["findings"]:
        lines.append(f"  [{finding['code']}] {finding['message']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="one JSON list instead of text")
    parser.add_argument("--draws", type=int, default=1500, help="draws a frame from which a window is in the world")
    args = parser.parse_args(argv)
    reports = []
    for path in args.logs:
        report = analyze(path.read_text(encoding="utf-8", errors="replace"), args.draws)
        report["log"] = path.name
        reports.append(report)
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        print("\n".join(f"{r['log']}\n{render_text(r)}" for r in reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())
