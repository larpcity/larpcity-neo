import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "neo_perf_report.py"

# The tool is a script in tools/, not a package: loaded by its path, so that the test runs from any folder
# (unittest, pytest) and no import here depends on a search path a checker does not know.
_spec = importlib.util.spec_from_file_location("neo_perf_report", TOOL)
assert _spec is not None and _spec.loader is not None
_tool = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _tool
_spec.loader.exec_module(_tool)
analyze = _tool.analyze
render_text = _tool.render_text


def window(fps, ms, preparing, stood, draws, busy=None, hold=None, use=None, budget=None, p99=40.0, step=8.0):
    """The lines of one 5 s window, in the order the layer writes them."""
    tail = f"; the card about {busy}% busy" if busy is not None else ""
    lines = [
        f"2026-12-09T03:39:34.9Z  INFO larp_gpu::host: times between presents over 136 frames: shortest 26.1 ms, "
        f"median 36.5, 95th percentile 48.0, 99th {p99}, longest 52.3; change from one to the next: median 3.4 ms, "
        f"95th percentile {step}, largest 21.7",
        f"2026-12-09T03:39:34.9Z  INFO larp_gpu::host: {fps} fps, {ms} ms/frame ({preparing} ms preparing: copies "
        f"0.1 ms 0.2 MB; {stood} ms on the GPU; 0.1 ms copying back 0.0 MB), {draws} draws/frame; dropped per "
        f"frame: 0 without a host pipeline (0 being made), 0 indirect executions{tail}",
    ]
    if budget is not None:
        lines.append(
            f"2026-12-09T03:39:34.9Z  INFO larp_gpu::host:   card memory, the system's count: the card's own in use "
            f"{use} MB of a budget of {budget} MB, the PC's shared with the card in use 900 MB of 15588 MB"
        )
    if hold is not None:
        lines.append(
            f"2026-12-09T03:39:35.0Z  INFO larp_gpu::reflex:   Reflex: 95 sleeps before a game tick since the last "
            f"line, {hold} ms on average, the longest 44.0 ms"
        )
    return "\n".join(lines) + "\n"


def codes(report):
    return [f["code"] for f in report["findings"]]


def phase(was_raised):
    """The line LARP_OPT_RECORD_PRIORITY=ab writes after a frame line (patch upstream-open/0207)."""
    was, now = ("raised", "as the title made them") if was_raised else ("as the title made them", "raised")
    return (
        f"2026-12-09T03:39:35.0Z  INFO larp_gpu::list: recording threads (LARP_OPT_RECORD_PRIORITY=ab): {was} over "
        f"the frames of the line above, {now} from now\n"
    )


class NeoPerfReportTests(unittest.TestCase):
    def test_menu_windows_are_left_out(self):
        report = analyze(window(60.0, 16.6, 0.1, 0.0, 12) * 5)
        self.assertEqual(report["windows"], 5)
        self.assertEqual(report["in_world"], 0)
        self.assertEqual(codes(report), ["NO_WORLD_WINDOWS"])

    def test_a_thread_standing_for_the_card_is_card_limited(self):
        log = "larp build neo-t2 (d14fdd0)\n" + window(20.0, 50.0, 8.0, 9.0, 6000, busy=99) * 6
        report = analyze(log)
        self.assertEqual(report["build"], "neo-t2")
        self.assertEqual(report["card_limited_pct"], 100)
        self.assertEqual(codes(report), ["CARD_LIMITED"])

    def test_reflex_holding_the_update_thread_is_card_limited(self):
        report = analyze(window(19.0, 52.0, 8.0, 0.5, 6000, busy=98, hold=30.0) * 4)
        self.assertIn("CARD_LIMITED", codes(report))

    def test_an_idle_card_with_nothing_standing_is_the_cpu_chain(self):
        report = analyze(window(29.1, 34.4, 8.3, 0.0, 8700, busy=60, hold=0.0) * 4)
        self.assertEqual(codes(report), ["CPU_CHAIN_LIMITED"])
        self.assertEqual(round(report["preparing_share_pct"]), 24)

    def test_a_busy_card_with_nothing_standing_is_not_called_card_limited(self):
        report = analyze(window(27.6, 36.2, 7.2, 0.0, 4300, busy=95, hold=0.0) * 4)
        self.assertEqual(codes(report), ["UNDECIDED"])
        self.assertIn("LARP_CARD_TIMES=1", report["findings"][0]["message"])

    def test_a_log_without_the_card_clock_is_undecided_and_says_so(self):
        report = analyze(window(26.8, 37.4, 4.3, 0.1, 4870) * 4)
        self.assertEqual(codes(report), ["UNDECIDED"])
        self.assertIn("no card clock", report["findings"][0]["message"])

    def test_use_over_the_budget_is_reported_with_its_figures(self):
        log = window(20.2, 49.6, 7.3, 8.1, 6500, busy=99, use=6822, budget=6662) * 9 + window(
            21.0, 47.0, 7.0, 8.0, 6500, busy=99, use=6230, budget=6647
        )
        report = analyze(log)
        self.assertEqual(report["over_budget_pct"], 90)
        self.assertEqual((report["budget_low_mb"], report["use_high_mb"]), (6647, 6822))
        self.assertIn("OVER_CARD_BUDGET", codes(report))

    def test_pager_refusals_and_pipeline_waits(self):
        log = (
            window(27.0, 37.0, 7.0, 0.0, 4500, busy=95)
            + "2026-12-09T03:38:01.6Z  INFO larp_gpu::pager: streamed memory: 5461320 refusals of 1381286.4 MB in "
            "all for the title's budget and 0 of 0.0 MB for room in the arena in the last 60 s (in use 2407.0 MB of "
            "a 2407.0 MB budget, automatic for this card's memory)\n"
            "2026-12-09T03:24:55.1Z  INFO larp_gpu::pager: streamed memory: 277333 refusals of 41149.2 MB in all "
            "for the title's budget and 0 of 0.0 MB for room in the arena since the start (in use 2407.0 MB)\n"
            "2026-12-09T03:31:07.4Z  INFO larp_gpu::pipeline::make: pipeline: a draw or dispatch waited for its "
            "pipeline in play ms=680 made_by_this_thread=true compute=false\n"
        )
        report = analyze(log)
        self.assertEqual(report["pager_refusals_a_minute_median"], 5461320)
        self.assertEqual((report["pipeline_waits_in_play"], report["pipeline_wait_longest_ms"]), (1, 680))
        self.assertIn("PAGER_SPIN", codes(report))
        self.assertIn("PIPELINE_WAITS", codes(report))

    def test_the_start_s_pipeline_loads(self):
        log = (
            "2026-12-09T03:22:31.557891Z  INFO larp_gpu::pipeline::make: pipelines: those of the title's creations "
            "in earlier runs are queued listed=88567 queued=88567 ms=1261\n"
            "2026-12-09T03:24:27.221289Z  INFO larp_gpu::pipeline::make: pipelines: every queued one is made, the "
            "title gets its input made=89041 resident_graphics=3539 loaded_with_blob=6221 skipped_with_blob=82820 "
            "translating_s=181.8 waiting_for_translations_s=67.6 workers_making_s=1348.5 pipeline_queue_peak=88430\n"
            + window(19.0, 52.0, 8.0, 0.7, 5900, busy=98)
        )
        report = analyze(log)
        self.assertEqual(report["start"], {"seconds": 115.7, "loaded_with_blob": 6221, "worker_ms_per_blob": 216.8})
        self.assertIn("SLOW_PIPELINE_LOADS", codes(report))
        self.assertFalse(report["shader_heap_line"])

    def test_colour_codes_of_the_regular_build_are_removed(self):
        plain = window(27.0, 37.0, 7.0, 0.0, 4500, busy=60)
        coloured = plain.replace(" INFO ", " \x1b[32m INFO\x1b[0m ").replace("larp_gpu::host:", "\x1b[2mlarp_gpu::host\x1b[0m\x1b[2m:\x1b[0m")
        self.assertEqual(analyze(coloured)["in_world"], 1)

    def test_a_log_without_an_ab_switch_has_no_ab(self):
        report = analyze(window(29.1, 34.4, 8.3, 0.0, 8700, busy=60) * 4)
        self.assertIsNone(report["ab"])
        self.assertNotIn("A/B", render_text(report))

    def test_an_ab_run_is_scored_by_phase_and_by_adjacent_pairs(self):
        # Raised first (the patch starts raised), then alternating: the switch costs 3 ms, and the run slows
        # by 0.5 ms a window. Pairs with a first see 3.5, those with b first 2.5; their mean is the 3.
        log = ""
        for k in range(8):
            raised = k % 2 == 0
            ms = (30.0 if raised else 33.0) + 0.5 * k
            log += window(round(1000 / ms, 1), ms, 4.0, 0.0, 6000, busy=80) + phase(raised)
        report = analyze(log)
        ab = report["ab"]
        self.assertEqual(ab["switch"], "LARP_OPT_RECORD_PRIORITY")
        self.assertEqual((ab["a"], ab["b"]), ("raised", "as the title made them"))
        self.assertEqual((ab["phases"]["raised"]["windows"], ab["phases"]["as the title made them"]["windows"]), (4, 4))
        self.assertEqual(ab["pairs"], 7)
        self.assertAlmostEqual(ab["pair_ms_diff_a_first_median"], 3.5)
        self.assertAlmostEqual(ab["pair_ms_diff_b_first_median"], 2.5)
        self.assertAlmostEqual(ab["pair_ms_diff"], 3.0)
        self.assertEqual(ab["pair_draws_diff_median"], 0)
        self.assertEqual(ab["pairs_b_faster_pct"], 0)
        text = render_text(report)
        self.assertIn("A/B of LARP_OPT_RECORD_PRIORITY", text)
        self.assertIn("7 adjacent pairs, b minus a: +3.00 ms a frame (median with a first +3.50, with b first +2.50", text)

    def test_ab_pairs_skip_windows_out_of_the_world(self):
        # A menu window between two of the world breaks the pair; the next two in the world make one.
        log = (
            window(33.0, 30.0, 4.0, 0.0, 6000) + phase(True)
            + window(60.0, 16.7, 0.6, 0.0, 90) + phase(False)
            + window(33.0, 30.0, 4.0, 0.0, 6000) + phase(True)
            + window(31.0, 32.0, 4.0, 0.0, 6000) + phase(False)
        )
        ab = analyze(log)["ab"]
        self.assertEqual(ab["pairs"], 1)
        self.assertEqual(ab["phases"]["as the title made them"]["windows"], 1)
        self.assertAlmostEqual(ab["pair_ms_diff"], 2.0)
        self.assertIsNone(ab["pair_ms_diff_b_first_median"])

    def test_text_and_cli_json(self):
        log_text = window(29.1, 34.4, 8.3, 0.0, 8700, busy=60) * 2
        self.assertIn("[CPU_CHAIN_LIMITED]", render_text(analyze(log_text)))
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "play.log"
            log.write_text(log_text, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(TOOL), str(log), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed[0]["log"], "play.log")
        self.assertEqual(parsed[0]["findings"][0]["code"], "CPU_CHAIN_LIMITED")


if __name__ == "__main__":
    unittest.main()
