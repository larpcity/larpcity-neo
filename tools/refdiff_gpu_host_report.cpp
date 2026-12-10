// `refdiff gpu-host-report <n>` (the Rust side: host.rs's report lines verbatim with the same driver): per case one
// of 8 groups: removal_context with the submitting phase, the submissions, the retirements and the trail (and
// log_removal_context once), card_clock_line, card_memory_line and busy_text, the presents sent ahead, working /
// worked / stood, clock_both, has_dred_report and vkd3d_reports_faults, fail. One thread drives; the clock is
// g_now. Floats are printed by their bits. Never two draws of the Mix in one expression.
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <string_view>

#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

using namespace larp;

namespace {

namespace ho = larp::gpu::host;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

constexpr std::array<std::string_view, 12> WORDS = {
    "list", "texture", "buffer", "retired", "heap", "copy", "fence 7", "the view", "gr\xC3\xB6\xC3\x9F" "e", "",
    "0x1234", "draw"};
constexpr std::array<std::string_view, 12> MARKS = {
    "; page fault", "; breadcrumbs", "; no device-removed data", "; no breadcrumbs", ";page fault", "; Page fault",
    "page fault", "; breadcrumb", " x", "host GPU", " ", "; no breadcrumbs (0x887A0004)"};
constexpr std::array<std::string_view, 11> OPTIONS = {"fault", "breadcrumbs", "breadcrumbs_sync", "breadcrumbs_trace",
                                                      "Fault", " fault", "faults", "", "dxr", "breadcrumbs_", "x"};
constexpr std::array<std::string_view, 3> SEPS = {",", ";", ", "};
constexpr std::array<f64, 6> FRAMES = {1.0, 2.0, 10.0, 60.0, 144.0, 0.5};
constexpr std::array<f64, 8> MS = {0.0, -1.0, 4.0, 16.6, 33.3, 100.0, 1000.0, 1e-3};

std::string g_out;
u64 g_now = 0;
std::string g_note;
bool g_dred = false;
u32 g_hosted = 0;
std::optional<std::string> g_removed;
std::string g_data;
std::optional<std::string> g_messages;
std::optional<std::string> g_vk;
u32 g_line = 0;
bool g_line_held = false;

void out(std::string_view level, std::string_view text) {
  g_out += level;
  g_out += ' ';
  g_out += text;
  g_out += '\n';
}

std::string_view level_name(Level level) {
  switch (level) {
    case Level::Error: return "ERROR";
    case Level::Warn: return "WARN";
    case Level::Info: return "INFO";
    case Level::Debug: return "DEBUG";
    default: return "TRACE";
  }
}

std::string word(Mix& m) {
  const u32 n = m.below(4);
  std::string s;
  for (u32 i = 0; i < n; ++i) {
    if (i > 0) s += ' ';
    const usize w = m.below(static_cast<u32>(WORDS.size()));
    s += WORDS[w];
  }
  return s;
}

std::string marked(Mix& m) {
  const u32 n = m.below(4);
  std::string s;
  for (u32 i = 0; i < n; ++i) {
    const usize k = m.below(static_cast<u32>(MARKS.size()));
    s += MARKS[k];
  }
  return s;
}

u64 opt_us(Mix& m) {
  switch (m.below(3)) {
    case 0: return 0;
    case 1: return m.below(1000);
    default: return m.below(5'000'000);
  }
}

void vkd3d(Mix& m) {
  if (m.below(3) == 0) {
    g_vk.reset();
    out("VK", "unset");
    return;
  }
  const u32 n = 1 + m.below(4);
  std::string s;
  for (u32 i = 0; i < n; ++i) {
    if (i > 0) {
      const usize k = m.below(static_cast<u32>(SEPS.size()));
      s += SEPS[k];
    }
    const usize k = m.below(static_cast<u32>(OPTIONS.size()));
    s += OPTIONS[k];
  }
  if (s.empty()) s += "dxr";
  g_vk = s;
  out("VK", s);
}

std::string bits(std::optional<f64> x) {
  if (!x) return "none";
  return std::format("{:016x}", std::bit_cast<u64>(*x));
}

void install_hooks() {
  ho::ReportHooks& h = ho::report_hooks();
  h.log = [](Level level, std::string_view text) { out(level_name(level), text); };
  h.now = [] { return g_now; };
  h.removal_note = [] { return g_note; };
  h.line_flights = [] {
    if (g_line_held) return false;
    if (g_line > 0) out("FLIGHTS", std::format("{} in the line at the removal 0 true", g_line));
    return true;
  };
  h.host_present = [] { return g_hosted != 0; };
  h.removed_reason = [] { return g_removed; };
  h.dred_on = [] { return g_dred; };
  h.removal_data = [] { return g_data; };
  h.log_messages = [] { return g_messages; };
  h.has_messages = [] { return g_hosted == 1; };
  h.vkd3d_config = [] { return g_vk; };
  h.sleep_s = [](u32 s) { out("SLEEP", std::format("{} s", s)); };
}

void one(Mix& m, u32 g) {
  ho::ReportCounters& c = ho::report_counters();
  switch (g) {
    // removal_context, submitting_now, log_removal_context.
    case 0: {
      const u64 now = 1'000'000 + u64{m.below(5'000'000)};
      constexpr std::array<u64, 6> phases = {0, 1, 2, 3, 4, 9};
      const u64 phase = phases[m.below(6)];
      const usize lists = m.below(40);
      u64 since = 0;
      if (m.below(4) == 0) {
        since = now + m.below(1000);
      } else {
        since = now - m.below(100'000);
      }
      g_now = since;
      ho::submitting_at(phase, lists, g_now);
      const u64 started = m.below(50);
      const u64 finished = m.below(60);
      ho::retirement().started.store(started);
      ho::retirement().finished.store(finished);
      const u64 r0 = m.below(1000);
      const u64 r1 = m.below(1000);
      ho::retirement().retirements[0].store(r0);
      ho::retirement().retirements[1].store(r1);
      g_note = word(m);
      ho::trail_clear();
      u32 n = 0;
      if (m.below(5) == 0) {
        n = 90 + m.below(20);
      } else {
        n = m.below(6);
      }
      for (u32 i = 0; i < n; ++i) {
        u64 at = 0;
        if (m.below(3) == 0) {
          at = now + m.below(100);
        } else {
          at = now - m.below(200'000);
        }
        const u32 tid = m.below(30'000);
        std::string what = word(m);
        g_now = at;
        ho::trail_at(at, tid, std::move(what));
      }
      g_now = now;
      out("CONTEXT", ho::removal_context());
      out("NOW", ho::submitting_now_at(g_now));
      if (m.below(8) == 0) {
        const u32 flights = m.below(3);
        const bool held = m.below(4) == 0;
        g_line = flights;
        g_line_held = held;
        ho::log_removal_context();
        g_line_held = false;
      }
      break;
    }
    // card_clock_line, busy_text.
    case 1: {
      for (usize k = 0; k < 6; ++k) {
        const u64 v = opt_us(m);
        c.card_clock_us[k].store(v);
      }
      const bool w0 = m.below(4) != 0;
      const bool w1 = m.below(4) != 0;
      c.card_clock_watched[0].store(w0);
      c.card_clock_watched[1].store(w1);
      const f64 frames = FRAMES[m.below(6)];
      const f64 ms = MS[m.below(8)];
      const std::optional<f64> busy = ho::card_clock_line(frames, ms);
      out("BUSY", std::format("{} {}", bits(busy), ho::busy_text(busy)));
      std::string left;
      for (usize k = 0; k < 6; ++k) {
        if (k > 0) left += ' ';
        left += std::to_string(c.card_clock_us[k].load());
      }
      out("LEFT", left);
      break;
    }
    // card_memory_line, busy_text.
    case 2: {
      std::array<std::array<u64, 4>, 2> v{};
      for (usize gg = 0; gg < 2; ++gg) {
        for (usize k = 0; k < 4; ++k) {
          const u32 shift = m.below(64);
          const u64 x = m.next();
          v[gg][k] = x >> shift;
        }
      }
      out("MEMORY", ho::card_memory_line(v));
      constexpr std::array<f64, 8> ties = {0.5, 1.5, 2.5, 96.5, 99.5, 100.0, 0.0, 49.5};
      f64 busy = 0.0;
      if (m.below(2) == 0) {
        busy = ties[m.below(8)];
      } else {
        busy = static_cast<f64>(m.below(2'100'001)) / 20'000.0 - 1.0;
      }
      out("BUSY", ho::busy_text(busy));
      break;
    }
    // present_ahead, presents_landed, presents_ahead_line.
    case 3: {
      ho::presents_reset();
      u64 now = 1'000 + u64{m.below(1'000'000)};
      const u32 ops = 1 + m.below(30);
      for (u32 i = 0; i < ops; ++i) {
        now += m.below(5000);
        g_now = now;
        switch (m.below(4)) {
          case 0:
          case 1: {
            const u64 flown = m.below(50);
            const u64 air = m.below(5);
            const u64 call = m.below(20'000);
            ho::present_ahead_at(flown, air, call, g_now);
            break;
          }
          case 2: {
            const u64 last = m.below(60);
            ho::presents_landed_at(last, g_now);
            break;
          }
          default: ho::presents_ahead_line(); break;
        }
      }
      ho::presents_ahead_line();
      break;
    }
    // working, worked, stood.
    case 4: {
      c.working[0].store(0);
      c.working[1].store(0);
      c.card_clock_us[2].store(0);
      u64 now = 1'000 + u64{m.below(1'000'000)};
      const u32 ops = 1 + m.below(20);
      for (u32 i = 0; i < ops; ++i) {
        now += m.below(3000);
        g_now = now;
        switch (m.below(4)) {
          case 0: out("WORKING", std::format("on {}", ho::working(true))); break;
          case 1: out("WORKING", std::format("off {}", ho::working(false))); break;
          case 2: out("WORKED", std::to_string(ho::worked())); break;
          default: {
            const u64 back = m.below(5000);
            ho::stood_at(now > back ? now - back : 0, g_now);
            break;
          }
        }
      }
      out("COUNTS", std::format("{} {} {}", c.working[0].load(), c.working[1].load(), c.card_clock_us[2].load()));
      break;
    }
    // clock_both.
    case 5: {
      c.card_clock_us[3].store(0);
      const u64 now = 100'000 + u64{m.below(1'000'000)};
      ho::ClockState state;
      for (usize q = 0; q < 2; ++q) {
        if (m.below(2) == 0) {
          const u64 back = m.below(100'000);
          state.idle[q] = now - back;
        }
        if (m.below(3) == 0) {
          const u64 back = m.below(100'000);
          state.held[q] = now - back;
        }
      }
      if (m.below(2) == 0) {
        const u64 back = m.below(100'000);
        state.both = now - back;
      }
      g_now = now;
      ho::clock_both(state, g_now);
      const std::string both = state.both ? std::to_string(*state.both) : std::string("none");
      out("BOTH", std::format("{} {}", both, c.card_clock_us[3].load()));
      break;
    }
    // has_dred_report, vkd3d_reports_faults.
    case 6: {
      const std::string text = marked(m);
      out("DRED", std::format("\"{}\" {}", text, ho::has_dred_report(text)));
      vkd3d(m);
      const std::optional<std::string> config = ho::vkd3d_reports_faults();
      out("VKD3D", config ? std::format("Some(\"{}\")", *config) : std::string("None"));
      break;
    }
    // fail.
    default: {
      g_hosted = m.below(3);
      if (m.below(2) == 0) {
        const std::string a = word(m);
        const std::string b = marked(m);
        g_removed = a + b;
      } else {
        g_removed.reset();
      }
      g_dred = m.below(2) == 0;
      g_data = marked(m);
      if (m.below(2) == 0) {
        g_messages = word(m);
      } else {
        g_messages.reset();
      }
      vkd3d(m);
      const std::string a = word(m);
      const std::string b = marked(m);
      std::string what = a + b;
      g_line = m.below(3);
      g_line_held = m.below(4) == 0;
      const std::string text = ho::fail_report(std::move(what));
      out("REPORT", text);
      g_line_held = false;
      break;
    }
  }
}

int cases(u64 n) {
  install_hooks();
  Mix m{0x4057'5e90};
  std::string all;
  for (u64 i = 0; i < n; ++i) {
    const u32 g = m.below(8);
    one(m, g);
    all += std::format("c{} g{}\n", i, g);
    all += g_out;
    g_out.clear();
    if (all.size() > (1u << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_report_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-report") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
