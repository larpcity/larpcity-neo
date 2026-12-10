// `refdiff gpu-host-retire <n>` (the Rust side: host.rs's retirement, trail
// and submitting phase verbatim with the same driver): per case a sequence of
// submit guards entered, started and abandoned, objects retired (some letting
// others go from their own drop, through the idle gate's re-entry), release-only
// objects retired and reaped, finishes and burials, stamps, the full idle gate,
// the trail and the submitting phase. One thread drives; the reaper runs only
// while the driver waits for it (a blocker holds it from the case's start when
// the switch is on; `drain` lets it go and waits for a sentinel), so the
// output does not depend on the threads' timing. Never two draws of the Mix in
// one expression.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "larp/gpu/host_retire.h"
#include "larp/gpu/perf_flags.h"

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

ho::Retirement& R() { return ho::retirement(); }

std::mutex g_log_lock;
std::string g_log;
thread_local bool t_main = false;
std::atomic<u64> g_blocked{0};
std::atomic<u64> g_released{0};
std::atomic<u64> g_drained{0};
std::atomic<bool> g_bounced{false};

struct Obj {
  u32 id = 0;  // 0: moved from
  u32 kind = 0;
  usize bytes = 0;
  std::unique_ptr<Obj> child;

  Obj(u32 i, u32 k, usize b, std::unique_ptr<Obj> c) : id(i), kind(k), bytes(b), child(std::move(c)) {}
  Obj(Obj&& o) noexcept : id(std::exchange(o.id, 0)), kind(o.kind), bytes(o.bytes), child(std::move(o.child)) {}
  Obj& operator=(Obj&&) = delete;
  ~Obj() {
    if (id == 0) return;
    {
      const std::scoped_lock lock(g_log_lock);
      g_log += ' ';
      g_log += std::to_string(id);
      if (!t_main) g_log += 'r';
    }
    if (child) {
      Obj kid = std::move(*child);
      child.reset();
      switch (kind) {
        case 0: R().retire(ho::Retired(std::move(kid))); break;
        case 1: R().retire_release(bytes, ho::Retired(std::move(kid))); break;
        default: R().reap_now(bytes, ho::Retired(std::move(kid))); break;
      }
    }
  }
};

struct Blocker {
  u64 g = 0;
  explicit Blocker(u64 v) : g(v) {}
  Blocker(Blocker&& o) noexcept : g(std::exchange(o.g, 0)) {}
  ~Blocker() {
    if (g == 0) return;
    g_blocked.store(g);
    while (g_released.load() < g) std::this_thread::yield();
  }
};

struct Sentinel {
  u64 g = 0;
  explicit Sentinel(u64 v) : g(v) {}
  Sentinel(Sentinel&& o) noexcept : g(std::exchange(o.g, 0)) {}
  ~Sentinel() {
    if (g == 0) return;
    if (t_main) {
      g_bounced.store(true);
    } else {
      g_drained.store(g);
    }
  }
};

constexpr usize MIB = usize{1024} * 1024;

usize bytes(Mix& m) {
  const u32 s = m.below(6);
  switch (s) {
    case 0: return 0;
    case 1: return m.below(1u << 20);
    case 2: return 8 * MIB + m.below(24u << 20);
    case 3: return 32 * MIB + m.below(40u << 20);
    case 4: return 64 * MIB;
    default: return 64 * MIB + 1;
  }
}

struct Driver {
  u64 generation = 0;
  bool blocked = false;
  u32 next_id = 0;

  void block() {
    generation += 1;
    const u64 g = generation;
    R().reap_now(0, ho::Retired(Blocker(g)));
    while (g_blocked.load() < g) std::this_thread::yield();
    blocked = true;
  }

  void drain() {
    if (!blocked) return;
    g_released.store(generation);
    blocked = false;
    generation += 1;
    const u64 g = generation;
    for (;;) {
      g_bounced.store(false);
      R().reap_now(0, ho::Retired(Sentinel(g)));
      if (!g_bounced.load()) break;
      std::this_thread::yield();
    }
    while (g_drained.load() < g) std::this_thread::yield();
  }

  Obj obj(Mix& m, bool kids) {
    next_id += 1;
    const u32 id = next_id;
    const u32 has = m.below(3);
    if (kids && has == 0) {
      const u32 kind = m.below(3);
      const usize b = bytes(m);
      auto kid = std::make_unique<Obj>(obj(m, false));
      return Obj(id, kind, b, std::move(kid));
    }
    return Obj(id, 0, 0, nullptr);
  }
};

std::string take_log() {
  const std::scoped_lock lock(g_log_lock);
  return std::exchange(g_log, std::string());
}

template <class T, class F>
std::string joined(const std::vector<T>& v, F f) {
  std::string s;
  for (usize i = 0; i < v.size(); ++i) {
    if (i != 0) s += ',';
    s += f(v[i]);
  }
  return s;
}

std::string state() {
  ho::Retirement& r = R();
  const std::scoped_lock win_lock(r.window_lock);
  std::string retired;
  {
    const std::scoped_lock lock(r.retired_lock);
    retired = joined(r.retired, [](const auto& p) { return std::to_string(p.first); });
  }
  std::string release;
  {
    const std::scoped_lock lock(r.release_lock);
    release = joined(r.retired_release, [](const ho::ReleaseEntry& e) { return std::format("{}:{}", e.at, e.bytes); });
  }
  const ho::SubmitWindow& win = r.window;
  const std::string pend = joined(win.pending_retired, [](const auto& p) { return std::to_string(p.first); });
  const std::string pendr =
      joined(win.pending_release, [](const ho::ReleaseEntry& e) { return std::format("{}:{}", e.at, e.bytes); });
  const std::string active = joined(win.active, [](u64 t) { return std::to_string(t); });
  const std::string ooo = joined(win.retired_out_of_order, [](u64 t) { return std::to_string(t); });
  return std::format("S{} F{} R{:x} q{} n{},{} B{} c{} a[{}] o[{}] p[{}] pr[{}] rt[{}] rr[{}]", r.started.load(),
                     r.finished.load(), r.registering.load(), r.retired_queued.load(), r.retirements[0].load(),
                     r.retirements[1].load(), r.reaper_bytes.load(), win.retired_contiguous, active, ooo, pend, pendr,
                     retired, release);
}

u64 g_now = 0;
u32 g_tid = 0;

std::string case_line(Mix& m, Driver& d, u64 c) {
  ho::Retirement& r = R();
  const bool on = m.below(3) != 0;
  gpu::perf_flags::detail::force(gpu::perf_flags::Flag::OptReleaseHeld, on);
  const u64 s0 = m.below(40);
  const u64 back = std::min<u64>(m.below(3), s0);
  const u64 t0 = m.below(5);
  r.started.store(s0);
  r.finished.store(s0 - back);
  r.registering.store(t0);
  {
    const std::scoped_lock win_lock(r.window_lock);
    r.window.retired_contiguous = t0;
  }
  r.retirements[0].store(0);
  r.retirements[1].store(0);
  ho::trail_clear();
  ho::submitting_reset();
  g_now = 0;
  g_tid = 0;
  d.next_id = 0;
  if (on) d.block();
  std::string text = std::format("{} {} {}-{} t{}:", c, on ? "on" : "off", s0, back, t0);
  std::vector<ho::ActiveGuard> guards;
  const u32 ops = 4 + m.below(14);
  for (u32 o = 0; o < ops; ++o) {
    const u32 op = m.below(15);
    std::string tag;
    switch (op) {
      case 0:
      case 1: {
        if (guards.size() < 5) {
          ho::ActiveGuard g = r.enter_submit_guard();
          tag = std::format("e{}", *g.token());
          guards.push_back(std::move(g));
        } else {
          tag = "e-";
        }
        break;
      }
      case 2: {
        if (guards.empty()) {
          tag = "a-";
        } else {
          const usize i = m.below(static_cast<u32>(guards.size()));
          ho::ActiveGuard g = std::move(guards[i]);
          guards.erase(guards.begin() + static_cast<std::ptrdiff_t>(i));
          const u64 n = std::move(g).advance_started();
          tag = std::format("a{}", n);
        }
        break;
      }
      case 3: {
        if (guards.empty()) {
          tag = "x-";
        } else {
          const usize i = m.below(static_cast<u32>(guards.size()));
          {
            ho::ActiveGuard g = std::move(guards[i]);
            guards.erase(guards.begin() + static_cast<std::ptrdiff_t>(i));
          }
          tag = std::format("x{}", i);
        }
        break;
      }
      case 4:
      case 5: {
        Obj ob = d.obj(m, true);
        tag = std::format("r{}", ob.id);
        r.retire(ho::Retired(std::move(ob)));
        break;
      }
      case 6: {
        const usize b = bytes(m);
        Obj ob = d.obj(m, false);
        tag = std::format("l{}:{}", ob.id, b);
        r.retire_release(b, ho::Retired(std::move(ob)));
        break;
      }
      case 7: {
        const u32 k = m.below(4);
        u32 count = 0;
        switch (k) {
          case 0: count = 1; break;
          case 1: count = 2 + m.below(8); break;
          case 2: count = 20 + m.below(30); break;
          default: count = 60 + m.below(20); break;
        }
        tag = std::format("k{}", count);
        for (u32 j = 0; j < count; ++j) {
          const usize b = bytes(m);
          Obj ob = d.obj(m, false);
          r.reap_now(b, ho::Retired(std::move(ob)));
        }
        break;
      }
      case 8:
      case 9: {
        const u64 s = r.started.load();
        const u64 f = r.finished.load();
        const u64 to = f + m.below(static_cast<u32>(s - f + 1));
        r.finished.store(to);
        tag = std::format("f{}", to);
        r.bury(to);
        break;
      }
      case 10: {
        const u64 f = r.finished.load();
        const u64 at = m.below(static_cast<u32>(f + 1));
        tag = std::format("b{}", at);
        r.bury(at);
        break;
      }
      case 11: {
        r.registering.fetch_add(ho::RETIRE_GATE_MASK);
        Obj ob = d.obj(m, true);
        tag = std::format("g{}", ob.id);
        r.retire(ho::Retired(std::move(ob)));
        r.registering.fetch_sub(ho::RETIRE_GATE_MASK);
        break;
      }
      case 12: {
        const u64 s = r.started.load();
        const u64 stamp = m.below(static_cast<u32>(s + 2));
        const u32 nr = m.below(3);
        const u32 nl = m.below(3);
        std::vector<ho::Retired> objs;
        for (u32 j = 0; j < nr; ++j) {
          Obj ob = d.obj(m, true);
          objs.emplace_back(std::move(ob));
        }
        std::vector<ho::ReleaseEntry> rel;
        for (u32 j = 0; j < nl; ++j) {
          const usize b = bytes(m);
          Obj ob = d.obj(m, false);
          rel.push_back({0, b, ho::Retired(std::move(ob))});
        }
        tag = std::format("s{}.{}.{}", stamp, nr, nl);
        r.stamp_ready_retirements(stamp, std::move(objs), std::move(rel));
        break;
      }
      case 13: {
        const u32 k = m.below(5);
        u32 count = 0;
        switch (k) {
          case 0: count = 1; break;
          case 1: count = 2; break;
          case 2: count = 3; break;
          case 3: count = 97; break;
          default: count = 100; break;
        }
        for (u32 j = 0; j < count; ++j) {
          const u64 step = m.below(1000);
          const u32 tid = m.below(4);
          g_now += step;
          g_tid = tid;
          ho::trail_at(g_now, g_tid, std::format("c{}.{}", c, j));
        }
        const std::vector<ho::TrailEntry> t = ho::trail_entries();
        const ho::TrailEntry& fr = t.front();
        const ho::TrailEntry& bk = t.back();
        tag = std::format("t{} {}/{}/{} {}/{}/{}", t.size(), fr.at, fr.thread, fr.what, bk.at, bk.thread, bk.what);
        break;
      }
      default: {
        const u64 phase = m.below(5);
        const usize lists = m.below(20);
        ho::submitting_at(phase, lists, g_now);
        const u32 k = m.below(6);
        u64 later = 0;
        switch (k) {
          case 0: later = 0; break;
          case 1: later = 50; break;
          case 2: later = 1250; break;
          case 3: later = 999'950; break;
          case 4: later = 1'000'049; break;
          default: later = m.below(10'000'000); break;
        }
        g_now += later;
        if (m.below(4) == 0) g_now = 0;
        tag = std::format("p[{}]", ho::submitting_now_at(g_now));
        d.drain();
        if (on) d.block();
        break;
      }
    }
    const usize w = r.retired_waiting();
    const auto [s, f] = r.submissions();
    const std::string log = take_log();
    std::string shape;
    {
      const std::scoped_lock win_lock(r.window_lock);
      shape = std::format("{}.{}.{}.{}", r.window.pending_retired.size(), r.window.pending_release.size(),
                          r.window.retired_out_of_order.size(), r.window.active.size());
    }
    text += std::format(" {}={},{},{},{}{{{}}}", tag, w, s, f, shape, log);
  }
  while (!guards.empty()) {
    ho::ActiveGuard g = std::move(guards.front());
    guards.erase(guards.begin());
  }
  text += std::format(" | {}", state());
  const u64 s = r.started.load();
  r.finished.store(s);
  r.bury(s);
  r.bury(~u64{0});
  d.drain();
  const std::string log = take_log();
  text += std::format(" | {} {{{}}} B{}", r.retired_waiting(), log, r.reaper_bytes.load());
  return text;
}

int cases(u64 n) {
  t_main = true;
  Mix m{0x4057'2e71ull};
  Driver d;
  std::string text;
  for (u64 c = 0; c < n; ++c) {
    text += case_line(m, d, c);
    text += '\n';
  }
  std::fwrite(text.data(), 1, text.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_retire_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-retire") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
