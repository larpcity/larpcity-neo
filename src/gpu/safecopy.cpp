// safecopy.rs's counts, copy and fill steps and hook table (gpu-mods-a-2), and its diagnostics: the steps' counts
// by producer and how their first read went, and their lines; see gpu/safecopy.h. The copy itself and read with the
// layer's modules are safecopy_win.cpp's.
#include "larp/gpu/safecopy.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/list.h"

namespace larp::gpu::safecopy {

namespace {

constexpr std::string_view kModule = "larp_gpu::safecopy";
constexpr auto kRelaxed = std::memory_order_relaxed;

Counts g_not_in_place{};

// Diagnostics: -1 LARP_DIAGNOSTICS decides; 0, 1 set by the tests.
std::atomic<int> g_forced{-1};
std::atomic<void (*)(std::string_view)> g_sink{nullptr};
StepCounts g_steps{};

// host.rs's StepFrom::ALL.
constexpr std::array<list::StepFrom, kStepFroms> kAllFrom = {list::StepFrom::CopyRegion, list::StepFrom::CopyResource,
                                                             list::StepFrom::FillTable,  list::StepFrom::FillRoot,
                                                             list::StepFrom::FillUpload, list::StepFrom::FillFootprint};

void emit(std::string_view line) {
  if (const auto sink = g_sink.load(kRelaxed))
    sink(line);
  else
    log_text(Level::Debug, kModule, line);
}

// In a copy or fill step: how::kNone until its first read says how it went; kNotStep outside one.
thread_local u8 t_step = kNotStep;

// The table as last set: a copy that is never changed once published and stays for the process (one per set that
// changes an entry: the installs', and the tests'), so a read of title memory takes it with one load and no lock.
// Null: nothing set. The lock is the setters' only.
std::mutex g_hooks_mu;
std::atomic<const SafecopyHooks*> g_hooks{nullptr};

ArenaCounts g_arena{};

}  // namespace

Counts& not_in_place_counts() noexcept { return g_not_in_place; }

ArenaCounts& arena_counts() noexcept { return g_arena; }

void not_in_place(usize why, usize len) noexcept {
  g_not_in_place[why][0].fetch_add(1, std::memory_order_relaxed);
  g_not_in_place[why][1].fetch_add(static_cast<u64>(len), std::memory_order_relaxed);
}

Step::~Step() { t_step = kNotStep; }

u8 Step::how() const noexcept { return t_step; }

Step step() noexcept {
  t_step = how::kNone;
  return Step();
}

void step_read(u8 how) noexcept {
  if (t_step == how::kNone) t_step = how;
}

bool diagnostics() noexcept {
  const int forced = g_forced.load(kRelaxed);
#if defined(LARP_DIAGNOSTICS)
  return forced != 0;
#else
  return forced > 0;
#endif
}

void count_step(list::StepFrom from, u8 how, usize len) noexcept {
  if (!diagnostics()) return;
  auto& row = g_steps[static_cast<usize>(from)][std::min(usize{how}, how::kN - 1)];
  row[0].fetch_add(1, kRelaxed);
  row[1].fetch_add(static_cast<u64>(len), kRelaxed);
}

void steps_line(f64 frames) {
  if (!diagnostics()) return;
  for (const list::StepFrom from : kAllFrom) {
    std::array<std::array<f64, 2>, how::kN> r{};
    for (usize h = 0; h < how::kN; ++h) {
      auto& counts = g_steps[static_cast<usize>(from)][h];
      r[h][0] = static_cast<f64>(counts[0].exchange(0, kRelaxed)) / frames;
      r[h][1] = static_cast<f64>(counts[1].exchange(0, kRelaxed)) / 1e6 / frames;
    }
    f64 steps = 0.0;
    f64 mb = 0.0;
    for (const auto& row : r) {
      steps = steps + row[0];
      mb = mb + row[1];
    }
    if (steps == 0.0) continue;
    f64 kernel = 0.0;
    for (const u8 h : {how::kTitleDst, how::kNotShown, how::kChanging, how::kFaulted}) kernel = kernel + r[h][0];
    const auto f = [&r](u8 h) { return std::format("{:.0f} ({:.2f} MB)", r[h][0], r[h][1]); };
    emit(std::format(
        "  copy and fill steps per frame, {}: {:.0f} steps, {:.2f} MB; in place by the runtime's views "
        "{}, by the guards' rule {}, in a heap committed at its reservation {}; on the card {}; through "
        "the kernel {:.0f}: the destination title memory {}, views not showing every byte {}, the "
        "runtime changing the mapping {}, the copy in place faulted {}; no read {}",
        detail::step_from_name(from), steps, mb, f(how::kViews), f(how::kGuards), f(how::kHeaps), f(how::kCard), kernel,
        f(how::kTitleDst), f(how::kNotShown), f(how::kChanging), f(how::kFaulted), f(how::kNone)));
  }
}

namespace detail {
u8 step_now() noexcept { return t_step; }

std::string_view step_from_name(list::StepFrom from) noexcept {
  switch (from) {
    case list::StepFrom::CopyRegion:
      return "title buffer-region copies";
    case list::StepFrom::CopyResource:
      return "title whole-buffer copies";
    case list::StepFrom::FillTable:
      return "fills for table constant views";
    case list::StepFrom::FillRoot:
      return "fills for root constant views not on 256 bytes";
    case list::StepFrom::FillUpload:
      return "fills of upload blocks";
    case list::StepFrom::FillFootprint:
      return "fills of texture copy footprints";
  }
  return "";
}

StepCounts& step_counts() noexcept { return g_steps; }

void set_diagnostics(std::optional<bool> on) noexcept { g_forced.store(on ? (*on ? 1 : 0) : -1, kRelaxed); }

void set_line_sink(void (*sink)(std::string_view line)) noexcept { g_sink.store(sink, kRelaxed); }

void reset_diagnostics() noexcept {
  for (auto& from : g_steps)
    for (auto& row : from)
      for (auto& v : row) v.store(0, kRelaxed);
}
}  // namespace detail

void set_safecopy_hooks(const SafecopyHooks& hooks) noexcept {
  std::lock_guard lock(g_hooks_mu);
  const SafecopyHooks* const now = g_hooks.load();
  const SafecopyHooks was = now != nullptr ? *now : SafecopyHooks{};
  // The same entries as are published: a reader gets them either way.
  if (was.title_memory_reading_now == hooks.title_memory_reading_now &&
      was.title_memory_read_done == hooks.title_memory_read_done && was.read_only_why == hooks.read_only_why &&
      was.titleviews_shown == hooks.titleviews_shown) {
    return;
  }
  // Never freed: a reader may be copying the one published before.
  g_hooks.store(new SafecopyHooks(hooks));
}

SafecopyHooks safecopy_hooks() noexcept {
  const SafecopyHooks* const now = g_hooks.load();
  return now != nullptr ? *now : SafecopyHooks{};
}

}  // namespace larp::gpu::safecopy
