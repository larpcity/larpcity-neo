// safecopy.rs's counts, copy and fill steps and hook table (gpu-mods-a-2); see gpu/safecopy.h. The copy itself and
// read with the layer's modules are safecopy_win.cpp's.
#include "larp/gpu/safecopy.h"

#include <mutex>

namespace larp::gpu::safecopy {

namespace {

Counts g_not_in_place{};

// In a copy or fill step: how::kNone until its first read says how it went; kNotStep outside one.
thread_local u8 t_step = kNotStep;

std::mutex g_hooks_mu;
SafecopyHooks g_hooks;

}  // namespace

Counts& not_in_place_counts() noexcept { return g_not_in_place; }

void not_in_place(usize why, usize len) noexcept {
  g_not_in_place[why][0].fetch_add(1, std::memory_order_relaxed);
  g_not_in_place[why][1].fetch_add(static_cast<u64>(len), std::memory_order_relaxed);
}

Step::~Step() { t_step = kNotStep; }

Step step() noexcept {
  t_step = how::kNone;
  return Step();
}

void step_read(u8 how) noexcept {
  if (t_step == how::kNone) t_step = how;
}

namespace detail {
u8 step_now() noexcept { return t_step; }
}  // namespace detail

void set_safecopy_hooks(const SafecopyHooks& hooks) noexcept {
  std::lock_guard lock(g_hooks_mu);
  g_hooks = hooks;
}

SafecopyHooks safecopy_hooks() noexcept {
  std::lock_guard lock(g_hooks_mu);
  return g_hooks;
}

}  // namespace larp::gpu::safecopy
