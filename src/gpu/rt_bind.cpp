// larp-gpu rt.rs: the top level a translated query binds, and the counts by
// program (see rt_bind.h).
#include "larp/gpu/rt_bind.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <format>
#include <mutex>
#include <string>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/rt_map.h"
#include "larp/shader/emit/sites.h"

namespace larp::gpu::rt {
namespace {

constexpr std::string_view kModule = "larp_gpu::rt";

BindHooks g_hooks;

struct Counts {
  std::mutex lock;
  std::vector<std::array<u64, 4>> per;
};
Counts& counts() {
  static Counts c;
  return c;
}

std::optional<u64> parse_hash(std::string_view hash) {
  u64 h = 0;
  const auto [end, ec] = std::from_chars(hash.data(), hash.data() + hash.size(), h, 16);
  if (ec != std::errc{} || end != hash.data() + hash.size()) return std::nullopt;
  return h;
}

void count(std::string_view hash, ProgramCount what) {
  const auto h = parse_hash(hash);
  const auto k = h ? shader::emit::sites::program(*h) : std::nullopt;
  if (!k) return;
  auto& c = counts();
  const std::lock_guard held(c.lock);
  if (c.per.size() <= *k) c.per.resize(*k + 1);
  ++c.per[*k][what];
}

// The first time `hash` is said by `said`.
bool first_said(std::vector<std::string>& said, std::mutex& lock, std::string_view hash) {
  const std::lock_guard held(lock);
  if (std::ranges::find(said, hash) != said.end()) return false;
  said.emplace_back(hash);
  return true;
}

std::vector<std::string> g_said_bound, g_said_unbuilt;
std::mutex g_said_lock;
std::atomic<bool> g_said_dropped{false};

void hold(void* list, std::shared_ptr<const void> held) {
  if (g_hooks.hold != nullptr && held) g_hooks.hold(list, std::move(held));
}
void hold_once(void* list, const std::shared_ptr<const void>& held) {
  if (held && g_hooks.first != nullptr && g_hooks.first(list, held.get())) hold(list, held);
}

}  // namespace

void set_bind_hooks(const BindHooks& hooks) noexcept { g_hooks = hooks; }

std::optional<Binding> structure(void* list, std::optional<u64> title, std::string_view hash) {
  u64 pool = 0, empty = 0;
  if (g_hooks.made == nullptr || !g_hooks.made(pool, empty)) {
    count(hash, kDropped);
    if (!g_said_dropped.exchange(true))
      log_text(Level::Warn, kModule,
               "host ray tracing: a program translated with ray queries is dispatched before the host side is ready "
               "(no builder call yet, the builder not hooked, or the tier refused): its dispatches are dropped until "
               "it is");
    return std::nullopt;
  }
  if (title) {
    const auto bound = with_structure(*title, [&](const Structure* s) -> std::optional<Binding> {
      if (s == nullptr || !s->top) return std::nullopt;
      hold(list, s->resource);
      hold_once(list, s->span);
      hold_once(list, s->holds);
      hold(list, s->ranges);
      u64 array = pool;
      if (s->range) {
        hold(list, s->range);
        array = pool + s->range_at;
      }
      return Binding{s->gpu, array};
    });
    if (bound) {
      count(hash, kBoundHost);
      return bound;
    }
  }
  if (g_hooks.keep_empty != nullptr) g_hooks.keep_empty(list);
  count(hash, kBoundEmpty);
  return Binding{empty, pool};
}

void walks_bound(std::string_view hash) {
  count(hash, kWalksBound);
  if (first_said(g_said_bound, g_said_lock, hash))
    log_text(Level::Warn, kModule,
             std::format("host ray tracing: a program with query sites runs with its walks (its translation says "
                         "why) hash={}",
                         hash));
}

void walks_unbuilt(std::string_view hash) {
  if (first_said(g_said_unbuilt, g_said_lock, hash))
    log_text(Level::Warn, kModule,
             std::format("host ray tracing: a program runs with its walks of the console's structures, which nothing "
                         "builds hash={}",
                         hash));
}

std::array<u64, 4> program_counts(usize k) {
  auto& c = counts();
  const std::lock_guard held(c.lock);
  return k < c.per.size() ? c.per[k] : std::array<u64, 4>{};
}

void detail::reset_bind_for_test() {
  g_hooks = {};
  {
    auto& c = counts();
    const std::lock_guard held(c.lock);
    c.per.clear();
  }
  const std::lock_guard held(g_said_lock);
  g_said_bound.clear();
  g_said_unbuilt.clear();
  g_said_dropped = false;
}

}  // namespace larp::gpu::rt
