// larp-gpu rt.rs: the view-heap slots that show structures (see rt_slots.h).
#include "larp/gpu/rt_slots.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "larp/core/log.h"

namespace larp::gpu::rt {
namespace {

constexpr std::string_view kModule = "larp_gpu::rt";

SlotsHooks g_hooks;

struct Slot {
  u64 title = 0;
  std::optional<Shown> now;  // none: a null view, made before ready
};
std::mutex g_lock;
std::unordered_map<u64, Slot> g_by_handle;
// By title address, the newest top level whose build has finished.
std::unordered_map<u64, Shown> g_built;

std::atomic<u64> g_retired{0}, g_run{0}, g_unready{0}, g_dispatches{0}, g_none_shown{0};

void retire_shown(Shown s) {
  if (g_hooks.retire != nullptr) g_hooks.retire(std::make_shared<Shown>(std::move(s)));
}
void retire(std::shared_ptr<void> p) {
  if (p && g_hooks.retire != nullptr) g_hooks.retire(std::move(p));
}
std::optional<Shown> empty() { return g_hooks.empty != nullptr ? g_hooks.empty() : std::nullopt; }

// Takes out the slots the title wrote with another view since.
void drop_stale(const std::vector<u64>& stale) {
  std::vector<Shown> old;
  {
    const std::lock_guard held(g_lock);
    for (const u64 h : stale)
      if (const auto it = g_by_handle.find(h); it != g_by_handle.end()) {
        if (it->second.now) old.push_back(std::move(*it->second.now));
        g_by_handle.erase(it);
      }
  }
  for (auto& s : old) retire_shown(std::move(s));
}

}  // namespace

void set_slots_hooks(const SlotsHooks& hooks) noexcept { g_hooks = hooks; }

std::shared_ptr<void> show(u64 handle, u64 title, u64 at) {
  std::optional<Shown> old;
  std::shared_ptr<void> resource;
  {
    const std::lock_guard held(g_lock);
    std::optional<Shown> shown;
    if (const auto b = g_built.find(title); b != g_built.end())
      shown = b->second;
    else
      shown = empty();
    if (!shown) {
      g_unready.fetch_add(1, std::memory_order_relaxed);
      auto& s = g_by_handle[handle];
      if (s.now) old = std::move(s.now);
      s = Slot{title, std::nullopt};
    } else {
      if (g_hooks.write_view == nullptr || !g_hooks.write_view(at, shown->gpu)) return nullptr;
      resource = shown->resource;
      auto& s = g_by_handle[handle];
      if (s.now) old = std::move(s.now);
      s = Slot{title, std::move(shown)};
    }
  }
  // What it showed before goes once the submissions running now have finished.
  if (old) retire_shown(std::move(*old));
  return resource;
}

std::optional<Shown> shown_built(u64 dest, const Shown& shown) {
  std::vector<std::shared_ptr<void>> old;
  {
    const std::lock_guard held(g_lock);
    const auto b = g_built.find(dest);
    if (b == g_built.end() || b->second.gpu != shown.gpu) return shown;
    // Built in place: the slots show this buffer already, and keep what it
    // holds now.
    const auto keep_now = [&](Shown& now) {
      if (now.gpu != shown.gpu) return;
      old.push_back(std::exchange(now.holds, shown.holds));
      old.push_back(std::exchange(now.span, shown.span));
    };
    keep_now(b->second);
    for (auto& [h, s] : g_by_handle)
      if (s.title == dest && s.now) keep_now(*s.now);
  }
  for (auto& p : old) retire(std::move(p));
  return std::nullopt;
}

void remade(u64 dest, Shown shown) {
  g_retired.fetch_add(1, std::memory_order_relaxed);
  g_run.fetch_add(1, std::memory_order_relaxed);
  std::vector<u64> handles;
  std::optional<Shown> old;
  {
    const std::lock_guard held(g_lock);
    const u64 gpu = shown.gpu;
    if (const auto b = g_built.find(dest); b != g_built.end()) old = std::move(b->second);
    g_built.insert_or_assign(dest, std::move(shown));
    for (const auto& [h, s] : g_by_handle)
      if (s.title == dest && (!s.now || s.now->gpu != gpu)) handles.push_back(h);
  }
  if (old) retire_shown(std::move(*old));
  // Only a slot that still holds a view of this top level: one the title
  // wrote with another view since leaves.
  std::vector<u64> now, stale;
  for (const u64 h : handles) {
    const auto at = g_hooks.structure_view_at != nullptr ? g_hooks.structure_view_at(h) : std::nullopt;
    (at == dest ? now : stale).push_back(h);
  }
  drop_stale(stale);
  for (const u64 h : now)
    if (g_hooks.remake != nullptr) g_hooks.remake(h);
}

bool heap_structures(std::string_view hash, const Keep& keep) {
  if (!empty()) {
    if (g_hooks.dropped != nullptr) g_hooks.dropped(hash);
    return false;
  }
  g_dispatches.fetch_add(1, std::memory_order_relaxed);
  // A slot the title wrote with another view since is let go of here.
  std::vector<std::pair<u64, u64>> entries;
  {
    const std::lock_guard held(g_lock);
    for (const auto& [h, s] : g_by_handle) entries.emplace_back(h, s.title);
  }
  std::vector<u64> stale;
  for (const auto& [h, t] : entries) {
    const auto at = g_hooks.structure_view_at != nullptr ? g_hooks.structure_view_at(h) : std::nullopt;
    if (at != t) stale.push_back(h);
  }
  drop_stale(stale);
  std::vector<u64> unmade;
  {
    const std::lock_guard held(g_lock);
    for (const auto& [h, s] : g_by_handle)
      if (!s.now) unmade.push_back(h);
  }
  for (const u64 h : unmade)
    if (g_hooks.remake != nullptr) g_hooks.remake(h);
  std::vector<u64> titles;
  usize shown = 0;
  {
    const std::lock_guard held(g_lock);
    for (const auto& [h, s] : g_by_handle) {
      if (s.now) {
        ++shown;
        keep(s.now->resource);
        if (s.now->span) keep(s.now->span);
        if (s.now->holds) keep(s.now->holds);
      }
      if (std::ranges::find(titles, s.title) == titles.end()) titles.push_back(s.title);
    }
  }
  // The structure at each title address now (an in-place rebuild changes what
  // a top level holds).
  for (const u64 t : titles) {
    const auto top = g_hooks.top_at != nullptr ? g_hooks.top_at(t) : std::nullopt;
    if (!top) continue;
    keep(top->resource);
    if (top->span) keep(top->span);
    if (top->holds) keep(top->holds);
  }
  if (shown == 0) {
    g_none_shown.fetch_add(1, std::memory_order_relaxed);
    static std::once_flag said;
    std::call_once(said, [&] {
      log_text(Level::Warn, kModule,
               std::format("host ray tracing: a program that picks structures from the view heap is dispatched while "
                           "no heap slot shows a structure: a slot its records name holds no structure view of the "
                           "layer's hash={}",
                           hash));
    });
  }
  return true;
}

void ended_shown(u64 dest) {
  std::optional<Shown> old;
  {
    const std::lock_guard held(g_lock);
    if (const auto b = g_built.find(dest); b != g_built.end()) {
      old = std::move(b->second);
      g_built.erase(b);
    }
  }
  // The heap slots that show it keep it until the title writes them again.
  if (old) retire_shown(std::move(*old));
}

SlotCounts slot_counts() {
  SlotCounts c;
  const auto e = empty();
  {
    const std::lock_guard held(g_lock);
    for (const auto& [h, s] : g_by_handle) {
      if (!s.now) continue;
      if (e && s.now->gpu == e->gpu)
        ++c.empty;
      else
        ++c.host;
    }
  }
  c.retired = g_retired.load();
  c.run = g_run.load();
  c.unready = g_unready.load();
  c.dispatches = g_dispatches.load();
  c.none_shown = g_none_shown.load();
  return c;
}

void detail::reset_slots_for_test() {
  {
    const std::lock_guard held(g_lock);
    g_by_handle.clear();
    g_built.clear();
  }
  for (auto* a : {&g_retired, &g_run, &g_unready, &g_dispatches, &g_none_shown}) *a = 0;
  g_hooks = {};
}

}  // namespace larp::gpu::rt
