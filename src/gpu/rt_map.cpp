// larp-gpu rt.rs: the map of host structures (see rt_map.h).
#include "larp/gpu/rt_map.h"

#include <algorithm>
#include <mutex>
#include <shared_mutex>

namespace larp::gpu::rt {
namespace {

MapHooks g_hooks;

std::shared_mutex g_map_lock;
std::map<u64, Structure> g_map;

// Changes of what a top level's instance pass reads of the bottom levels,
// counted under the map's lock: `live` makes its table again only after one.
std::atomic<u64> g_bottoms{1};

std::mutex g_live_lock;
std::optional<std::pair<u64, std::shared_ptr<const Live>>> g_live;

std::mutex g_slots_lock;
std::map<u64, PostSlot> g_slots;

struct Array {
  std::shared_ptr<void> range;
  u64 len = 0;
  u32 at = 0;
};
std::mutex g_arrays_lock;
std::map<u64, Array> g_arrays;

std::atomic<u64> g_freed{0}, g_freed_other{0}, g_ended_with_memory{0}, g_ended_unleased{0}, g_tables{0},
    g_arrays_moved{0}, g_post_given{0};

// What the instance pass reads of a bottom level; none for a top level.
using Bottom = std::tuple<u64, const void*, const void*, std::optional<std::tuple<u64, u32, u32>>>;
std::optional<Bottom> bottom(const Structure& s) {
  if (s.top) return std::nullopt;
  return Bottom{s.gpu, s.resource.get(), s.range.get(), s.chunks};
}

std::optional<Structure> gone_locked(u64 at) {
  const auto it = g_map.find(at);
  if (it == g_map.end()) return std::nullopt;
  std::optional<Structure> old(std::move(it->second));
  g_map.erase(it);
  if (!old->top) g_bottoms.fetch_add(1, std::memory_order_relaxed);
  return old;
}

// The structure at `at`, taken out of the map, ends; dropped with no lock of
// the map held.
void ended(u64 at, std::optional<Structure> gone_now) {
  if (g_hooks.ended != nullptr) g_hooks.ended(at);
  gone_now.reset();
}

}  // namespace

void set_map_hooks(const MapHooks& hooks) noexcept { g_hooks = hooks; }

u64 qword(const PostSlot& slot) noexcept {
  if (!slot.first || slot.first->data == nullptr) return 0;
  return slot.first->data[slot.second];
}

std::optional<u64> Structure::compacted_size() const noexcept {
  for (const auto* slot : {&updated, &compacted}) {
    if (!*slot) continue;
    const u64 n = qword(**slot);
    if (n != 0) return n <= size ? std::optional<u64>(n) : std::nullopt;
  }
  return std::nullopt;
}

bool Structure::resized() const noexcept {
  const auto written = [](const std::optional<PostSlot>& slot) { return slot ? qword(*slot) : u64{0}; };
  const u64 update = written(updated), build = written(compacted);
  return update != 0 && build != 0 && update != build;
}

void put(u64 at, Structure s) {
  std::optional<Structure> old;
  {
    const std::unique_lock held(g_map_lock);
    const auto now = bottom(s);
    auto it = g_map.find(at);
    std::optional<Bottom> before;
    if (it != g_map.end()) {
      before = bottom(it->second);
      old.emplace(std::move(it->second));
      it->second = std::move(s);
    } else {
      g_map.emplace(at, std::move(s));
    }
    if (now != before) g_bottoms.fetch_add(1, std::memory_order_relaxed);
  }
  old.reset();  // dropped outside the lock
}

std::optional<Structure> gone(u64 at) {
  const std::unique_lock held(g_map_lock);
  return gone_locked(at);
}

std::vector<std::pair<u64, Structure>> gone_in(u64 at, u64 len) {
  std::vector<std::pair<u64, Structure>> out;
  const std::unique_lock held(g_map_lock);
  std::vector<u64> names;
  for (auto it = g_map.lower_bound(at); it != g_map.end() && it->first < at + len; ++it) names.push_back(it->first);
  for (const u64 n : names)
    if (auto s = gone_locked(n)) out.emplace_back(n, std::move(*s));
  return out;
}

void end_at(u64 at) {
  auto old = gone(at);
  (old ? g_freed : g_freed_other).fetch_add(1, std::memory_order_relaxed);
  ended(at, std::move(old));
}

void end_in(u64 at, u64 len) {
  for (auto& [name, s] : gone_in(at, len)) ended(name, std::move(s));
}

void released(u64 at, u64 len) {
  if (g_hooks.made == nullptr || !g_hooks.made() || len == 0) return;
  for (auto& [name, s] : gone_in(at, len)) {
    g_ended_with_memory.fetch_add(1, std::memory_order_relaxed);
    if (!s.lease) g_ended_unleased.fetch_add(1, std::memory_order_relaxed);
    ended(name, std::move(s));
  }
}

std::shared_ptr<const Live> live() {
  const std::lock_guard kept(g_live_lock);
  auto made = std::make_shared<Live>();
  auto holds = std::make_shared<Holds>();
  auto ranges = std::make_shared<std::vector<std::shared_ptr<void>>>();
  u64 at = 0;
  {
    const std::shared_lock held(g_map_lock);
    at = g_bottoms.load(std::memory_order_relaxed);
    if (g_live && g_live->first == at) return g_live->second;
    for (const auto& [name, s] : g_map) {
      if (s.top) continue;
      made->table.push_back(name);
      made->table.push_back(s.gpu);
      made->offsets.push_back(s.range ? s.range_at : Structure::kNoCopy);
      holds->buffers.push_back(s.resource);
      if (s.lease) holds->leases.push_back(s.lease);
      if (s.span) holds->spans.push_back(s.span);
      if (s.range) ranges->push_back(s.range);
    }
  }
  // Each buffer once.
  auto& b = holds->buffers;
  std::ranges::sort(b, {}, [](const auto& p) { return p.get(); });
  b.erase(std::unique(b.begin(), b.end(), [](const auto& x, const auto& y) { return x.get() == y.get(); }), b.end());
  made->holds = std::move(holds);
  made->ranges = std::move(ranges);
  g_tables.fetch_add(1, std::memory_order_relaxed);
  g_live.emplace(at, made);
  return made;
}

void answer_slot(u64 title_slot, PostSlot slot) {
  const std::lock_guard held(g_slots_lock);
  g_slots.insert_or_assign(title_slot, std::move(slot));
}

std::optional<PostSlot> size_copied(u64 from, u64 len) {
  if (len != 8) return std::nullopt;
  const std::lock_guard held(g_slots_lock);
  const auto it = g_slots.find(from);
  if (it == g_slots.end()) return std::nullopt;
  g_post_given.fetch_add(1, std::memory_order_relaxed);
  return it->second;
}

void array_put(u64 name, std::shared_ptr<void> range, u64 len, u32 at) {
  std::optional<Array> old;
  {
    const std::lock_guard held(g_arrays_lock);
    if (const auto it = g_arrays.find(name); it != g_arrays.end()) {
      old.emplace(std::move(it->second));
      g_arrays_moved.fetch_add(1, std::memory_order_relaxed);
    }
    g_arrays.insert_or_assign(name, Array{std::move(range), len, at});
  }
}

std::shared_ptr<void> array_at(u64 name, u64 len) {
  const std::lock_guard held(g_arrays_lock);
  const auto it = g_arrays.find(name);
  return it != g_arrays.end() && it->second.len >= len ? it->second.range : nullptr;
}

std::optional<std::pair<std::shared_ptr<void>, u32>> array_with_offset(u64 name, u64 len) {
  const std::lock_guard held(g_arrays_lock);
  const auto it = g_arrays.find(name);
  if (it == g_arrays.end() || it->second.len < len) return std::nullopt;
  return std::pair{it->second.range, it->second.at};
}

void arrays_end(u64 at, u64 len) {
  std::vector<Array> ended_now;
  {
    const std::lock_guard held(g_arrays_lock);
    const u64 to = at + std::max<u64>(len, 1);
    for (auto it = g_arrays.lower_bound(at); it != g_arrays.end() && it->first < to;) {
      ended_now.push_back(std::move(it->second));
      it = g_arrays.erase(it);
    }
  }
  // (dropped outside the lock: the pool's lock is taken as they go)
}

MapCounts map_counts() {
  MapCounts c;
  {
    const std::shared_lock held(g_map_lock);
    c.structures = g_map.size();
    for (const auto& [name, s] : g_map) c.tops += s.top ? 1 : 0;
  }
  c.freed = g_freed.load();
  c.freed_other = g_freed_other.load();
  c.ended_with_memory = g_ended_with_memory.load();
  c.ended_unleased = g_ended_unleased.load();
  c.tables = g_tables.load();
  c.arrays_moved = g_arrays_moved.load();
  c.post_given = g_post_given.load();
  return c;
}

std::shared_mutex& detail::map_lock() { return g_map_lock; }
const std::map<u64, Structure>& detail::map_for_read() { return g_map; }

void detail::reset_for_test() {
  {
    const std::unique_lock held(g_map_lock);
    g_map.clear();
    g_bottoms.fetch_add(1);
  }
  {
    const std::lock_guard held(g_live_lock);
    g_live.reset();
  }
  {
    const std::lock_guard held(g_slots_lock);
    g_slots.clear();
  }
  {
    const std::lock_guard held(g_arrays_lock);
    g_arrays.clear();
  }
  for (auto* a : {&g_freed, &g_freed_other, &g_ended_with_memory, &g_ended_unleased, &g_tables, &g_arrays_moved,
                  &g_post_given})
    *a = 0;
  g_hooks = {};
}

}  // namespace larp::gpu::rt
