// larp-gpu rt.rs: the title's structure copies (see rt_copy.h).
#include "larp/gpu/rt_copy.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>
#include <vector>

#include "larp/core/log.h"

namespace larp::gpu::rt {
namespace {

constexpr std::string_view kModule = "larp_gpu::rt";

CopyHooks g_hooks;
std::atomic<u64> g_calls{0}, g_copies{0}, g_other_mode{0}, g_without{0}, g_no_list{0}, g_compacted{0},
    g_compacted_from{0}, g_compacted_to{0}, g_unflagged{0}, g_unread{0}, g_positions{0};
std::mutex g_said_lock;
std::vector<u32> g_said_modes;

}  // namespace

void set_copy_hooks(const CopyHooks& hooks) noexcept { g_hooks = hooks; }

CopySize copy_size(const Structure& from, u32 mode) {
  CopySize c;
  if (mode == kCopyCompact) {
    if (!from.compactable) {
      g_unflagged.fetch_add(1, std::memory_order_relaxed);
    } else {
      c.compact = from.compacted_size();
      if (!c.compact) g_unread.fetch_add(1, std::memory_order_relaxed);
    }
  }
  c.size = c.compact.value_or(from.size);
  return c;
}

Structure copied_record(const Structure& from, const CopySize& sized, std::shared_ptr<void> resource, u64 gpu,
                        std::shared_ptr<void> span) {
  Structure s;
  s.resource = std::move(resource);
  s.gpu = gpu;
  s.size = sized.size;
  s.span = std::move(span);
  s.top = from.top;
  // A compacted structure takes updates as its source did and is not
  // compacted again; a clone keeps the source's flags and compacted sizes.
  s.updatable = from.updatable;
  if (!sized.compact) {
    s.compactable = from.compactable;
    s.compacted = from.compacted;
    s.updated = from.updated;
  }
  s.holds = from.holds;
  s.ranges = from.ranges;
  return s;
}

void copied(usize list, u64 dest, u64 source, u32 mode) {
  if (g_hooks.ready == nullptr || !g_hooks.ready()) return;
  g_calls.fetch_add(1, std::memory_order_relaxed);
  if (mode != kCopyCompact && mode != kCopyClone) {
    g_other_mode.fetch_add(1, std::memory_order_relaxed);
    const std::lock_guard held(g_said_lock);
    if (std::ranges::find(g_said_modes, mode) == g_said_modes.end()) {
      g_said_modes.push_back(mode);
      log_text(Level::Warn, kModule,
               std::format("host ray tracing: a structure copy of a mode other than clone and compact; made as a "
                           "clone mode={}",
                           mode));
    }
  }
  // The source as it stands now; the map is not held over the title's arena
  // entries (placed) nor the recording.
  const auto from = with_structure(source, [](const Structure* s) { return s ? std::optional(*s) : std::nullopt; });
  if (!from) {
    g_without.fetch_add(1, std::memory_order_relaxed);
    (void)gone(dest);
    return;
  }
  const CopySize sized = copy_size(*from, mode);
  // At the destination, in its block, when it fits the range the title gave it.
  const auto at = g_hooks.placed != nullptr
                      ? g_hooks.placed(dest, sized.size, sized.compact ? "a compaction copy" : "a copy")
                      : std::nullopt;
  if (!at) return;
  // The copy's positions: the destination's own range again where it holds
  // them, else a new one.
  std::optional<PoolRange> range;
  if (from->range) {
    range = with_structure(dest, [&](const Structure* d) -> std::optional<PoolRange> {
      if (d == nullptr || d->top != from->top || !d->range || d->range_len < from->range_len) return std::nullopt;
      return PoolRange{d->range, d->range_at, d->range_len};
    });
    if (!range && g_hooks.allocate != nullptr) range = g_hooks.allocate(from->range_len, from->range_triangles, from->top);
    if (from->top && !range) {
      // No room for the instance array: no host structure.
      (void)gone(dest);
      return;
    }
  }
  CopyRecording r;
  r.dest_gpu = dest;
  r.dest_resource = at->resource;
  r.source_gpu = from->gpu;
  r.source_resource = from->resource;
  r.compact = sized.compact.has_value();
  if (from->range && range) {
    r.positions = std::pair{from->range_at, range->at};
    r.positions_len = from->range_len;
  }
  r.source_span = from->span;
  r.dest_span = at->span;
  if (g_hooks.record == nullptr || !g_hooks.record(list, r)) {
    g_no_list.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  if (sized.compact) {
    g_compacted.fetch_add(1, std::memory_order_relaxed);
    g_compacted_from.fetch_add(from->size, std::memory_order_relaxed);
    g_compacted_to.fetch_add(*sized.compact, std::memory_order_relaxed);
  }
  if (r.positions) g_positions.fetch_add(1, std::memory_order_relaxed);
  Structure s = copied_record(*from, sized, at->resource, dest, at->span);
  if (range) {
    s.range = range->keep;
    s.range_at = range->at;
    s.range_len = range->len;
    s.range_triangles = from->range_triangles;
  }
  put(dest, std::move(s));
  g_copies.fetch_add(1, std::memory_order_relaxed);
}

CopyCounts copy_counts() {
  CopyCounts c;
  c.calls = g_calls.load();
  c.copies = g_copies.load();
  c.other_mode = g_other_mode.load();
  c.without = g_without.load();
  c.no_list = g_no_list.load();
  c.compacted = g_compacted.load();
  c.compacted_from = g_compacted_from.load();
  c.compacted_to = g_compacted_to.load();
  c.unflagged = g_unflagged.load();
  c.unread = g_unread.load();
  c.positions_copied = g_positions.load();
  return c;
}

void detail::reset_copy_for_test() {
  for (auto* a : {&g_calls, &g_copies, &g_other_mode, &g_without, &g_no_list, &g_compacted, &g_compacted_from,
                  &g_compacted_to, &g_unflagged, &g_unread, &g_positions})
    *a = 0;
  {
    const std::lock_guard held(g_said_lock);
    g_said_modes.clear();
  }
  g_hooks = {};
}

}  // namespace larp::gpu::rt
