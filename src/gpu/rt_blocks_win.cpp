// larp-gpu rt.rs: the title's structure memory (see rt_blocks.h).
#include "larp/gpu/rt_blocks.h"

#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <vector>

#include "larp/core/log.h"

namespace larp::gpu::rt {
namespace {

constexpr std::string_view kModule = "larp_gpu::rt";

BlocksHooks g_hooks;

struct Block {
  std::shared_ptr<void> resource;
  std::shared_ptr<void> sparse;
  // The size the title asked for, and the buffer's bytes.
  u64 len = 0;
  u64 width = 0;
  // The title's arena lies over it.
  bool arena = false;
};

// The blocks alive by card address, and the addresses of blocks the title's
// own function made where no buffer could be made.
std::mutex g_lock;
std::map<u64, Block> g_by_gpu;
std::set<u64> g_title;

std::atomic<u64> g_made{0}, g_released{0}, g_title_made{0}, g_larger{0}, g_unplaced{0}, g_freed_neither{0},
    g_aside{0}, g_met_at_open{0};
std::atomic<u32> g_said_neither{0}, g_said_larger{0};

bool ready() { return g_hooks.ready != nullptr && g_hooks.ready(); }
bool made() { return g_hooks.made != nullptr && g_hooks.made(); }
bool in_arena(u64 at) { return g_hooks.in_arena != nullptr && g_hooks.in_arena(at); }
u64 handed_out(u64 at) { return g_hooks.handed_out != nullptr ? g_hooks.handed_out(at) : 0; }
void end_at(u64 at) {
  if (g_hooks.end_at != nullptr) g_hooks.end_at(at);
}
void arrays_end(u64 at, u64 len) {
  if (g_hooks.arrays_end != nullptr) g_hooks.arrays_end(at, len);
}

// The block `dest` lies in: its buffer, the range the title gave it (the
// arena's size entry in the arena's block, the block's size at its own
// address, else 0), and its reserved buffer with `dest`'s offset. Calls the
// arena's entries with no lock of the layer held.
struct At {
  std::shared_ptr<void> resource;
  u64 range = 0;
  std::shared_ptr<void> sparse;
  u64 offset = 0;
};
std::optional<At> range_at(u64 dest) {
  const bool arena = in_arena(dest);
  const u64 handed = arena ? handed_out(dest) : 0;
  const std::lock_guard held(g_lock);
  auto it = g_by_gpu.upper_bound(dest);
  if (it == g_by_gpu.begin()) return std::nullopt;
  --it;
  auto& [base, b] = *it;
  if (dest >= base + b.len) return std::nullopt;
  u64 range = 0;
  if (arena) {
    b.arena = true;
    range = handed;
  } else if (dest == base) {
    range = b.len;
  }
  return At{b.resource, range, b.sparse, dest - base};
}

}  // namespace

void set_blocks_hooks(const BlocksHooks& hooks) noexcept { g_hooks = hooks; }

std::optional<StructureBuffer> structure_buffer(u64 size, std::string_view what, bool reserved) {
  if (g_hooks.make == nullptr) return std::nullopt;
  // Kept aside until the loop ends, so that the next is not the same range.
  std::vector<StructureBuffer> aside;
  for (;;) {
    auto made_now = g_hooks.make(size, reserved);
    if (!made_now || !made_now->resource) return std::nullopt;
    if (g_hooks.meets_window == nullptr || !g_hooks.meets_window(made_now->gpu, made_now->width)) return made_now;
    g_aside.fetch_add(1, std::memory_order_relaxed);
    if (aside.size() >= kAsideMost) {
      log_text(Level::Warn, kModule,
               std::format("host ray tracing: every structure buffer made met streamed memory's address range; none "
                           "is made tries={} size={} what={}",
                           kAsideMost + 1, size, what));
      return std::nullopt;
    }
    aside.push_back(std::move(*made_now));
  }
}

u64 block(u64 size, TitleAlloc title, void* ctx) {
  if (!ready()) return title(ctx, size);
  auto made_now = structure_buffer(size, "ray tracing structure memory", true);
  if (!made_now) {
    g_title_made.fetch_add(1, std::memory_order_relaxed);
    static std::once_flag said;
    std::call_once(said, [&] {
      log_text(Level::Warn, kModule,
               std::format("host ray tracing: no buffer for a block of the title's structure memory; the title's "
                           "function makes it in title memory, and no structure is built in it size={}",
                           size));
    });
    const u64 at = title(ctx, size);
    if (at != 0) {
      const std::lock_guard held(g_lock);
      g_title.insert(at);
    }
    return at;
  }
  const u64 gpu = made_now->gpu;
  {
    const std::lock_guard held(g_lock);
    g_by_gpu.insert_or_assign(gpu, Block{std::move(made_now->resource), std::move(made_now->sparse), size,
                                         made_now->width, false});
  }
  g_made.fetch_add(1, std::memory_order_relaxed);
  log_text(Level::Trace, kModule,
           std::format("host ray tracing: a block of the title's structure memory made at={:#x} size={}", gpu, size));
  return gpu;
}

bool freed(u64 at) {
  if (at == 0 || !made()) return true;
  // The title's arena first: its entries take a lock of the title's.
  if (in_arena(at) && handed_out(at) != 0) {
    end_at(at);
    arrays_end(at, 1);
    return true;
  }
  std::optional<Block> gone;
  bool title = false;
  {
    const std::lock_guard held(g_lock);
    if (const auto it = g_by_gpu.find(at); it != g_by_gpu.end()) {
      gone = std::move(it->second);
      g_by_gpu.erase(it);
    } else {
      title = g_title.erase(at) > 0;
    }
  }
  if (gone) {
    if (g_hooks.end_in != nullptr) g_hooks.end_in(at, gone->len);
    arrays_end(at, gone->len);
    g_released.fetch_add(1, std::memory_order_relaxed);
    // (a reserved block's memory goes once no span of it is left either)
    if (g_hooks.retire != nullptr) g_hooks.retire(std::move(gone->resource), std::move(gone->sparse));
    return false;
  }
  if (!title) {
    g_freed_neither.fetch_add(1, std::memory_order_relaxed);
    if (g_said_neither.fetch_add(1, std::memory_order_relaxed) < 8)
      log_text(Level::Warn, kModule,
               std::format("host ray tracing: the title frees structure memory at an address that is neither a range "
                           "its arena handed out nor a block; the title's function frees it (the first 8 are said) "
                           "at={:#x}",
                           at));
    end_at(at);
    arrays_end(at, 1);
  }
  return true;
}

std::optional<Placed> placed(u64 dest, u64 need, std::string_view what) {
  const auto refuse = [&](std::atomic<u64>* why) -> std::optional<Placed> {
    if (why != nullptr) why->fetch_add(1, std::memory_order_relaxed);
    end_at(dest);
    return std::nullopt;
  };
  const auto at = range_at(dest);
  if (!at || at->range == 0) return refuse(&g_unplaced);
  if (need > at->range) {
    if (g_said_larger.fetch_add(1, std::memory_order_relaxed) < 8)
      log_text(Level::Warn, kModule,
               std::format("host ray tracing: a structure's host size is larger than the range the title gave it; "
                           "refused (the first 8 are said) at={:#x} host={} range={} what={}",
                           dest, need, at->range, what));
    return refuse(&g_larger);
  }
  if (!at->sparse) return Placed{at->resource, nullptr};
  auto span = g_hooks.span != nullptr ? g_hooks.span(at->sparse, at->offset, need) : nullptr;
  if (!span) return refuse(nullptr);
  return Placed{at->resource, std::move(span)};
}

u64 window_opened(u64 base, u64 len) {
  u64 n = 0;
  {
    const std::lock_guard held(g_lock);
    for (const auto& [gpu, b] : g_by_gpu)
      if (gpu < base + len && base < gpu + b.width) ++n;
  }
  if (n > 0) {
    g_met_at_open.fetch_add(n, std::memory_order_relaxed);
    log_text(Level::Warn, kModule,
             std::format("host ray tracing: structure buffers made before streamed memory's range was reserved meet "
                         "it n={}",
                         n));
  }
  return n;
}

BlockCounts block_counts() {
  BlockCounts c;
  {
    const std::lock_guard held(g_lock);
    for (const auto& [gpu, b] : g_by_gpu) {
      (b.arena ? c.arena_blocks : c.other_blocks) += 1;
      (b.arena ? c.arena_bytes : c.other_bytes) += b.width;
    }
  }
  c.made = g_made.load();
  c.released = g_released.load();
  c.title = g_title_made.load();
  c.larger = g_larger.load();
  c.unplaced = g_unplaced.load();
  c.freed_neither = g_freed_neither.load();
  c.aside = g_aside.load();
  c.met_at_open = g_met_at_open.load();
  return c;
}

void detail::reset_for_test() {
  {
    const std::lock_guard held(g_lock);
    g_by_gpu.clear();
    g_title.clear();
  }
  for (auto* a : {&g_made, &g_released, &g_title_made, &g_larger, &g_unplaced, &g_freed_neither, &g_aside,
                  &g_met_at_open})
    *a = 0;
  g_said_neither = 0;
  g_said_larger = 0;
  g_hooks = {};
}

}  // namespace larp::gpu::rt
