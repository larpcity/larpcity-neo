// larp-gpu rt.rs: the positions' pool and the prebuilt structures' slabs (see
// rt_pool.h).
#include "larp/gpu/rt_pool.h"

#include <algorithm>
#include <atomic>
#include <mutex>

#include "larp/core/switch.h"

namespace larp::gpu::rt {
namespace {

PoolHooks g_hooks;

struct Pool {
  u64 size = 0;
  std::shared_ptr<void> sparse;
  Runs free{0};
  u64 used = 0, most = 0;
  u64 copies = 0, copy_bytes = 0, triangles = 0;
  u64 arrays = 0, array_bytes = 0;

  void give(const Range& r) {
    free.give(r.at, r.len);
    used -= r.len;
    if (r.array) {
      --arrays;
      array_bytes -= r.len;
    } else {
      --copies;
      copy_bytes -= r.len;
      triangles -= r.triangles;
    }
  }
};

// The pool's ranges (the reserved pool's lock is taken after this one).
std::mutex g_pool_lock;
std::optional<Pool> g_pool;
// A range given back after the pool was made again belongs to no pool.
std::atomic<u64> g_pool_epoch{0};
std::atomic<u64> g_refused{0}, g_arrays_refused{0};

struct Slab {
  std::shared_ptr<void> resource;
  u64 gpu = 0;
  u64 len = 0;
  Runs free{0};
  // Bytes leased.
  u64 used = 0;
};
struct Slabs {
  // In the order they were made: the order a range is looked for in.
  std::map<u64, Slab> by_id;
  u64 next = 0;
  u64 leases = 0, leased = 0;
  u64 made = 0, released = 0;
};
std::mutex g_slabs_lock;
Slabs g_slabs;

}  // namespace

void set_pool_hooks(const PoolHooks& hooks) noexcept { g_hooks = hooks; }

u64 pool_bytes_from(std::optional<std::string_view> value) {
  u64 mb = kPoolMb;
  if (value) {
    const std::string_view v = switches::detail::trimmed(*value);
    u64 n = 0;
    bool ok = !v.empty() && v.size() <= 9;
    for (const char c : v) {
      if (c < '0' || c > '9') ok = false;
      n = n * 10 + static_cast<u64>(c - '0');
    }
    if (ok && n >= 1 && n < 4096) mb = n;
  }
  return mb << 20;
}

u32 triangles_of(const D3D12_RAYTRACING_GEOMETRY_DESC& d) noexcept {
  const auto& t = d.Triangles;
  if (t.VertexCount == 0 || t.VertexBuffer.StartAddress == 0) return 0;
  return t.IndexFormat == DXGI_FORMAT_UNKNOWN ? t.VertexCount / 3 : t.IndexCount / 3;
}

std::pair<u64, u64> copy_len(std::span<const D3D12_RAYTRACING_GEOMETRY_DESC> geometries) noexcept {
  u64 triangles = 0;
  for (const auto& g : geometries) triangles += triangles_of(g);
  return {4 * (geometries.size() + 2) + 36 * triangles, triangles};
}

std::optional<u64> Runs::take(u64 len) {
  for (auto it = free_.begin(); it != free_.end(); ++it) {
    if (it->second < len) continue;
    const auto [at, run] = *it;
    free_.erase(it);
    if (run > len) free_.emplace(at + len, run - len);
    return at;
  }
  return std::nullopt;
}

void Runs::give(u64 at, u64 len) {
  u64 from = at, n = len;
  if (auto before = free_.lower_bound(at); before != free_.begin()) {
    --before;
    if (before->first + before->second == at) {
      from = before->first;
      n += before->second;
      free_.erase(before);
    }
  }
  if (const auto after = free_.find(at + len); after != free_.end()) {
    n += after->second;
    free_.erase(after);
  }
  free_.emplace(from, n);
}

void open_pool(u64 size, std::shared_ptr<void> sparse) {
  const std::lock_guard held(g_pool_lock);
  g_pool.emplace();
  g_pool->size = size;
  g_pool->sparse = std::move(sparse);
  g_pool->free = Runs(size);
  g_pool_epoch.fetch_add(1);
}

RangeRef allocate(u64 len, u64 triangles, bool array) {
  len = (std::max<u64>(len, 16) + 15) / 16 * 16;
  std::optional<Range> taken;
  std::shared_ptr<void> sparse;
  u64 epoch = 0;
  {
    const std::lock_guard held(g_pool_lock);
    if (!g_pool) return nullptr;
    Pool& p = *g_pool;
    if (const auto at = p.free.take(len)) {
      p.used += len;
      p.most = std::max(p.most, p.used);
      if (array) {
        ++p.arrays;
        p.array_bytes += len;
      } else {
        ++p.copies;
        p.copy_bytes += len;
        p.triangles += triangles;
      }
      taken = Range{*at, len, array ? 0 : triangles, array, nullptr};
    }
    sparse = p.sparse;
    epoch = g_pool_epoch.load();
  }
  // The range gives its bytes back when its last holder drops it.
  const auto give_back = [epoch](Range* r) {
    {
      const std::lock_guard held(g_pool_lock);
      if (g_pool && g_pool_epoch.load() == epoch) g_pool->give(*r);
    }
    delete r;  // its span dropped outside the pool's lock
  };
  if (taken) {
    std::shared_ptr<Range> r(new Range(std::move(*taken)), give_back);
    if (!sparse) return r;
    if (g_hooks.span != nullptr) r->span = g_hooks.span(sparse, r->at, r->len);
    if (r->span) return r;
    // (refused: no memory for its chunks; it gives its bytes back as it drops)
  }
  (array ? g_arrays_refused : g_refused).fetch_add(1, std::memory_order_relaxed);
  return nullptr;
}

PoolCounts pool_counts() {
  PoolCounts c;
  {
    const std::lock_guard held(g_pool_lock);
    if (g_pool) {
      const Pool& p = *g_pool;
      c = PoolCounts{p.size, p.used, p.most, p.copies, p.copy_bytes, p.triangles, p.arrays, p.array_bytes, 0, 0};
    }
  }
  c.refused = g_refused.load();
  c.arrays_refused = g_arrays_refused.load();
  return c;
}

std::unique_ptr<Lease> Lease::take(u64 size) {
  const u64 len = (std::max<u64>(size, 1) + 255) / 256 * 256;
  const std::lock_guard held(g_slabs_lock);
  Slabs& s = g_slabs;
  std::optional<std::pair<u64, u64>> found;
  if (len <= kSlabOwn) {
    for (auto& [id, b] : s.by_id)
      if (const auto at = b.free.take(len)) {
        found = std::pair{id, *at};
        break;
      }
  }
  if (!found) {
    const u64 whole = len > kSlabOwn ? len : kSlab;
    std::optional<Buffer> made = g_hooks.slab_buffer != nullptr ? g_hooks.slab_buffer(whole) : std::nullopt;
    if (!made || !made->resource) return nullptr;
    Slab slab{std::move(made->resource), made->gpu, whole, Runs(whole), 0};
    const auto at = slab.free.take(len);
    if (!at) return nullptr;
    const u64 id = s.next++;
    s.by_id.emplace(id, std::move(slab));
    ++s.made;
    found = std::pair{id, *at};
  }
  const auto [id, at] = *found;
  Slab& b = s.by_id.at(id);
  b.used += len;
  ++s.leases;
  s.leased += len;
  return std::unique_ptr<Lease>(new Lease(id, at, len, b.resource, b.gpu + at));
}

Lease::~Lease() {
  std::shared_ptr<void> emptied;
  {
    const std::lock_guard held(g_slabs_lock);
    Slabs& s = g_slabs;
    --s.leases;
    s.leased -= len_;
    if (const auto b = s.by_id.find(slab_); b != s.by_id.end()) {
      b->second.free.give(at_, len_);
      b->second.used -= len_;
      if (b->second.used == 0) {
        emptied = std::move(b->second.resource);
        s.by_id.erase(b);
        ++s.released;
      }
    }
  }
  resource_.reset();
  if (emptied && g_hooks.retire != nullptr) g_hooks.retire(std::move(emptied));
}

SlabCounts slab_counts() {
  const std::lock_guard held(g_slabs_lock);
  SlabCounts c;
  c.leases = g_slabs.leases;
  c.leased = g_slabs.leased;
  c.slabs = g_slabs.by_id.size();
  for (const auto& [id, b] : g_slabs.by_id) {
    c.bytes += b.len;
    if (b.len != kSlab) ++c.own;
  }
  c.made = g_slabs.made;
  c.released = g_slabs.released;
  return c;
}

void detail::reset_for_test() {
  {
    const std::lock_guard held(g_pool_lock);
    g_pool.reset();
    g_pool_epoch.fetch_add(1);
  }
  g_refused = 0;
  g_arrays_refused = 0;
  const std::lock_guard held(g_slabs_lock);
  g_slabs = Slabs{};
}

}  // namespace larp::gpu::rt
