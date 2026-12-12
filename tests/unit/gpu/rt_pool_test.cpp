// Host ray tracing's memory (rt.rs): free runs first fit and joined, the
// positions' pool's ranges given back by their last holder (and holding a
// span in a reserved pool), copy sizes, the slots, and the prebuilt
// structures' slabs: ranges on 256 bytes, a slab of its own past half of
// one, a slab let go with its last lease.
#include <vector>

#include "check.h"
#include "larp/gpu/rt_pool.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

TEST(gpu_rt_free_runs_are_taken_first_fit_and_joined) {
  rt::Runs r(100);
  CHK(r.take(10) == 0u && r.take(20) == 10u && r.take(71) == std::nullopt && r.take(70) == 30u);
  CHK(r.runs().empty());
  r.give(10, 20);
  r.give(50, 10);
  CHK(r.take(30) == std::nullopt);
  r.give(30, 20);  // joins both sides
  CHK((r.runs() == std::map<u64, u64>{{10, 50}}));
  r.give(0, 10);
  CHK((r.runs() == std::map<u64, u64>{{0, 60}}));
}

TEST(gpu_rt_slots_pool_size_and_copy_sizes) {
  CHK(rt::kSlotInstances == 248 && rt::instances_view(248) == 0u && rt::instances_view(251) == 3u);
  CHK(!rt::instances_view(252) && !rt::instances_view(10));
  CHK(rt::is_positions_slot(254) && rt::is_positions_slot(249) && !rt::is_positions_slot(253));
  CHK(rt::pool_bytes_from(std::nullopt) == 512ull << 20 && rt::pool_bytes_from(" 64 ") == 64ull << 20);
  CHK(rt::pool_bytes_from("0") == 512ull << 20 && rt::pool_bytes_from("4096") == 512ull << 20);
  CHK(rt::pool_bytes_from("4095") == 4095ull << 20 && rt::pool_bytes_from("x") == 512ull << 20);
  D3D12_RAYTRACING_GEOMETRY_DESC g[3]{};
  g[0].Triangles.VertexCount = 30;
  g[0].Triangles.VertexBuffer.StartAddress = 1;
  g[0].Triangles.IndexFormat = DXGI_FORMAT_R16_UINT;
  g[0].Triangles.IndexCount = 99;  // 33 triangles
  g[1].Triangles.VertexCount = 31;  // not indexed: 10 triangles
  g[1].Triangles.VertexBuffer.StartAddress = 1;
  g[2].Triangles.VertexCount = 30;  // no vertex buffer: none
  CHK(rt::triangles_of(g[0]) == 33 && rt::triangles_of(g[1]) == 10 && rt::triangles_of(g[2]) == 0);
  CHK(rt::copy_len(g) == std::pair<u64, u64>{4 * 5 + 36 * 43, 43});
}

namespace {
int g_spans = 0;
bool g_span_room = true;
std::vector<std::shared_ptr<void>> g_retired;
int g_buffers = 0;
}  // namespace

TEST(gpu_rt_pool_ranges_go_back_with_their_last_holder) {
  rt::detail::reset_for_test();
  rt::PoolHooks h;
  h.span = [](const std::shared_ptr<void>&, u64, u64) -> std::shared_ptr<void> {
    if (!g_span_room) return nullptr;
    ++g_spans;
    return std::shared_ptr<void>(new int(0), [](void* p) {
      --g_spans;
      delete static_cast<int*>(p);
    });
  };
  rt::set_pool_hooks(h);
  // Before the pool: none.
  CHK(rt::allocate(16, 0, false) == nullptr);
  rt::open_pool(1024, nullptr);
  auto a = rt::allocate(100, 3, false);  // on 16: 112
  auto b = rt::allocate(4, 0, true);     // at least 16
  REQUIRE(a && b);
  CHK(a->at == 0 && a->len == 112 && b->at == 112 && b->len == 16 && b->array);
  auto c = rt::pool_counts();
  CHK(c.used == 128 && c.copies == 1 && c.triangles == 3 && c.arrays == 1 && c.array_bytes == 16);
  // No room: refused, counted.
  CHK(rt::allocate(1024, 0, false) == nullptr && rt::pool_counts().refused == 1);
  // A holder keeps it; the last lets it go.
  auto held = a;
  a.reset();
  CHK(rt::pool_counts().copies == 1);
  held.reset();
  c = rt::pool_counts();
  CHK(c.copies == 0 && c.triangles == 0 && c.used == 16 && c.most == 128);
  CHK(rt::allocate(112, 0, false)->at == 0);  // dropped at once: given back again
  b.reset();
  CHK(rt::pool_counts().used == 0);

  // A reserved pool: each range holds its span; none, refused.
  rt::open_pool(1024, std::make_shared<int>(0));
  auto s = rt::allocate(64, 1, false);
  REQUIRE(s != nullptr);
  CHK(g_spans == 1 && s->span != nullptr);
  g_span_room = false;
  CHK(rt::allocate(64, 1, false) == nullptr && rt::pool_counts().refused == 2 && rt::pool_counts().used == 64);
  g_span_room = true;
  s.reset();
  CHK(g_spans == 0 && rt::pool_counts().used == 0);
  rt::detail::reset_for_test();
}

TEST(gpu_rt_prebuilt_structures_lease_ranges_of_slabs) {
  rt::detail::reset_for_test();
  g_retired.clear();
  g_buffers = 0;
  rt::PoolHooks h;
  h.slab_buffer = [](u64) -> std::optional<rt::Buffer> {
    ++g_buffers;
    return rt::Buffer{std::make_shared<int>(g_buffers), 0x10'0000'0000ull * g_buffers};
  };
  h.retire = [](std::shared_ptr<void> r) { g_retired.push_back(std::move(r)); };
  rt::set_pool_hooks(h);
  auto a = rt::Lease::take(100);
  auto b = rt::Lease::take(300);
  REQUIRE(a && b);
  CHK(a->len() == 256 && b->len() == 512 && a->gpu() == 0x10'0000'0000ull && b->gpu() == 0x10'0000'0100ull);
  CHK(a->resource() == b->resource() && g_buffers == 1);
  // Over half a slab: a slab of its own, of its size.
  auto own = rt::Lease::take(rt::kSlabOwn + 1);
  REQUIRE(own != nullptr);
  CHK(g_buffers == 2 && own->gpu() == 0x20'0000'0000ull && own->len() == rt::kSlabOwn + 256);
  auto c = rt::slab_counts();
  CHK(c.leases == 3 && c.slabs == 2 && c.own == 1 && c.bytes == rt::kSlab + rt::kSlabOwn + 256);
  // A slab whose last range goes is retired.
  own.reset();
  CHK(g_retired.size() == 1 && rt::slab_counts().slabs == 1);
  a.reset();
  CHK(g_retired.size() == 1);
  // Its space is first fit again.
  auto again = rt::Lease::take(200);
  CHK(again && again->gpu() == 0x10'0000'0000ull);
  again.reset();
  b.reset();
  c = rt::slab_counts();
  CHK(g_retired.size() == 2 && c.slabs == 0 && c.leases == 0 && c.made == 2 && c.released == 2);
  // No buffer: none.
  h.slab_buffer = nullptr;
  rt::set_pool_hooks(h);
  CHK(rt::Lease::take(10) == nullptr);
  rt::detail::reset_for_test();
}
