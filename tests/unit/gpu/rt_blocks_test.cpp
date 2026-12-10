// Host ray tracing's title structure memory (rt.rs): blocks made as host
// buffers away from streamed memory's range (or by the title's function),
// what the title frees, where a build is placed, and the window check.
#include <vector>

#include "check.h"
#include "larp/gpu/rt_blocks.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

// The fake device: buffers at increasing card addresses, 1 MiB apart (or the
// size); streamed memory's window [kWindow, kWindow + 4 MiB).
constexpr u64 kWindow = 0x40'0000'0000ull;
u64 g_next = 0;
int g_made = 0;
bool g_reserved_ok = true;
bool g_ready = true;
std::vector<u64> g_ended, g_ended_in, g_retired;
int g_spans = 0;
u64 g_arena_at = 0, g_arena_handed = 0;

void install() {
  rt::detail::reset_for_test();
  g_next = 0x10'0000'0000ull;
  g_made = 0;
  g_reserved_ok = true;
  g_ready = true;
  g_ended.clear();
  g_ended_in.clear();
  g_retired.clear();
  g_spans = 0;
  g_arena_at = g_arena_handed = 0;
  rt::BlocksHooks h;
  h.ready = [] { return g_ready; };
  h.made = [] { return true; };
  h.make = [](u64 size, bool reserved) -> std::optional<rt::StructureBuffer> {
    ++g_made;
    const u64 width = reserved && g_reserved_ok ? (size + 0xFFFF) / 0x10000 * 0x10000 : size;
    const u64 gpu = g_next;
    g_next += std::max<u64>(width, 1 << 20);
    return rt::StructureBuffer{std::make_shared<int>(g_made),
                               reserved && g_reserved_ok ? std::make_shared<int>(0) : nullptr, gpu, width};
  };
  h.meets_window = [](u64 gpu, u64 width) { return gpu < kWindow + (4 << 20) && kWindow < gpu + width; };
  h.in_arena = [](u64 at) { return g_arena_at != 0 && at >= g_arena_at && at < g_arena_at + 0x10000; };
  h.handed_out = [](u64 at) { return at == g_arena_at ? u64{0} : g_arena_handed; };
  h.end_at = [](u64 at) { g_ended.push_back(at); };
  h.end_in = [](u64 at, u64) { g_ended_in.push_back(at); };
  h.span = [](const std::shared_ptr<void>&, u64, u64) -> std::shared_ptr<void> {
    if (g_spans < 0) return nullptr;
    ++g_spans;
    return std::make_shared<int>(0);
  };
  h.retire = [](std::shared_ptr<void>, std::shared_ptr<void>) { g_retired.push_back(1); };
  rt::set_blocks_hooks(h);
}

u64 title_alloc(void* ctx, u64 size) {
  ++*static_cast<int*>(ctx);
  return size == 0 ? 0 : 0x7000'0000ull;
}

}  // namespace

TEST(gpu_rt_structure_buffers_keep_off_streamed_memorys_range) {
  install();
  g_next = kWindow;  // the first four meet the window
  const auto b = rt::structure_buffer(4096, "test", false);
  REQUIRE(b.has_value());
  CHK(b->gpu == kWindow + (4 << 20) && g_made == 5 && rt::block_counts().aside == 4);
  // Every one meets it: none, after kAsideMost + 1 tries.
  install();
  rt::set_blocks_hooks([] {
    rt::BlocksHooks x;
    x.make = [](u64 size, bool) -> std::optional<rt::StructureBuffer> {
      ++g_made;
      return rt::StructureBuffer{std::make_shared<int>(0), nullptr, kWindow, size};
    };
    x.meets_window = [](u64, u64) { return true; };
    return x;
  }());
  CHK(!rt::structure_buffer(64, "test", false) && g_made == static_cast<int>(rt::kAsideMost) + 1);
}

TEST(gpu_rt_blocks_are_host_buffers_or_the_titles) {
  install();
  int title = 0;
  // Not ready: the title's function.
  g_ready = false;
  CHK(rt::block(256, title_alloc, &title) == 0x7000'0000ull && title == 1 && g_made == 0);
  CHK(rt::freed(0x7000'0000ull) && rt::block_counts().freed_neither == 1 && g_ended.size() == 1);
  g_ended.clear();
  g_ready = true;
  const u64 a = rt::block(0x30000, title_alloc, &title);
  CHK(a == 0x10'0000'0000ull && title == 1);
  auto c = rt::block_counts();
  CHK(c.made == 1 && c.other_blocks == 1 && c.other_bytes == 0x30000);
  // A build at the block's own address fits its size, with a span.
  auto p = rt::placed(a, 0x30000, "build");
  REQUIRE(p.has_value());
  CHK(p->resource != nullptr && p->span != nullptr && g_spans == 1);
  // Larger than the range; inside the block but not at its start; outside.
  CHK(!rt::placed(a, 0x30001, "build") && !rt::placed(a + 256, 16, "build") && !rt::placed(a + 0x30000, 16, "copy"));
  c = rt::block_counts();
  CHK(c.larger == 1 && c.unplaced == 2 && g_ended.size() == 3);
  // No memory for the span: refused, not counted here.
  g_spans = -1;
  CHK(!rt::placed(a, 16, "build") && rt::block_counts().larger == 1 && rt::block_counts().unplaced == 2);
  // The title frees the block: its records end, its buffer is retired.
  CHK(!rt::freed(a) && g_ended_in == std::vector<u64>{a} && g_retired.size() == 1);
  CHK(rt::block_counts().released == 1 && rt::block_counts().other_blocks == 0);
}

TEST(gpu_rt_the_arenas_ranges_are_placed_and_freed_by_the_title) {
  install();
  int title = 0;
  const u64 arena = rt::block(0x10000, title_alloc, &title);
  g_arena_at = arena;
  g_arena_handed = 0x800;
  auto p = rt::placed(arena + 0x1000, 0x800, "build");
  CHK(p.has_value() && rt::block_counts().arena_blocks == 1);
  CHK(!rt::placed(arena + 0x1000, 0x900, "build"));
  // A range the arena handed out: the record ends, the title frees it.
  g_ended.clear();
  CHK(rt::freed(arena + 0x1000) && g_ended == std::vector<u64>{arena + 0x1000} && g_retired.empty());
  // The arena's base, nothing handed out there: the block itself.
  CHK(!rt::freed(arena) && g_retired.size() == 1);
}

TEST(gpu_rt_no_buffer_makes_the_block_in_title_memory) {
  install();
  rt::set_blocks_hooks([] {
    rt::BlocksHooks x;
    x.ready = [] { return true; };
    x.made = [] { return true; };
    return x;
  }());
  int title = 0;
  CHK(rt::block(512, title_alloc, &title) == 0x7000'0000ull && title == 1 && rt::block_counts().title == 1);
  CHK(!rt::placed(0x7000'0000ull, 16, "build"));
  // Its free is the title's, and not counted as neither.
  CHK(rt::freed(0x7000'0000ull) && rt::block_counts().freed_neither == 0);
}

TEST(gpu_rt_blocks_meeting_streamed_memory_when_it_opens_are_counted) {
  install();
  int title = 0;
  const u64 a = rt::block(0x20000, title_alloc, &title);
  CHK(rt::window_opened(a + 0x10000, 0x1000) == 1 && rt::window_opened(a + 0x20000, 0x1000) == 0);
  CHK(rt::block_counts().met_at_open == 1);
}
