// Host ray tracing (rt.rs): the title's scratch for a build (its range to
// the next build's, owned memory, 256-byte host addresses) and top levels'
// instance arrays (one place a name, sized for the capacity asked).
#include <vector>

#include "check.h"
#include "larp/gpu/rt_scratch.h"
#include "larp/gpu/rt_map.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

u64 g_skew = 0;
bool g_owned = true;
bool g_room = true;
std::vector<u64> g_allocated;
u32 g_next_at = 0x100;

void install() {
  rt::detail::reset_for_test();
  rt::detail::reset_scratch_for_test();
  g_skew = 0;
  g_owned = g_room = true;
  g_allocated.clear();
  g_next_at = 0x100;
  rt::ScratchHooks h;
  // Title scratch [0x5000'0000, +0x10000) at host 0x9000'0000.
  h.find = [](u64 at) -> std::optional<rt::ScratchHooks::Found> {
    if (at < 0x5000'0000 || at >= 0x5001'0000) return std::nullopt;
    return rt::ScratchHooks::Found{std::make_shared<int>(0), 0x9000'0000 + (at - 0x5000'0000) + g_skew,
                                   0x5001'0000 - at, g_owned};
  };
  h.given = [](u64 dest) { return dest == 0xA000 ? u64{0x4000} : u64{0}; };
  h.most_asked = [](u64 given) { return given >= 0x4000 ? u32{100} : u32{0}; };
  h.allocate = [](u64 len) -> std::optional<std::pair<std::shared_ptr<void>, u32>> {
    if (!g_room) return std::nullopt;
    g_allocated.push_back(len);
    const u32 at = g_next_at;
    g_next_at += 0x1000;
    return std::pair{std::make_shared<int>(0), at};
  };
  rt::set_scratch_hooks(h);
}

bool mapped(u64 at) {
  return rt::with_structure(at, [](const rt::Structure* s) { return s != nullptr; });
}

}  // namespace

TEST(gpu_rt_a_builds_scratch_runs_to_the_next_builds) {
  install();
  const std::vector<u64> all{0x5000'0000, 0x5000'0300, 0x5000'0100, 0};
  auto s = rt::title_scratch(0xA000, 0x5000'0000, all);
  CHK(s && s->gpu == 0x9000'0000 && s->len == 0x100 && s->copy != nullptr);
  s = rt::title_scratch(0xA000, 0x5000'0300, all);
  CHK(s && s->len == 0x10000 - 0x300);  // the last: to the buffer's end
  // Refused: none named, memory the card does not own, a host address off 256.
  rt::put(0xA000, rt::Structure{});
  CHK(!rt::title_scratch(0xA000, 0, all) && !mapped(0xA000));
  g_owned = false;
  CHK(!rt::title_scratch(0xA000, 0x5000'0000, all));
  CHK(!rt::title_scratch(0xA000, 0x6000'0000, all));
  g_owned = true;
  g_skew = 16;
  CHK(!rt::title_scratch(0xA000, 0x5000'0000, all));
  const auto c = rt::scratch_counts();
  CHK(c.none == 1 && c.not_owned == 2 && c.unaligned == 1);
}

TEST(gpu_rt_a_top_levels_instance_array_stays_at_one_place) {
  install();
  // Sized for the capacity the title asked of the range it gave (100), not 3.
  auto a = rt::instance_array(0xA000, 3);
  REQUIRE(a.has_value());
  CHK(a->second == 0x100 && g_allocated == std::vector<u64>{400});
  // Every build up to that count gets the same array.
  auto b = rt::instance_array(0xA000, 100);
  CHK(b && b->first == a->first && b->second == 0x100 && g_allocated.size() == 1);
  // More than it holds: a new one, counted as moved.
  b = rt::instance_array(0xA000, 101);
  CHK(b && b->second == 0x1100 && rt::map_counts().arrays_moved == 1);
  // Elsewhere, no capacity asked: this build's count.
  b = rt::instance_array(0xB000, 5);
  CHK(b && g_allocated.back() == 20);
  // No room: none, and the structure there is lost.
  g_room = false;
  rt::Structure top;
  top.top = true;
  rt::put(0xC000, top);
  CHK(!rt::instance_array(0xC000, 1) && !mapped(0xC000));
  // The title gives the memory back: the array goes.
  rt::arrays_end(0xA000, 1);
  g_room = true;
  CHK(rt::instance_array(0xA000, 1)->second != 0x1100);
}
