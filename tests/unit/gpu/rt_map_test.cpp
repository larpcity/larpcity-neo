// Host ray tracing's map of structures (rt.rs): records put and taken out,
// ended by the title's frees and streamed memory's releases, the bottom
// levels' live table made again only after one changed, compacted sizes as
// the card writes them, post-build answers, and instance arrays by name.
#include <vector>

#include "check.h"
#include "larp/gpu/rt_map.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

std::vector<u64> g_ended;
bool g_made = true;

void install() {
  rt::detail::reset_for_test();
  g_ended.clear();
  g_made = true;
  rt::MapHooks h;
  h.made = [] { return g_made; };
  h.ended = [](u64 at) { g_ended.push_back(at); };
  rt::set_map_hooks(h);
}

rt::Structure bottom_at(std::shared_ptr<void> buffer, u64 gpu, u32 copy_at = rt::Structure::kNoCopy) {
  rt::Structure s;
  s.resource = std::move(buffer);
  s.gpu = gpu;
  s.size = 0x1000;
  if (copy_at != rt::Structure::kNoCopy) {
    s.range = std::make_shared<int>(0);
    s.range_at = copy_at;
  }
  return s;
}

}  // namespace

TEST(gpu_rt_the_live_table_has_the_bottom_levels_in_name_order) {
  install();
  const auto block = std::make_shared<int>(1);
  const auto slab = std::make_shared<int>(2);
  rt::put(0x3000, bottom_at(block, 0x3000, 64));
  auto prebuilt = bottom_at(slab, 0xA100);
  prebuilt.lease = std::make_shared<int>(3);
  rt::put(0x1000, std::move(prebuilt));  // a prebuilt one: its title name, its card address
  rt::put(0x2000, bottom_at(block, 0x2000));
  rt::Structure top;
  top.resource = block;
  top.top = true;
  rt::put(0x4000, std::move(top));
  const auto a = rt::live();
  CHK((a->table == std::vector<u64>{0x1000, 0xA100, 0x2000, 0x2000, 0x3000, 0x3000}));
  CHK((a->offsets == std::vector<u32>{rt::Structure::kNoCopy, rt::Structure::kNoCopy, 64}));
  CHK(a->holds->buffers.size() == 2 && a->holds->leases.size() == 1 && a->ranges->size() == 1);
  // No bottom level changed: the same table.
  rt::put(0x4000, [&] {
    rt::Structure t;
    t.resource = block;
    t.top = true;
    return t;
  }());
  CHK(rt::live() == a && rt::map_counts().tables == 1);
  // The same bottom level again changes nothing; another copy does.
  rt::put(0x2000, bottom_at(block, 0x2000));
  CHK(rt::live() == a);
  rt::put(0x2000, bottom_at(block, 0x2000, 128));
  const auto b = rt::live();
  CHK(b != a && b->offsets[1] == 128 && rt::map_counts().tables == 2);
  // A top level gone changes nothing; a bottom level gone does.
  CHK(rt::gone(0x4000).has_value() && rt::live() == b);
  CHK(rt::gone(0x1000).has_value() && rt::live()->table.size() == 4);
  CHK(!rt::gone(0x1000).has_value());
  // What a table holds outlives the map's records.
  rt::detail::reset_for_test();
  CHK(a->holds->leases.size() == 1 && a->holds->leases[0] != nullptr);
}

TEST(gpu_rt_records_end_by_the_titles_frees_and_streamed_releases) {
  install();
  const auto buffer = std::make_shared<int>(0);
  rt::put(0x1000, bottom_at(buffer, 0x1000));
  rt::put(0x1100, bottom_at(buffer, 0x1100));
  auto prebuilt = bottom_at(buffer, 0xB000);
  prebuilt.lease = std::make_shared<int>(0);
  rt::put(0x5000, std::move(prebuilt));
  rt::put(0x5100, bottom_at(buffer, 0xB100));  // unleased
  rt::end_at(0x1000);
  rt::end_at(0x1234);
  auto c = rt::map_counts();
  CHK(c.freed == 1 && c.freed_other == 1 && g_ended == std::vector<u64>{0x1000, 0x1234});
  // A block freed: the structures in it.
  g_ended.clear();
  rt::end_in(0x1000, 0x1000);
  CHK(g_ended == std::vector<u64>{0x1100});
  // Not made: streamed releases change nothing.
  g_made = false;
  rt::released(0x5000, 0x1000);
  CHK(rt::map_counts().structures == 2);
  g_made = true;
  g_ended.clear();
  rt::released(0x5000, 0x100);
  c = rt::map_counts();
  CHK(g_ended == std::vector<u64>{0x5000} && c.ended_with_memory == 1 && c.ended_unleased == 0);
  rt::released(0x5000, 0x1000);
  c = rt::map_counts();
  CHK(c.ended_with_memory == 2 && c.ended_unleased == 1 && c.structures == 0);
}

TEST(gpu_rt_compacted_sizes_are_read_as_the_card_writes_them) {
  install();
  u64 qwords[4]{};
  auto post = std::make_shared<rt::PostBuild>();
  post->data = qwords;
  rt::Structure s;
  s.size = 1000;
  s.compacted = rt::PostSlot{post, 1};
  CHK(!s.compacted_size() && !s.resized());
  qwords[1] = 600;
  CHK(s.compacted_size() == 600u && !s.resized());
  // The newest update's, once written.
  s.updated = rt::PostSlot{post, 2};
  CHK(s.compacted_size() == 600u);
  qwords[2] = 640;
  CHK(s.compacted_size() == 640u && s.resized());
  // Larger than the structure: none.
  qwords[2] = 1001;
  CHK(!s.compacted_size());
  qwords[2] = 600;
  CHK(!s.resized());
  CHK(rt::qword(rt::PostSlot{nullptr, 0}) == 0);
}

TEST(gpu_rt_post_build_answers_and_instance_arrays) {
  install();
  u64 qwords[2]{0, 77};
  auto post = std::make_shared<rt::PostBuild>();
  post->data = qwords;
  rt::answer_slot(0x9000, rt::PostSlot{post, 1});
  CHK(!rt::size_copied(0x9000, 4) && !rt::size_copied(0x9008, 8));
  const auto given = rt::size_copied(0x9000, 8);
  CHK(given && rt::qword(*given) == 77 && rt::map_counts().post_given == 1);

  std::weak_ptr<void> watch;
  {
    auto r = std::make_shared<int>(0);
    watch = r;
    rt::array_put(0x2000, r, 64);
  }
  CHK(rt::array_at(0x2000, 64) != nullptr && rt::array_at(0x2000, 65) == nullptr && !rt::array_at(0x2100, 4));
  rt::array_put(0x2000, std::make_shared<int>(1), 128);
  CHK(rt::map_counts().arrays_moved == 1 && watch.expired());
  rt::array_put(0x2200, std::make_shared<int>(2), 4);
  // Freed by a range of one byte at a name; or a block's bytes.
  rt::arrays_end(0x2000, 0);
  CHK(!rt::array_at(0x2000, 4) && rt::array_at(0x2200, 4) != nullptr);
  rt::arrays_end(0x2100, 0x200);
  CHK(!rt::array_at(0x2200, 4));
}
