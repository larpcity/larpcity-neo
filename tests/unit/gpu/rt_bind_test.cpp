// Host ray tracing (rt.rs): the top level a translated query binds, kept on
// the list with what it holds, else the empty one; dropped before host ray
// tracing is made; counted by program of the site table.
#include <map>
#include <set>
#include <vector>

#include "check.h"
#include "larp/gpu/rt_bind.h"
#include "larp/gpu/rt_map.h"
#include "larp/shader/emit/sites.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

bool g_made = true;
int g_empty_kept = 0;
std::vector<std::shared_ptr<const void>> g_held;
std::set<const void*> g_seen;

void install() {
  rt::detail::reset_for_test();
  rt::detail::reset_bind_for_test();
  g_made = true;
  g_empty_kept = 0;
  g_held.clear();
  g_seen.clear();
  rt::MapHooks m;
  m.made = [] { return true; };
  m.ended = [](u64) {};
  rt::set_map_hooks(m);
  rt::BindHooks h;
  h.made = [](u64& pool, u64& empty) {
    pool = 0x7000'0000;
    empty = 0x9000'0000;
    return g_made;
  };
  h.keep_empty = [](void*) { ++g_empty_kept; };
  h.hold = [](void*, std::shared_ptr<const void> p) { g_held.push_back(std::move(p)); };
  h.first = [](void*, const void* key) { return g_seen.insert(key).second; };
  rt::set_bind_hooks(h);
}

std::string table_hash() {
  const auto h = larp::shader::emit::sites::program_hash(0);
  return h ? std::format("{:016x}", *h) : std::string("0");
}

}  // namespace

TEST(gpu_rt_a_query_binds_the_mapped_top_level_or_the_empty_one) {
  install();
  const std::string hash = table_hash();
  int list = 0;
  // A top level with an instance array and holds.
  rt::Structure top;
  top.resource = std::make_shared<int>(1);
  top.gpu = 0xA000'0000;
  top.top = true;
  top.span = std::make_shared<int>(2);
  top.holds = std::make_shared<rt::Holds>();
  top.ranges = std::make_shared<std::vector<std::shared_ptr<void>>>();
  top.range = std::make_shared<int>(3);
  top.range_at = 0x400;
  rt::put(0x5000, top);
  // A bottom level: not bound.
  rt::Structure bottom;
  bottom.resource = std::make_shared<int>(4);
  bottom.gpu = 0xB000'0000;
  rt::put(0x6000, bottom);

  auto b = rt::structure(&list, 0x5000, hash);
  REQUIRE(b.has_value());
  CHK(b->gpu == 0xA000'0000 && b->array == 0x7000'0400);
  CHK(g_held.size() == 5 && g_empty_kept == 0);
  // The span and holds once a list; the buffer, copies and array each time.
  b = rt::structure(&list, 0x5000, hash);
  CHK(g_held.size() == 8);
  // A top level with no instances: the pool's start.
  rt::Structure none = top;
  none.range = nullptr;
  none.range_at = rt::Structure::kNoCopy;
  rt::put(0x5800, none);
  b = rt::structure(&list, 0x5800, hash);
  CHK(b && b->array == 0x7000'0000);
  // A bottom level, an unmapped address, none: the empty top level.
  for (const auto t : {std::optional<u64>{0x6000}, std::optional<u64>{0x1234}, std::optional<u64>{}}) {
    b = rt::structure(&list, t, hash);
    CHK(b && b->gpu == 0x9000'0000 && b->array == 0x7000'0000);
  }
  CHK(g_empty_kept == 3);
  // Before host ray tracing is made: dropped.
  g_made = false;
  CHK(!rt::structure(&list, 0x5000, hash));
  if (larp::shader::emit::sites::programs() > 0) {
    const auto c = rt::program_counts(0);
    CHK(c[rt::kBoundHost] == 3 && c[rt::kBoundEmpty] == 3 && c[rt::kDropped] == 1 && c[rt::kWalksBound] == 0);
  }
  rt::detail::reset_for_test();
  rt::detail::reset_bind_for_test();
}

TEST(gpu_rt_walks_are_counted_for_programs_of_the_table) {
  install();
  const std::string hash = table_hash();
  rt::walks_bound(hash);
  rt::walks_bound(hash);
  rt::walks_bound("not a hash");
  rt::walks_bound("1");
  rt::walks_unbuilt("abc");
  rt::walks_unbuilt("abc");
  if (larp::shader::emit::sites::programs() > 0) CHK(rt::program_counts(0)[rt::kWalksBound] == 2);
  CHK(rt::program_counts(100000) == (std::array<u64, 4>{}));
  rt::detail::reset_bind_for_test();
}
