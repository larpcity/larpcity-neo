// Host ray tracing's view-heap slots (rt.rs): a slot shows the empty top
// level until the first build at its title address has run, then that
// structure; in-place builds change only what it keeps; slots the title wrote
// with another view since leave; a bind keeps what every slot shows.
#include <map>
#include <vector>

#include "check.h"
#include "larp/gpu/rt_slots.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

constexpr u64 kEmpty = 0xE000;
bool g_ready = true;
std::map<u64, u64> g_views;               // host slot -> structure address written
std::map<u64, u64> g_title_views;         // title slot -> title address its view names
std::vector<u64> g_remade;
int g_retired = 0;
std::vector<std::string> g_dropped;
std::shared_ptr<int> g_empty_buffer;

void install() {
  rt::detail::reset_slots_for_test();
  g_ready = true;
  g_views.clear();
  g_title_views.clear();
  g_remade.clear();
  g_retired = 0;
  g_dropped.clear();
  g_empty_buffer = std::make_shared<int>(0);
  rt::SlotsHooks h;
  h.empty = []() -> std::optional<rt::Shown> {
    if (!g_ready) return std::nullopt;
    return rt::Shown{g_empty_buffer, kEmpty, nullptr, nullptr};
  };
  h.write_view = [](u64 at, u64 gpu) {
    g_views[at] = gpu;
    return true;
  };
  h.retire = [](std::shared_ptr<void>) { ++g_retired; };
  h.structure_view_at = [](u64 handle) -> std::optional<u64> {
    const auto it = g_title_views.find(handle);
    return it == g_title_views.end() ? std::nullopt : std::optional<u64>(it->second);
  };
  h.remake = [](u64 handle) { g_remade.push_back(handle); };
  h.dropped = [](std::string_view hash) { g_dropped.emplace_back(hash); };
  rt::set_slots_hooks(h);
}

}  // namespace

TEST(gpu_rt_slots_show_the_empty_top_level_until_the_first_build_has_run) {
  install();
  g_title_views = {{1, 0x7000}, {2, 0x7000}};
  CHK(rt::show(1, 0x7000, 0x100) == g_empty_buffer && g_views[0x100] == kEmpty);
  CHK(rt::show(2, 0x7000, 0x200) != nullptr);
  auto c = rt::slot_counts();
  CHK(c.empty == 2 && c.host == 0);
  // The first build: shown once its submission has finished.
  const auto top = std::make_shared<int>(1);
  const rt::Shown built{top, 0xA000, nullptr, std::make_shared<int>(2)};
  auto later = rt::shown_built(0x7000, built);
  REQUIRE(later.has_value());
  CHK(g_remade.empty());
  // The title wrote slot 2 with another view meanwhile: it leaves.
  g_title_views[2] = 0x9999;
  rt::remade(0x7000, std::move(*later));
  CHK(g_remade == std::vector<u64>{1} && rt::slot_counts().run == 1);
  // Made again by the descriptor module: now the built structure.
  CHK(rt::show(1, 0x7000, 0x100) == top && g_views[0x100] == 0xA000);
  c = rt::slot_counts();
  CHK(c.host == 1 && c.empty == 0);
  // An in-place build: only what it keeps changes, no remake.
  g_remade.clear();
  const int before = g_retired;
  CHK(!rt::shown_built(0x7000, rt::Shown{top, 0xA000, nullptr, std::make_shared<int>(3)}).has_value());
  CHK(g_remade.empty() && g_retired == before + 2);  // the old holds of the built entry and the slot (no spans)
  // A build elsewhere is a first build again.
  CHK(rt::shown_built(0x7000, rt::Shown{top, 0xB000, nullptr, nullptr}).has_value());
  // It ended: slots keep showing it until the title writes them again.
  rt::ended_shown(0x7000);
  CHK(rt::slot_counts().host == 1 && rt::show(3, 0x7000, 0x300) == g_empty_buffer);
}

TEST(gpu_rt_slots_made_before_ready_are_made_at_a_bind) {
  install();
  g_ready = false;
  g_title_views = {{5, 0x8000}, {6, 0x8100}};
  CHK(rt::show(5, 0x8000, 0x500) == nullptr && g_views.empty() && rt::slot_counts().unready == 1);
  int kept = 0;
  const rt::Keep keep = [&](const std::shared_ptr<void>&) { ++kept; };
  CHK(!rt::heap_structures("abc", keep) && g_dropped == std::vector<std::string>{"abc"});
  g_ready = true;
  CHK(rt::show(6, 0x8100, 0x600) != nullptr);
  // The bind: the null slot made again, the stale ones dropped, what is shown kept.
  g_title_views[6] = 0;  // written with another view
  CHK(rt::heap_structures("abc", keep));
  CHK(g_remade == std::vector<u64>{5} && kept == 0 && rt::slot_counts().none_shown == 1);
  CHK(rt::show(5, 0x8000, 0x500) != nullptr);
  CHK(rt::heap_structures("abc", keep) && kept == 1 && rt::slot_counts().dispatches == 2);
}

TEST(gpu_rt_a_bind_keeps_the_top_level_at_each_title_address) {
  install();
  g_title_views = {{7, 0x8200}};
  CHK(rt::show(7, 0x8200, 0x700) != nullptr);
  static auto top = std::make_shared<int>(9);
  rt::SlotsHooks h;
  h.empty = [] { return std::optional<rt::Shown>(rt::Shown{g_empty_buffer, kEmpty, nullptr, nullptr}); };
  h.structure_view_at = [](u64) { return std::optional<u64>(0x8200); };
  h.top_at = [](u64 t) {
    return t == 0x8200 ? std::optional<rt::Shown>(rt::Shown{top, 0xC000, std::make_shared<int>(0), nullptr})
                       : std::nullopt;
  };
  rt::set_slots_hooks(h);
  std::vector<const void*> kept;
  CHK(rt::heap_structures("def", [&](const std::shared_ptr<void>& p) { kept.push_back(p.get()); }));
  CHK(kept.size() == 3 && kept[0] == g_empty_buffer.get() && kept[1] == top.get());
}
