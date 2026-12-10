// Host ray tracing's structure copies (rt.rs): compaction only of a flagged
// source whose size the card wrote, clones otherwise; the destination's
// record (flags, sizes, holds); placing; and the positions' range: the
// destination's own where it fits, else a new one, none for a top level
// refusing the copy.
#include <vector>

#include "check.h"
#include "larp/gpu/rt_copy.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

bool g_placed_ok = true;
bool g_room = true;
bool g_recording = true;
std::vector<rt::CopyRecording> g_recorded;
std::vector<u64> g_placed_need;
int g_allocated = 0;

void install() {
  rt::detail::reset_for_test();
  rt::detail::reset_copy_for_test();
  g_placed_ok = g_room = g_recording = true;
  g_recorded.clear();
  g_placed_need.clear();
  g_allocated = 0;
  rt::CopyHooks h;
  h.ready = [] { return true; };
  h.placed = [](u64, u64 need, std::string_view) -> std::optional<rt::CopyHooks::Placed> {
    g_placed_need.push_back(need);
    if (!g_placed_ok) return std::nullopt;
    return rt::CopyHooks::Placed{std::make_shared<int>(0), nullptr};
  };
  h.allocate = [](u64 len, u64, bool) -> std::optional<rt::PoolRange> {
    if (!g_room) return std::nullopt;
    ++g_allocated;
    return rt::PoolRange{std::make_shared<int>(0), 0x4000, len};
  };
  h.record = [](usize, const rt::CopyRecording& r) {
    if (!g_recording) return false;
    g_recorded.push_back(r);
    return true;
  };
  rt::set_copy_hooks(h);
}

u64 g_qwords[4]{};

rt::Structure source(bool top, bool compactable) {
  rt::Structure s;
  s.resource = std::make_shared<int>(1);
  s.gpu = 0x9000;
  s.size = 1000;
  s.top = top;
  s.updatable = true;
  s.compactable = compactable;
  auto post = std::make_shared<rt::PostBuild>();
  post->data = g_qwords;
  s.compacted = rt::PostSlot{post, 0};
  s.range = std::make_shared<int>(2);
  s.range_at = 0x100;
  s.range_len = 64;
  s.range_triangles = 1;
  return s;
}

}  // namespace

TEST(gpu_rt_a_copy_compacts_only_a_flagged_source_whose_size_was_written) {
  install();
  g_qwords[0] = 0;
  auto s = source(false, true);
  auto c = rt::copy_size(s, rt::kCopyCompact);
  CHK(!c.compact && c.size == 1000 && rt::copy_counts().unread == 1);
  g_qwords[0] = 400;
  c = rt::copy_size(s, rt::kCopyCompact);
  CHK(c.compact == 400u && c.size == 400);
  CHK(!rt::copy_size(s, rt::kCopyClone).compact);
  s.compactable = false;
  CHK(!rt::copy_size(s, rt::kCopyCompact).compact && rt::copy_counts().unflagged == 1);
  // The records: a compacted one is not compacted again; a clone keeps it all.
  s.compactable = true;
  const auto compacted = rt::copied_record(s, rt::copy_size(s, rt::kCopyCompact), nullptr, 1, nullptr);
  CHK(compacted.size == 400 && compacted.updatable && !compacted.compactable && !compacted.compacted);
  const auto clone = rt::copied_record(s, rt::copy_size(s, rt::kCopyClone), nullptr, 1, nullptr);
  CHK(clone.size == 1000 && clone.compactable && clone.compacted.has_value());
}

TEST(gpu_rt_copies_are_placed_recorded_and_mapped) {
  install();
  g_qwords[0] = 400;
  rt::put(0x9000, source(false, true));
  rt::copied(1, 0xA000, 0x9000, rt::kCopyCompact);
  REQUIRE(g_recorded.size() == 1);
  CHK(g_placed_need == std::vector<u64>{400} && g_recorded[0].compact && g_recorded[0].source_gpu == 0x9000);
  CHK(g_recorded[0].positions == std::pair<u32, u32>{0x100, 0x4000} && g_recorded[0].positions_len == 64);
  auto c = rt::copy_counts();
  CHK(c.copies == 1 && c.compacted == 1 && c.compacted_from == 1000 && c.compacted_to == 400 && g_allocated == 1);
  CHK(rt::with_structure(0xA000, [](const rt::Structure* s) {
    return s != nullptr && s->size == 400 && s->range_at == 0x4000 && !s->compactable;
  }));
  // A copy again to the same destination reuses its range.
  rt::copied(1, 0xA000, 0x9000, rt::kCopyClone);
  CHK(g_allocated == 1 && g_recorded.back().positions->second == 0x4000 && !g_recorded.back().compact);
  // Another mode: a clone, counted.
  rt::copied(1, 0xA000, 0x9000, 7);
  CHK(rt::copy_counts().other_mode == 1 && !g_recorded.back().compact);
  // No source: the destination loses its structure.
  rt::copied(1, 0xA000, 0x1234, rt::kCopyClone);
  c = rt::copy_counts();
  CHK(c.without == 1 && !rt::with_structure(0xA000, [](const rt::Structure* s) { return s != nullptr; }));
  // Not placed, or not recording: nothing mapped.
  g_placed_ok = false;
  rt::copied(1, 0xB000, 0x9000, rt::kCopyClone);
  g_placed_ok = true;
  g_recording = false;
  rt::copied(1, 0xB000, 0x9000, rt::kCopyClone);
  CHK(rt::copy_counts().no_list == 1 && !rt::with_structure(0xB000, [](const rt::Structure* s) { return s != nullptr; }));
}

TEST(gpu_rt_a_top_level_copy_without_room_for_its_array_has_no_structure) {
  install();
  rt::put(0x9000, source(true, false));
  rt::put(0xC000, source(true, false));  // something stood there
  g_room = false;
  // (its own range is the same length: reused, no room needed)
  rt::copied(1, 0xC000, 0x9000, rt::kCopyClone);
  CHK(g_recorded.size() == 1);
  rt::copied(1, 0xD000, 0x9000, rt::kCopyClone);
  CHK(g_recorded.size() == 1 && !rt::with_structure(0xD000, [](const rt::Structure* s) { return s != nullptr; }));
  // A bottom level without room is copied without its positions.
  rt::put(0x9100, source(false, false));
  rt::copied(1, 0xE000, 0x9100, rt::kCopyClone);
  CHK(g_recorded.size() == 2 && !g_recorded.back().positions);
}
