// Material-table diagnostic counters and per-interval reporting (tableslots.rs).
#include <array>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/tableslots.h"

using namespace larp;
namespace ts = larp::gpu::tableslots;

namespace {

u64 g_frame = 100;
std::vector<std::string> g_lines;
ts::NamedResult (*g_resolver)(u64 handle) = nullptr;

void setup(ts::NamedResult (*resolver)(u64 handle)) {
  g_frame = 100;
  g_lines.clear();
  g_resolver = resolver;
  ts::Hooks hooks;
  hooks.named = [](u64 h) { return g_resolver ? g_resolver(h) : ts::NamedResult{}; };
  hooks.current_frame = [] { return g_frame; };
  hooks.log_line = [](const std::string& line) { g_lines.push_back(line); };
  ts::set_hooks(hooks);
  ts::reset_for_test();
}

}  // namespace

TEST(gpu_tableslots_counts_all_kinds_and_skips_textures_in_seen) {
  setup([](u64 h) -> ts::NamedResult {
    const u64 slot = (h - 0x1000) / 32;
    switch (slot) {
      case 0: return {ts::Kind::Texture, ""};
      case 1: return {ts::Kind::NullTexture, ""};
      case 2: return {ts::Kind::Buffer, "View::Shader"};
      case 3: return {ts::Kind::Constant, "View::Constant"};
      case 4: return {ts::Kind::Waiting, ""};
      default: return {ts::Kind::Outside, ""};
    }
  });

  const std::array<u32, 6> slots = {0, 1, 2, 3, 4, 5};
  ts::table(ts::kBind, 0xAAAA, 0xBBBB, 0x1000, slots);
  CHECK(ts::detail::tables_count(ts::kBind) == 1);
  CHECK(ts::detail::entry_count(ts::kBind, ts::Kind::Texture) == 1);
  CHECK(ts::detail::entry_count(ts::kBind, ts::Kind::NullTexture) == 1);
  CHECK(ts::detail::entry_count(ts::kBind, ts::Kind::Buffer) == 1);
  CHECK(ts::detail::entry_count(ts::kBind, ts::Kind::Constant) == 1);
  CHECK(ts::detail::entry_count(ts::kBind, ts::Kind::Waiting) == 1);
  CHECK(ts::detail::entry_count(ts::kBind, ts::Kind::Outside) == 1);
  // Texture and NullTexture are never inserted into `seen`.
  CHECK(ts::detail::seen_count() == 4);
  CHECK(g_lines.size() == 4);
  CHECK(g_lines[0].find("a draw's bind") != std::string::npos);
  CHECK(g_lines[0].find("View::Shader") != std::string::npos);
}

TEST(gpu_tableslots_line_formats_and_resets_counters_and_sorts_top8) {
  setup([](u64 h) -> ts::NamedResult {
    const u64 slot = (h - 0x2000) / 32;
    if (slot == 0) return {ts::Kind::Texture, ""};
    return {ts::Kind::Buffer, "buf"};
  });

  // Record 10 distinct buffer slots across different frame spans.
  for (u32 s = 1; s <= 10; ++s) {
    g_frame = 10;
    const std::array<u32, 2> pair = {0, s};
    ts::table(ts::kHit, 0x111, 0x222, 0x2000, pair);
    g_frame = 10 + s * 10;
    ts::table(ts::kHit, 0x111, 0x222, 0x2000, pair);
  }
  g_frame = 200;
  g_lines.clear();
  ts::line(10.0);

  // Counters reset after line().
  CHECK(ts::detail::tables_count(ts::kHit) == 0);
  CHECK(ts::detail::entry_count(ts::kHit, ts::Kind::Buffer) == 0);

  REQUIRE(g_lines.size() == 2);
  CHECK(g_lines[0].find("material tables at a hit record, per frame: 2.0 tables, 2.0 entries that name a texture view") !=
        std::string::npos);
  CHECK(g_lines[0].find("2.00 a buffer view") != std::string::npos);
  // Longest span is slot 10 (frames 10 to 110), followed by slot 9 (frames 10 to 100); slot 1 is excluded from top 8.
  const auto pos10 = g_lines[1].find("slot 10,");
  const auto pos9 = g_lines[1].find("slot 9,");
  const auto pos3 = g_lines[1].find("slot 3,");
  CHECK(pos10 != std::string::npos);
  CHECK(pos9 != std::string::npos && pos10 < pos9);
  CHECK(pos3 != std::string::npos && pos9 < pos3);
  CHECK(g_lines[1].find("slot 1,") == std::string::npos);
}

TEST(gpu_tableslots_caps_kept_at_65536_and_said_at_80) {
  setup([](u64) -> ts::NamedResult { return {ts::Kind::OtherWord, "0xdead"}; });
  std::vector<u32> batch(100);
  for (u32 i = 0; i < 100; ++i) batch[i] = i;
  for (uptr t = 0; t < 656; ++t) {
    ts::table(ts::kBind, 0x1, t, 0, batch);
  }
  CHECK(ts::detail::seen_count() == (1u << 16));
  CHECK(ts::detail::not_kept_count() == 65600 - (1u << 16));
  CHECK(g_lines.size() == 80);
}
