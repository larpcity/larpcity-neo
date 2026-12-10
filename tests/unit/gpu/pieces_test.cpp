// pieces.rs (gpu/pieces.h, pieces-1): the free units of a large buffer, a piece made, read in its system copy,
// written by the GPU, released and its units given back after the submissions started at its release have run.
#include <map>
#include <memory>
#include <vector>

#include "check.h"
#include "larp/gpu/pieces.h"

using namespace larp;
namespace gp = larp::gpu::pieces;

#define CK(...) CHECK((__VA_ARGS__))

TEST(pieces_units_taken_and_given_back_joined) {
  std::map<u32, u32> free{{0u, 100u}};
  CK(gp::detail::take_units(free, 10) == 0u);
  CK(gp::detail::take_units(free, 20) == 10u);
  CK(gp::detail::take_units(free, 80) == std::nullopt);
  gp::detail::give(free, 0, 10);
  CK(free.size() == 2 && free.at(0) == 10 && free.at(30) == 70);
  gp::detail::give(free, 10, 20);
  CK(free.size() == 1 && free.at(0) == 100);
}

namespace {
std::pair<u64, u64> g_sub{0, 0};
std::vector<std::pair<u64, u64>> g_left;
u32 g_reaped = 0;
}  // namespace

TEST(pieces_made_read_written_released) {
  const gp::PiecesCalls before = gp::pieces_calls();
  gp::PiecesCalls c;
  c.submissions = [] { return g_sub; };
  c.host_present = [] { return true; };
  c.uav_buffer = [](u64) -> gp::HostRef { return std::make_shared<int>(1); };
  c.upload_buffer = [](u64 size) -> std::optional<std::pair<gp::HostRef, u8*>> {
    static std::vector<u8> mem;
    mem.assign(static_cast<usize>(size), 0);
    return std::pair{gp::HostRef(std::make_shared<int>(2)), mem.data()};
  };
  c.in_arena = [](usize at, usize) { return at >= 0x1000'0000; };
  c.stage_left = [](u64 a, u64 b) { g_left.emplace_back(a, b); };
  c.reap_now = [](std::vector<gp::SettledDrop>&& d) { g_reaped += static_cast<u32>(d.size()); };
  c.log = [](bool, const std::string&) {};
  gp::set_pieces_calls(c);
  gp::detail::reset_for_tests();
  constexpr u64 kBase = 0x40'0000'0000ull;
  gp::open(static_cast<usize>(kBase), static_cast<usize>(2 * gp::kLarge));
  CK(gp::holds(kBase, 1) && gp::holds(kBase + 2 * gp::kLarge - 1, 1) && !gp::holds(kBase + 2 * gp::kLarge, 1));
  CK(!gp::make(1, 0, 0x100, 64, 0));  // outside the arena
  const auto a = gp::make(1, 0, 0x1000'0000, 1000, 0);
  const auto b = gp::make(2, 0, 0x1000'1000, 300, 0);
  CK(a == kBase && b == kBase + 1024);
  CK(gp::readable(*b + 4, 4, gp::Reader::Fill) == 0x1000'1004);
  CK(gp::system(*a + 10) == 0x1000'000Au);
  CK(gp::alias_source(2, 16) == b);
  const auto copies = gp::take();
  CK(copies.size() == 2 && copies[0].len == 1000 && copies[1].at == 1024);
  gp::gpu_written(*a + 8, 4);
  CK(gp::readable_unwritten(*a, 4, gp::Reader::Constants) == std::nullopt);
  CK(gp::readable_unwritten(*b, 4, gp::Reader::Constants) == 0x1000'1000u);
  g_sub = {1, 0};
  gp::ended(1, 0x1000'0000);
  CK(g_left.size() == 1 && g_left[0] == std::pair{kBase, kBase + 1024});
  // Its units rest until submission 1 has run: a new piece goes after b.
  const auto c2 = gp::make(3, 0, 0x1000'2000, 256, 0);
  CK(c2 == kBase + 1024 + 512);
  g_sub = {1, 1};
  CK(gp::take().size() == 1);
  const auto d = gp::make(4, 0, 0x1000'3000, 512, 0);
  CK(d == kBase);
  CK(gp::answer(*d) == nullptr);  // no Shadow::pieces here
  gp::detail::reset_for_tests();
  gp::set_pieces_calls(before);
}
