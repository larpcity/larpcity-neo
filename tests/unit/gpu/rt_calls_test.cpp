// Host ray tracing (rt.rs): the jobs of the title's build and rehydrate
// calls, read from their descriptions: placed with what they need, given
// their scratch, refusals skipped; rehydrates never updates. Title memory,
// host copies, the blocks and the scratch are faked.
#include <cstring>
#include <map>
#include <vector>

#include "check.h"
#include "larp/gpu/rt_calls.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

std::map<u64, std::vector<u8>> g_mem;
void put(u64 at, const void* data, usize len) {
  g_mem[at].assign(static_cast<const u8*>(data), static_cast<const u8*>(data) + len);
}
const rt::ReadTitle kRead = [](u64 at, void* into, usize len) {
  for (const auto& [start, bytes] : g_mem)
    if (at >= start && at + len <= start + bytes.size()) {
      std::memcpy(into, bytes.data() + (at - start), len);
      return true;
    }
  return false;
};

#pragma pack(push, 1)
struct Inputs {
  u32 kind, flags, count, layout;
  u64 descs;
};
struct GeometryDesc {
  u32 type, flags;
  u64 transform;
  u32 index_format, vertex_format, indices, vertices;
  u64 ib, vb, stride;
};
struct BuildDesc {
  u64 dest;
  Inputs inputs;
  u64 source;
  u64 scratch;
  u32 posts, pad;
  u64 post_descs;
  u8 rest[80 - 0x40];
};
struct RehydrateDesc {
  u64 dest;
  Inputs inputs;
  u8 rest[48 - 0x20];
};
#pragma pack(pop)
static_assert(sizeof(BuildDesc) == 80 && sizeof(RehydrateDesc) == 48);

const rt::PrebuildInfo kInfo = [](const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS&,
                                  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO& out) {
  out.ResultDataMaxSizeInBytes = 4096;
  out.ScratchDataSizeInBytes = 1024;
};

void install() {
  rt::detail::reset_jobs_for_test();
  rt::detail::reset_calls_for_test();
  g_mem.clear();
  rt::JobsHooks h;
  h.find = [](u64 at, u64) -> std::optional<rt::JobsHooks::Found> {
    if (at < 0x10'0000 || at >= 0x20'0000) return std::nullopt;
    return rt::JobsHooks::Found{std::make_shared<int>(0), 0xC000'0000ull + (at - 0x10'0000), 0x20'0000 - at};
  };
  h.packed_indices = [](u64) -> u64 { return 0x60; };
  h.lost = [](u64) {};
  rt::set_jobs_hooks(h);
  // One plain bottom-level geometry at 0x4000.
  const GeometryDesc g{0, 1, 0, 42, 6, 30, 10, 0x10'1000, 0x10'2000, 12};
  put(0x4000, &g, sizeof g);
}

BuildDesc build(u64 dest, u32 flags, u64 scratch) {
  BuildDesc d{};
  d.dest = dest;
  d.inputs = {1, flags, 1, 0, 0x4000};
  d.scratch = scratch;
  return d;
}

}  // namespace

TEST(gpu_rt_a_build_call_places_and_gives_scratch_to_its_jobs) {
  install();
  BuildDesc d[5] = {build(0xD000, 0x2, 0x8000), build(0xD100, 0x22, 0x8400), build(0, 0, 0x8800),
                    build(0xD300, 0x2, 0x8C00), build(0xD400, 0x22, 0x9000)};
  d[3].inputs.descs = 0x50'0000;  // its geometries unreadable: refused
  put(0x1000, d, sizeof d);
  struct Placed {
    u64 dest, need;
    std::string_view what;
  };
  std::vector<Placed> placed;
  std::vector<std::pair<u64, u64>> scratch_asked;
  rt::BuildCall call;
  call.read = kRead;
  call.info = kInfo;
  call.stand_in = 0xEE00;
  // An updatable structure of 2000 bytes stands at 0xD100 (not at 0xD400).
  call.standing = [](u64 dest, bool top) -> std::optional<u64> {
    return dest == 0xD100 && !top ? std::optional<u64>{2000} : std::nullopt;
  };
  call.placed = [&](u64 dest, u64 need, std::string_view what) -> std::optional<rt::Placement> {
    placed.push_back({dest, need, what});
    if (dest == 0xD400) return std::nullopt;  // larger than its range
    return rt::Placement{std::make_shared<int>(1), nullptr};
  };
  call.title_scratch = [&](u64 dest, u64 at, std::span<const u64> all) -> std::optional<std::pair<u64, u64>> {
    scratch_asked.emplace_back(dest, at);
    CHK(all.size() == 5 && all[2] == 0x8800);
    return std::pair<u64, u64>{0xF000'0000 + at, 0x400};
  };
  std::vector<rt::CopyUse> copies;
  const auto jobs = rt::build_call(call, 5, 0x1000, copies);
  REQUIRE(jobs.size() == 2);
  CHK(jobs[0].job.dest == 0xD000 && jobs[0].need == 4096 && jobs[0].scratch.first == 0xF000'8000);
  CHK(jobs[1].job.dest == 0xD100 && jobs[1].need == 2000 && jobs[1].scratch.first == 0xF000'8400);
  REQUIRE(placed.size() == 3);
  CHK(placed[0].what == "a build" && placed[1].what == "an update");
  CHK(placed[2].dest == 0xD400 && placed[2].need == 4096 && placed[2].what == "an update with no structure, a full build");
  CHK((scratch_asked == std::vector<std::pair<u64, u64>>{{0xD000, 0x8000}, {0xD100, 0x8400}}));
  CHK(copies.size() >= 4);
  CHK(rt::call_counts().builds == 1);
}

TEST(gpu_rt_a_rehydrate_call_is_never_an_update) {
  install();
  RehydrateDesc d[3]{};
  d[0].dest = 0xE000;
  d[0].inputs = {1, 0x22, 1, 0, 0x4000};
  d[2].dest = 0xE200;
  d[2].inputs = {1, 0x2, 1, 0, 0x4000};
  put(0x2000, d, sizeof d);
  rt::RehydrateCall call;
  call.read = kRead;
  call.info = kInfo;
  call.stands = [](u64 dest) { return dest == 0xE200; };
  std::vector<rt::CopyUse> copies;
  const auto jobs = rt::rehydrate_call(call, 3, 0x2000, copies);
  REQUIRE(jobs.size() == 2);
  CHK(jobs[0].dest == 0xE000 && jobs[0].flags == 0x2 && jobs[0].info.ResultDataMaxSizeInBytes == 4096);
  CHK(jobs[1].dest == 0xE200);
  const auto c = rt::call_counts();
  CHK(c.rehydrates == 1 && c.rehydrate_over == 1 && c.builds == 0);
  // At most 4096 descriptions are read.
  CHK(rt::rehydrate_call(call, 100000, 0x2000, copies).size() == 2);
}
