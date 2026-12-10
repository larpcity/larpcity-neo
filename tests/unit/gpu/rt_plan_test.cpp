// Host ray tracing (rt.rs): a call's transforms in upload memory and its
// decodes in one buffer, the geometries pointed at them; without memory the
// jobs that need it are taken out and their structures lost.
#include <cstring>
#include <vector>

#include "check.h"
#include "larp/gpu/rt_plan.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

std::vector<u64> g_lost;
void lost(u64 dest) { g_lost.push_back(dest); }

rt::Job job(u64 dest, usize geometries) {
  rt::Job j;
  j.dest = dest;
  j.geometries.resize(geometries);
  return j;
}

}  // namespace

TEST(gpu_rt_transforms_go_in_upload_memory) {
  rt::detail::reset_plan_for_test();
  g_lost.clear();
  std::vector<rt::Job> jobs{job(1, 2), job(2, 1), job(3, 1)};
  jobs[0].transforms.push_back({1, 0x500, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}});
  jobs[2].transforms.push_back({0, 0x600, {}});
  jobs[2].transforms[0].bytes.fill(7);
  CHK(rt::transform_bytes(jobs) == 96);
  std::vector<u8> upload(96);
  rt::place_transforms(jobs, rt::Upload{0x8000, upload.data()}, lost);
  CHK(jobs[0].geometries[1].Triangles.Transform3x4 == 0x8000 && jobs[2].geometries[0].Triangles.Transform3x4 == 0x8030);
  CHK(jobs[0].geometries[0].Triangles.Transform3x4 == 0);
  u32 first[12];
  std::memcpy(first, upload.data(), 48);
  CHK(first[0] == 1 && first[11] == 12 && upload[48] == 7 && rt::plan_counts().transforms == 2);
  // No upload memory: the jobs with transforms go.
  rt::place_transforms(jobs, std::nullopt, lost);
  CHK(jobs.size() == 1 && jobs[0].dest == 2 && (g_lost == std::vector<u64>{1, 3}) && rt::plan_counts().no_memory == 1);
  // None to place: nothing taken.
  rt::place_transforms(jobs, std::nullopt, lost);
  CHK(jobs.size() == 1 && rt::plan_counts().no_memory == 1);
}

TEST(gpu_rt_decodes_share_one_buffer_indices_first) {
  rt::detail::reset_plan_for_test();
  g_lost.clear();
  std::vector<rt::Job> jobs{job(1, 2), job(2, 1), job(3, 1)};
  jobs[0].positions.push_back({0, {0xC000'0010, 0x10}, 100, 8});
  jobs[0].decodes.push_back({1, {0xD000'0000, 4}, 43, true});
  jobs[1].decodes.push_back({0, {0xD100'0000, 0}, 1, false});
  CHK(rt::decoded_bytes(jobs) == 512 + 256 + 1280);
  const auto d = rt::plan_decodes(jobs, 0x10'0000, lost);
  REQUIRE(d.size() == 3);
  CHK(!d[0].positions && d[0].dest == 0x10'0000 && (d[0].constants == std::array<u32, 4>{43, 1, 4, 0}) && d[0].groups == 1);
  CHK(!d[1].positions && d[1].dest == 0x10'0200 && d[1].source == 0xD100'0000);
  CHK(d[2].positions && d[2].dest == 0x10'0300 && (d[2].constants == std::array<u32, 4>{100, 8, 0x10, 0}) && d[2].groups == 2);
  CHK(jobs[0].geometries[1].Triangles.IndexBuffer == 0x10'0000 && jobs[1].geometries[0].Triangles.IndexBuffer == 0x10'0200);
  CHK(jobs[0].geometries[0].Triangles.VertexBuffer.StartAddress == 0x10'0300);
  const auto c = rt::plan_counts();
  CHK(c.decoded == 2 && c.positions == 1 && c.position_vertices == 100);
  // No buffer: the jobs needing a decode go.
  const auto none = rt::plan_decodes(jobs, std::nullopt, lost);
  CHK(none.empty() && jobs.size() == 1 && jobs[0].dest == 3 && (g_lost == std::vector<u64>{1, 2}));
  // Nothing to decode: no buffer needed.
  CHK(rt::plan_decodes(jobs, std::nullopt, lost).empty() && jobs.size() == 1);
}
