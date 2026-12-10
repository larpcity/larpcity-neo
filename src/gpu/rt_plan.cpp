// larp-gpu rt.rs: transforms and decodes of a call's jobs (see rt_plan.h).
#include "larp/gpu/rt_plan.h"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace larp::gpu::rt {
namespace {

std::atomic<u64> g_transforms{0}, g_decoded{0}, g_positions{0}, g_vertices{0}, g_no_memory{0};

u64 positions_bytes(u32 vertices) { return (u64{vertices} * 12 + 255) / 256 * 256; }

u32 div_ceil(u32 a, u32 b) { return (a + b - 1) / b; }

}  // namespace

u64 transform_bytes(const std::vector<Job>& jobs) noexcept {
  u64 n = 0;
  for (const auto& j : jobs) n += j.transforms.size();
  return 48 * n;
}

void place_transforms(std::vector<Job>& jobs, std::optional<Upload> upload, Lost lost) {
  const u64 bytes = transform_bytes(jobs);
  if (bytes == 0) return;
  if (!upload) {
    g_no_memory.fetch_add(1, std::memory_order_relaxed);
    std::erase_if(jobs, [&](const Job& j) {
      if (j.transforms.empty()) return false;
      if (lost != nullptr) lost(j.dest);
      return true;
    });
    return;
  }
  u64 at = 0;
  for (auto& job : jobs)
    for (const auto& t : job.transforms) {
      std::memcpy(upload->data + at, t.bytes.data(), 48);
      job.geometries[t.geometry].Triangles.Transform3x4 = upload->gpu + at;
      at += 48;
    }
  g_transforms.fetch_add(bytes / 48, std::memory_order_relaxed);
}

u64 decoded_bytes(const std::vector<Job>& jobs) noexcept {
  u64 n = 0;
  for (const auto& j : jobs) {
    for (const auto& d : j.decodes) n += decoded_indices(d.triangles);
    for (const auto& p : j.positions) n += positions_bytes(p.vertices);
  }
  return n;
}

std::vector<DecodeDispatch> plan_decodes(std::vector<Job>& jobs, std::optional<u64> base, Lost lost) {
  std::vector<DecodeDispatch> out;
  if (decoded_bytes(jobs) == 0) return out;
  if (!base) {
    // No buffer: the structures with packed indices or quantised positions
    // get none (the buffer's failure counted as no memory).
    g_no_memory.fetch_add(1, std::memory_order_relaxed);
    std::erase_if(jobs, [&](const Job& j) {
      if (j.decodes.empty() && j.positions.empty()) return false;
      if (lost != nullptr) lost(j.dest);
      return true;
    });
    return out;
  }
  u64 at = 0;
  for (auto& job : jobs)
    for (const auto& d : job.decodes) {
      out.push_back({false,
                     {d.triangles, d.swap ? 1u : 0u, static_cast<u32>(d.source.second), 0},
                     d.source.first,
                     *base + at,
                     std::max(div_ceil(div_ceil(d.triangles, 2), 64), 1u)});
      job.geometries[d.geometry].Triangles.IndexBuffer = *base + at;
      at += decoded_indices(d.triangles);
      g_decoded.fetch_add(1, std::memory_order_relaxed);
    }
  for (auto& job : jobs)
    for (const auto& p : job.positions) {
      out.push_back({true,
                     {p.vertices, p.stride, static_cast<u32>(p.source.second), 0},
                     p.source.first,
                     *base + at,
                     std::max(div_ceil(p.vertices, 64), 1u)});
      job.geometries[p.geometry].Triangles.VertexBuffer.StartAddress = *base + at;
      at += positions_bytes(p.vertices);
      g_positions.fetch_add(1, std::memory_order_relaxed);
      g_vertices.fetch_add(p.vertices, std::memory_order_relaxed);
    }
  return out;
}

PlanCounts plan_counts() {
  return {g_transforms.load(), g_decoded.load(), g_positions.load(), g_vertices.load(), g_no_memory.load()};
}

void detail::reset_plan_for_test() {
  for (auto* a : {&g_transforms, &g_decoded, &g_positions, &g_vertices, &g_no_memory}) *a = 0;
}

}  // namespace larp::gpu::rt
