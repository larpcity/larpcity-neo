// Host ray tracing's descriptions (rt.rs): formats, the 24-byte inputs and
// 56-byte geometry descriptions read from title memory as the host builds
// them, the prebuild's answer, and the Rust's sorted table cursor test.
#include <cstring>
#include <map>
#include <vector>

#include "check.h"
#include "larp/gpu/rt_describe.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

// Title memory: bytes by address.
struct Memory {
  std::map<u64, std::vector<u8>> blocks;
  void put(u64 at, const void* data, usize len) {
    auto& b = blocks[at];
    b.assign(static_cast<const u8*>(data), static_cast<const u8*>(data) + len);
  }
  rt::ReadTitle reader() const {
    return [this](u64 at, void* into, usize len) {
      for (const auto& [start, bytes] : blocks)
        if (at >= start && at + len <= start + bytes.size()) {
          std::memcpy(into, bytes.data() + (at - start), len);
          return true;
        }
      return false;
    };
  }
};

#pragma pack(push, 1)
struct Inputs {
  u32 kind, flags, count, layout;
  u64 descs;
};
struct Geometry {
  u32 type, flags;
  u64 transform;
  u32 index_format, vertex_format, indices, vertices;
  u64 ib, vb, stride;
};
#pragma pack(pop)
static_assert(sizeof(Inputs) == 24 && sizeof(Geometry) == 56);

Geometry triangles(u32 index_format, u32 vertex_format, u64 stride) {
  return Geometry{0, 1, 0x5000, index_format, vertex_format, 300, 100, 0x6000, 0x7000, stride};
}

}  // namespace

TEST(gpu_rt_vertex_formats_the_host_builds_from) {
  CHK(rt::component(6) == 4u && rt::component(16) == 4u && rt::component(10) == 2u && rt::component(28) == 1u);
  CHK(!rt::component(2) && !rt::component(0));
  CHK(rt::vertex_bytes(6) == 12 && rt::vertex_bytes(16) == 8 && rt::vertex_bytes(34) == 4 && rt::vertex_bytes(49) == 2);
  CHK(rt::decoded_indices(0) == 0 && rt::decoded_indices(1) == 256 && rt::decoded_indices(42) == 256);
  CHK(rt::decoded_indices(43) == 512);  // 22 pairs, 264 bytes
  CHK(rt::refusal_name(rt::Refusal::Layout) == "array of pointers");
}

TEST(gpu_rt_inputs_and_geometries_are_read_as_the_host_takes_them) {
  Memory m;
  const Inputs top{0, 0xFFC4, 7, 0, 0x9000};
  m.put(0x1000, &top, sizeof top);
  const auto h = m.reader();
  const auto read = rt::header(h, 0x1000);
  REQUIRE(read.has_value());
  CHK(read->top && read->flags == 0x04 && read->count == 7 && read->descs == 0x9000);
  // An array of pointers is refused; with no descriptions it is no matter.
  const Inputs pointers{1, 0, 2, 1, 0x9000};
  m.put(0x2000, &pointers, sizeof pointers);
  CHK(rt::header(h, 0x2000).error() == rt::Refusal::Layout);
  const Inputs none{1, 0, 0, 1, 0};
  m.put(0x2100, &none, sizeof none);
  CHK(rt::header(h, 0x2100).has_value() && !rt::header(h, 0x2100)->top);
  CHK(rt::header(h, 0x3000).error() == rt::Refusal::Unreadable && rt::header(h, 0).error() == rt::Refusal::Unreadable);

  // A plain geometry: 32-bit indices, float3 vertices.
  Geometry g = triangles(42, 6, 12);
  m.put(0x4000, &g, sizeof g);
  auto d = rt::describe(h, 0x4000, 0xAB00);
  REQUIRE(d.has_value());
  const auto& t = d->desc.Triangles;
  CHK(d->desc.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES && d->desc.Flags == 1);
  CHK(t.IndexFormat == DXGI_FORMAT_R32_UINT && t.VertexFormat == DXGI_FORMAT_R32G32B32_FLOAT);
  CHK(t.IndexCount == 300 && t.VertexCount == 100 && t.VertexBuffer.StrideInBytes == 12);
  CHK(t.Transform3x4 == 0xAB00 && t.IndexBuffer == 0xAB00 && t.VertexBuffer.StartAddress == 0xAB00);
  CHK(d->ib == 0x6000 && d->vb == 0x7000 && d->transform == 0x5000 && !d->swap);
  // Packed indices (53) as 16-bit, whole triangles; the corner swap bit;
  // quantised vertices (16) as float3 with a stride of 12; no transform.
  g = triangles(53, 16, 0x8008);
  g.indices = 301;
  g.transform = 0;
  m.put(0x4100, &g, sizeof g);
  d = rt::describe(h, 0x4100, 0xAB00);
  REQUIRE(d.has_value());
  CHK(d->desc.Triangles.IndexFormat == DXGI_FORMAT_R16_UINT && d->desc.Triangles.IndexCount == 300);
  CHK(d->desc.Triangles.VertexFormat == DXGI_FORMAT_R32G32B32_FLOAT && d->desc.Triangles.VertexBuffer.StrideInBytes == 12);
  CHK(d->stride == 8 && d->swap && d->desc.Triangles.Transform3x4 == 0);
  // No indices, no vertices: no buffers.
  g = triangles(0, 10, 8);
  g.vertices = 0;
  m.put(0x4200, &g, sizeof g);
  d = rt::describe(h, 0x4200, 0xAB00);
  REQUIRE(d.has_value());
  CHK(d->desc.Triangles.IndexBuffer == 0 && d->desc.Triangles.VertexBuffer.StartAddress == 0);
  // Refusals of the description alone.
  g = triangles(42, 6, 12);
  g.type = 1;
  m.put(0x4300, &g, sizeof g);
  CHK(rt::describe(h, 0x4300, 1).error() == rt::Refusal::Procedural);
  g = triangles(42, 2, 12);
  m.put(0x4400, &g, sizeof g);
  CHK(rt::describe(h, 0x4400, 1).error() == rt::Refusal::VertexFormat);
  g = triangles(42, 6, 14);
  m.put(0x4500, &g, sizeof g);
  CHK(rt::describe(h, 0x4500, 1).error() == rt::Refusal::Alignment);
  g = triangles(7, 6, 12);
  m.put(0x4600, &g, sizeof g);
  CHK(rt::describe(h, 0x4600, 1).error() == rt::Refusal::IndexFormat);
  CHK(rt::describe(h, 0x4700, 1).error() == rt::Refusal::Unreadable);
}

TEST(gpu_rt_the_prebuild_answers_the_hosts_sizes_or_zero) {
  rt::detail::reset_for_test();
  Memory m;
  const Geometry g[2] = {triangles(42, 6, 12), triangles(57, 10, 8)};
  m.put(0x8000, g, sizeof g);
  const Inputs bottom{1, 0x2 | 0x400, 2, 0, 0x8000};
  m.put(0x1000, &bottom, sizeof bottom);
  const Inputs top{0, 0, 9, 0, 0x9000};
  m.put(0x1100, &top, sizeof top);
  const auto h = m.reader();
  std::vector<D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS> seen;
  std::vector<std::vector<D3D12_RAYTRACING_GEOMETRY_DESC>> seen_geometries;
  const rt::PrebuildInfo info = [&](const auto& inputs, auto& out) {
    seen.push_back(inputs);
    if (inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL)
      seen_geometries.emplace_back(inputs.pGeometryDescs, inputs.pGeometryDescs + inputs.NumDescs);
    out.ResultDataMaxSizeInBytes = inputs.NumDescs * 1000;
    out.ScratchDataSizeInBytes = 0;  // D3D12 may need none
    out.UpdateScratchDataSizeInBytes = 64;
  };
  // A bottom level: its geometries as the build has them, the flags cut.
  const auto sizes = rt::prebuild(h, info, 0xCAFE00, 0x1000, 0);
  CHK(sizes == std::array<u64, 3>{2000, 256, 64});
  REQUIRE(seen.size() == 1 && seen_geometries.size() == 1);
  CHK(seen[0].Flags == 0x2 && seen[0].NumDescs == 2 && seen[0].DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY);
  CHK(seen_geometries[0][1].Triangles.IndexFormat == DXGI_FORMAT_R16_UINT &&
      seen_geometries[0][1].Triangles.VertexBuffer.StartAddress == 0xCAFE00);
  // A top level: its instances stand in; the most asked of its size kept.
  CHK(rt::prebuild(h, info, 0xCAFE00, 0x1100, 0x77)[0] == 9000);
  CHK(seen.back().Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL && seen.back().InstanceDescs == 0xCAFE00);
  CHK(rt::top_asks() == std::map<u64, u32>{{9000, 9}});
  // A geometry the host does not build: 0, by why, and no device call.
  Geometry procedural = triangles(42, 6, 12);
  procedural.type = 1;
  m.put(0x8100, &procedural, sizeof procedural);
  const Inputs refused{1, 0, 1, 0, 0x8100};
  m.put(0x1200, &refused, sizeof refused);
  CHK(rt::prebuild(h, info, 0xCAFE00, 0x1200, 0) == std::array<u64, 3>{0, 0, 0} && seen.size() == 2);
  const auto c = rt::detail::prebuild_counts();
  CHK(c.bottom == 1 && c.top == 1 && c.stream == 1);
  CHK(c.zero[static_cast<usize>(rt::Refusal::Procedural)] == 1);
  // A structure of no size gets no scratch floor.
  const rt::PrebuildInfo empty = [](const auto&, auto& out) { out = {}; };
  CHK(rt::prebuild(h, empty, 1, 0x1000, 0) == std::array<u64, 3>{0, 0, 0});
}

TEST(gpu_rt_sorted_cursor_matches_linear_lookup_for_sparse_indices) {
  const std::vector<std::pair<usize, usize>> tables{{1, 10}, {4, 40}, {7, 70}};
  usize cursor = 0;
  for (usize index = 0; index < 9; ++index) {
    const usize* expected = nullptr;
    for (const auto& [at, value] : tables)
      if (at == index) expected = &value;
    const usize* got = rt::next_indexed<usize>(tables, cursor, index);
    CHK((got == nullptr) == (expected == nullptr));
    if (got != nullptr && expected != nullptr) CHK(*got == *expected);
  }
  CHK(cursor == tables.size());
}
