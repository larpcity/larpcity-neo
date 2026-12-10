// Host ray tracing (rt.rs): the position passes' dispatches: one a geometry
// for a bottom level's copy, the instance pass's, and a pool copy's.
#include "check.h"
#include "larp/gpu/rt_dispatch.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

TEST(gpu_rt_a_copy_is_one_dispatch_a_geometry) {
  D3D12_RAYTRACING_GEOMETRY_DESC g[3]{};
  // Indexed 16-bit, with a transform.
  g[0].Triangles.VertexBuffer = {0xC000'0004, 12};
  g[0].Triangles.VertexCount = 50;
  g[0].Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
  g[0].Triangles.IndexFormat = DXGI_FORMAT_R16_UINT;
  g[0].Triangles.IndexCount = 300;  // 100 triangles
  g[0].Triangles.IndexBuffer = 0xD000'0022;
  g[0].Triangles.Transform3x4 = 0xE000'0030;
  // Not indexed: 10 triangles.
  g[1].Triangles.VertexBuffer = {0xC100'0000, 8};
  g[1].Triangles.VertexCount = 30;
  g[1].Triangles.VertexFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
  // No vertex buffer: none, views of the pool.
  g[2].Triangles.VertexCount = 9;
  u64 triangles = 0;
  const auto d = rt::copy_dispatches(g, 0x7000'0000, 0x400, triangles);
  REQUIRE(d.size() == 3);
  CHK(triangles == 110);
  CHK((d[0].constants == std::array<u32, 16>{100, 0, 0, 3, 6, 12, 50, 4, 2, 2, 1, 0, 128, 0, 0, 0}));
  CHK(d[0].vb.at == 0xC000'0000 && d[0].ib.at == 0xD000'0020 && d[0].tf.at == 0xE000'0030 && d[0].groups == 2);
  CHK(d[0].out == 0x7000'0400);
  // No index buffer: the vertices' view; no transform: the same.
  CHK(d[1].constants[0] == 10 && d[1].constants[1] == 100 && d[1].constants[8] == 0 && d[1].ib.at == 0xC100'0000);
  CHK(d[1].constants[10] == 0 && d[1].tf.at == 0xC100'0000 && d[1].groups == 1);
  CHK(d[2].constants[0] == 0 && d[2].constants[1] == 110 && d[2].vb.at == 0x7000'0000 && d[2].groups == 1);
}

TEST(gpu_rt_instance_and_pool_copy_dispatches) {
  const auto i = rt::instance_dispatch(130, 6, 0xC000'0104, 4);
  CHK((i.constants == std::array<u32, 4>{130, 6, 4, 0}) && i.source == 0xC000'0100 && i.groups == 3);
  CHK(rt::instance_dispatch(0, 0, 0x10, 0).groups == 0);
  auto c = rt::pool_copy_dispatch(0x100, 0x2000, 64 * 16 + 16);
  CHK((c.constants == std::array<u32, 4>{0x100, 0x2000, 65, 128}) && c.groups == 2);
  // Groups are capped; the threads step by those dispatched.
  c = rt::pool_copy_dispatch(0, 0, u64{70000} * 64 * 16);
  CHK(c.groups == rt::kMostGroups && c.constants[3] == rt::kMostGroups * 64);
  CHK(rt::pool_copy_dispatch(0, 0, 0).groups == 1);
}
