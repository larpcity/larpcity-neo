// Host ray tracing (part of the port of larp-gpu rt.rs): the layer's compute
// passes, their sources and root shapes, and how a pass is made.
//
// - kDecode: the console's packed index buffer (DXGI format 53) as 16-bit
//   indices, one pair of triangles a thread (three whole dwords a pair).
// - kPositions: vertex format 16 (a quantised position of 8 bytes, after a
//   32-byte header of offset, mode and scale) as R32G32B32_FLOAT.
// - kInstances: the title's 64-byte instance descriptions with the bottom
//   level's title address replaced by its host structure's (a binary search
//   of a (title, host) table sorted by title address), the flags cut to
//   D3D12's four, a miss masked and counted; and each instance's copy offset
//   into the instance array.
// - kTriangles: a bottom level's copy of its triangles' positions, one
//   geometry a dispatch, vertices decoded as D3D12 reads them.
// - kCopy: a range of the pool copied to another, 16 bytes a step
//   (RWStructuredBuffer: Wine's d3dcompiler_47 has no RWByteAddressBuffer
//   Load4).
//
// Not here: the rest of rt.rs (see rt_describe.h).
#pragma once

#include <d3d12.h>

#include <array>
#include <expected>
#include <string>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::rt {

// Root parameters: `constants` constants at b0, then root SRVs and UAVs from
// register 0 each.
struct RootShape {
  u32 constants = 0;
  u32 srvs = 0;
  u32 uavs = 0;
};
inline constexpr RootShape kDecodeRoot{4, 1, 1};
inline constexpr RootShape kPositionsRoot{4, 1, 1};
inline constexpr RootShape kInstancesRoot{4, 3, 3};
inline constexpr RootShape kTrianglesRoot{16, 3, 1};
inline constexpr RootShape kCopyRoot{4, 0, 1};

extern const std::string_view kDecode;
extern const std::string_view kPositions;
extern const std::string_view kInstances;
extern const std::string_view kTriangles;
extern const std::string_view kCopy;

// A compute pass of ours (owned references).
struct Pass {
  ID3D12RootSignature* root = nullptr;
  ID3D12PipelineState* pso = nullptr;
  Pass() = default;
  Pass(ID3D12RootSignature* r, ID3D12PipelineState* p) : root(r), pso(p) {}
  Pass(Pass&& o) noexcept : root(o.root), pso(o.pso) { o.root = nullptr, o.pso = nullptr; }
  Pass& operator=(Pass&& o) noexcept;
  Pass(const Pass&) = delete;
  Pass& operator=(const Pass&) = delete;
  ~Pass();
  void bind(ID3D12GraphicsCommandList* list) const;
};

// `source` compiled as cs_5_1 (main): its bytecode, or the compiler's text.
[[nodiscard]] std::expected<std::string, std::string> compile(std::string_view source);
// The root signature of `shape`, serialised.
[[nodiscard]] std::expected<std::string, std::string> root_blob(const RootShape& shape);
// One of our passes, `source` compiled for a root signature of `shape`; none
// (said, with `what`) when it does not compile or has no pipeline.
[[nodiscard]] std::expected<Pass, std::string> pass(ID3D12Device* device, std::string_view what,
                                                    std::string_view source, const RootShape& shape);

// kPositions on the CPU: one vertex (dwords d0, d1) with its header's 8
// dwords (offset, mode, scale).
[[nodiscard]] std::array<float, 3> quantised(const std::array<u32, 8>& header, u32 d0, u32 d1) noexcept;

}  // namespace larp::gpu::rt
