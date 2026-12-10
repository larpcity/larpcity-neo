// Host ray tracing (part of the port of larp-gpu rt.rs): the title's
// structure descriptions as the host builds and sizes them.
//
// The title builds its structures through XboxBvhBuilder.dll (bvh hooks the
// calls); its prebuild is answered with the host device's sizes of the same
// inputs, translated as the build translates them (`header`, `describe`:
// levels, counts, formats, flags, which buffers are present; no buffer is
// read, as D3D12's prebuild reads none). Every size the title has for a
// structure and its scratch comes from this, so its arena, budget and caps
// count the host's bytes. Inputs the layer does not build by their
// description (procedural, a format or layout it does not take) are answered
// 0, the title's own word for no structure: it allocates and builds nothing
// for them.
//
// The host's formats: vertex format 16 (quantised positions) decoded to
// R32G32B32_FLOAT with a stride of 12 by a pass of the layer's; the packed
// index format 53 decoded to R16_UINT, three indices a triangle.
//
// Not here yet: the rest of rt.rs (the structure memory, the builds, copies
// and compactions, the passes, the map of structures, the heap's views, the
// reports).
#pragma once

#include <d3d12.h>

#include <array>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::rt {

// Geometries of one bottom level the host builds and sizes at most.
inline constexpr u32 kMostGeometries = u32{1} << 16;
// Bytes of vertex format 16's header before the vertex buffer.
inline constexpr u64 kHeader = 32;
// A geometry description's bytes.
inline constexpr u64 kGeometryBytes = 56;

// Why a structure is not built by its description (the prebuild answers 0;
// a build is refused). The first five and Unreadable are of the description
// alone; the others only a build's buffers show.
enum class Refusal : u8 {
  VertexFormat,
  IndexFormat,
  // A stride that is not a multiple of the vertex format's component, or a
  // buffer's host address not on its element's size.
  Alignment,
  // A vertex, index or instance buffer with no host copy.
  NoCopy,
  Procedural,
  // Descriptions through an array of pointers.
  Layout,
  // A description that cannot be read.
  Unreadable,
  // Vertex format 16 whose header is not readable title memory.
  Header,
};
inline constexpr usize kRefusals = 8;
[[nodiscard]] std::string_view refusal_name(Refusal r) noexcept;

// The component bytes of a vertex format the host builds from (tier 1.1);
// none for others.
[[nodiscard]] constexpr std::optional<u64> component(u32 format) noexcept {
  switch (format) {
    case 6: case 16: case 24: return 4;
    case 10: case 34: case 13: case 37: case 11: case 35: return 2;
    case 28: case 31: case 49: case 51: return 1;
    default: return std::nullopt;
  }
}
// The bytes of one vertex of a format `component` takes.
[[nodiscard]] constexpr u64 vertex_bytes(u32 format) noexcept {
  switch (format) {
    case 6: return 12;
    case 16: case 10: case 13: case 11: return 8;
    case 34: case 37: case 35: case 24: case 28: case 31: return 4;
    default: return 2;
  }
}
// The bytes the packed-index decode writes for `triangles`, on 256: 12 a pair.
[[nodiscard]] constexpr u64 decoded_indices(u32 triangles) noexcept {
  return ((u64{triangles} + 1) / 2 * 12 + 255) / 256 * 256;
}

// Reads `len` bytes of title memory at `at` into `into` (false: unreadable).
using ReadTitle = std::function<bool(u64 at, void* into, usize len)>;

// The 24-byte D3D12 inputs (type, flags, count, layout, pointer) as the host
// takes them: the level, the D3D12 build flags (the title's bits above them
// dropped), the count, the title address of the descriptions.
struct Header {
  bool top = false;
  u32 flags = 0;
  u32 count = 0;
  u64 descs = 0;
};
[[nodiscard]] std::expected<Header, Refusal> header(const ReadTitle& read, u64 at);

// A geometry description as the host builds it, from its 56 bytes alone, and
// the title's side the build reads buffers by.
struct Described {
  D3D12_RAYTRACING_GEOMETRY_DESC desc{};
  // The title's index and vertex formats; the transform field (an address, or
  // at a prebuild a marker: 0 none); index and vertex counts; index and vertex
  // buffers (title addresses); stride (the low 15 bits); corner swap (bit 15).
  u32 index_format = 0;
  u32 vertex_format = 0;
  u64 transform = 0;
  u32 indices = 0;
  u32 vertices = 0;
  u64 ib = 0;
  u64 vb = 0;
  u64 stride = 0;
  bool swap = false;
};
// The geometry description at `g` in host form, reading no buffer: each
// address the build will have is `stand_in`, the others 0.
[[nodiscard]] std::expected<Described, Refusal> describe(const ReadTitle& read, u64 g, u64 stand_in);

// D3D12 inputs of a structure: `count` instances at `instances` for a top
// level, `geometries` for a bottom level.
[[nodiscard]] D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS host_inputs(
    bool top, u32 flags, u32 count, std::span<const D3D12_RAYTRACING_GEOMETRY_DESC> geometries, u64 instances);

// The host device's prebuild of inputs.
using PrebuildInfo = std::function<void(const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& inputs,
                                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO& info)>;
// In place of the DLL's prebuild: the sizes (result, scratch, update scratch)
// the title is told for the 24-byte inputs at `inputs`; 0 for inputs the
// layer does not build by their description (counted by why). A stream
// description (`stream` not 0) is said once and not read. `stand_in`: a host
// address that stands for every buffer present.
[[nodiscard]] std::array<u64, 3> prebuild(const ReadTitle& read, const PrebuildInfo& info, u64 stand_in, u64 inputs,
                                          u64 stream);
// The most instances a top level of each result size was asked for.
[[nodiscard]] std::map<u64, u32> top_asks();

// The next entry for a job index from an index-sorted table list.
template <typename T>
[[nodiscard]] const T* next_indexed(std::span<const std::pair<usize, T>> items, usize& cursor, usize index) {
  while (cursor < items.size() && items[cursor].first < index) ++cursor;
  if (cursor >= items.size() || items[cursor].first != index) return nullptr;
  return &items[cursor++].second;
}

namespace detail {
// Prebuilds of bottom and top levels sized, with stream descriptions; and
// prebuilds answered 0 by refusal.
struct PrebuildCounts {
  u64 bottom = 0;
  u64 top = 0;
  u64 stream = 0;
  std::array<u64, kRefusals> zero{};
};
[[nodiscard]] PrebuildCounts prebuild_counts();
void reset_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
