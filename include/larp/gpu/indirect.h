// Indirect execution's arguments, bounded before the GPU reads them (port of
// larp-gpu indirect.rs). The title's own compute passes write most of them; a
// pass we drop or translate wrongly leaves whatever the memory held, and a
// draw of four billion vertices or a dispatch past the host's limits runs
// until the host resets the display driver. So active records are copied and
// clamped on the GPU into a device-local scratch buffer, just before
// execution, by a compute shader of ours (HLSL compiled by the system's
// compiler, d3dcompiler_47.dll; a 5.1 shader), leaving the title's argument
// and count buffers untouched.
//
// Each clamp of a recording writes a place of the list's scratch buffer of
// its own (HostList::indirect_slot), which stays in the common state as the
// host copies do: what orders the record's write before the clamp's read is
// the title's barrier to execute-indirect, widened to the clamp's compute
// read (barriers' Read::widen), and the clamp's write before the fetch one
// global barrier after it (barriers::wait, Wait::ClampAfter). The budget's
// words are touched by atomics only, between clamps unordered. The
// executions that read the scratch record no barrier of their own.
//
// When a count buffer is given, threads at or past min(max, count) return
// immediately without charging the list's budget or reading uninitialized
// tail slots. Each list has a budget (2^27 vertex instances or threads,
// groups counted as 64 threads, mesh groups as 128): active records past it
// run empty, saturating without 32-bit wraparound.
//
// A draw record of 2^23 or more vertices or indices an instance, and a mesh
// record over 65,535 groups, is a slot the title has not filled (it leaves
// all ones there): such a record runs empty and charges nothing.
//
// The host device and the host list's parts (its budget words, its scratch
// slots, its D3D12 list) go through IndirectHooks until host.rs is ported.
// Not ported: the diagnostics build's record_check, EXEMPT_ASKED and the
// copystat count (the shader keeps the check's mode, bit 3, as it is).
#pragma once

#include <array>
#include <optional>
#include <string_view>
#include <utility>

#include "larp/core/base.h"
#include "larp/gpu/list.h"

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12PipelineState;
struct ID3D12Resource;
struct ID3D12RootSignature;

namespace larp::gpu::indirect {

// The parts bound_split makes of a dispatch, the most groups of each, and the
// bytes between them.
inline constexpr u32 kSplit = 2;
inline constexpr u32 kPart = 65'535;
inline constexpr u64 kPartBytes = 12;

// Why an indirect dispatch of a program with a group base is executed as the
// title made it, not in parts (bounded): what keeps its record at or below
// kPart groups in x at every render size the layer gives (at most 3840x2160:
// 240 x 136 tiles of 16 pixels), or that nothing read says it can pass them.
enum class Bound : u8 {
  // The CPU writes the count and caps it: the batch cull's blocks (at most 17
  // and 1,024).
  Cpu = 0,
  // The writer adds a fixed amount once per group of a dispatch of its own
  // (the classified gathers, at most 9,180 at 2160p; the reconstruction,
  // 1,170 at 1080p; the water simulation, 1,024).
  Writer = 1,
  // The writer adds once per 16x16 tile of the screen (at most 32,640).
  Screen = 2,
  // No bound is read for it, and nothing read says its record can pass the
  // limit (it is not one of the programs executed in parts).
  Unread = 3,
};

// Whether an indirect dispatch of program `hash` (its content hash, 16 hex
// digits) is executed as the title made it, and why: every program but those
// whose writer's arithmetic can pass kPart groups in x (none: executed in
// parts, bound_split).
[[nodiscard]] std::optional<Bound> bounded(std::string_view hash) noexcept;

struct IndirectHooks {
  // host::host().device (null: no host device).
  ID3D12Device* (*host_device)() = nullptr;
  // HostList::budget: the GPU address of the list's budget words (none:
  // there are none).
  std::optional<u64> (*host_list_budget)(const list::HostList* host_list) = nullptr;
  // HostList::indirect_slot: `size` bytes of the list's scratch buffer no
  // earlier clamp of the recording wrote, and where they start (the buffer
  // borrowed, held by the list; none: refused).
  std::optional<std::pair<ID3D12Resource*, u64>> (*host_list_indirect_slot)(const list::HostList* host_list,
                                                                             u64 size) = nullptr;
  // HostList::list (borrowed).
  ID3D12GraphicsCommandList* (*host_list_commands)(const list::HostList* host_list) = nullptr;
};
void set_indirect_hooks(const IndirectHooks& hooks) noexcept;

// The clamp's pipeline: one of our own that any run can make, for what the
// host says of itself in a pipeline's cached blob (pipeline blobs). Null: no
// clamp (said once, as a warning: indirect execution is dropped).
[[nodiscard]] ID3D12PipelineState* own_pipeline();

// Records, in `host_list`, the non-destructive clamp of the record at
// `src`/`src_offset` of one dispatch that a program with a group base runs,
// one of those bounded does not exempt, into the list's scratch buffer:
// kSplit records follow each other there, of which the first has the first
// kPart groups in x and the next the ones after (empty if there are none),
// and one global barrier after them (Wait::ClampAfter). The scratch buffer
// (borrowed, the list holds it), and where in it the records are; none, with
// nothing recorded, if the record, the clamp, the budget or a slot is not
// there.
[[nodiscard]] std::optional<std::pair<ID3D12Resource*, u64>> bound_split(const list::HostList* host_list,
                                                                        ID3D12Resource* src, u64 src_offset);

namespace detail {

// The clamp's root signature and pipeline (references of their own).
struct Clamp {
  ID3D12RootSignature* root = nullptr;
  ID3D12PipelineState* pso = nullptr;
};
// The clamp's HLSL.
[[nodiscard]] std::string_view source() noexcept;
// The clamp made on `device` (none: what failed is said as a warning).
[[nodiscard]] std::optional<Clamp> make_for(ID3D12Device* device);
// Minimum record byte stride for a supported PC indirect argument `kind`.
[[nodiscard]] std::optional<u32> min_stride(u32 kind) noexcept;
// Validates record alignment (spec: kind, stride, records) and returns the
// scratch byte size stride * records.
[[nodiscard]] std::optional<u64> validate_layout(std::array<u32, 3> spec, u64 src_offset,
                                                 std::optional<u64> count_offset) noexcept;
// Bits of the clamp's `has_count`: one dispatch in parts.
inline constexpr u32 kInParts = 4;
// Records the clamp, the records written from `dst_at` bytes into `dst`, with
// no barrier and no transition. `how`: kInParts, one dispatch in parts
// (bound_split); 0, not. False, with nothing recorded, if the layout or the
// addresses do not fit the clamp.
[[nodiscard]] bool record_clamp_at(const Clamp& c, ID3D12GraphicsCommandList* l, ID3D12Resource* dst, u64 dst_at,
                                   u64 budget, ID3D12Resource* src, u64 src_offset,
                                   std::optional<std::pair<ID3D12Resource*, u64>> count, std::array<u32, 3> spec,
                                   u32 how);

}  // namespace detail

}  // namespace larp::gpu::indirect
