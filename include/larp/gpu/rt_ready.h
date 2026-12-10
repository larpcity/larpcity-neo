// Host ray tracing (part of the port of larp-gpu rt.rs): what the host side
// needs, made once at the first ask: the device's ray-tracing interface, the
// layer's passes, the positions' pool, the counters' buffer and the empty
// top level.
//
// Made only where the title's builder is hooked and the device is at
// ray-tracing tier 1.1 or above (inline ray queries, the tier-1.1 vertex
// formats); else host ray tracing is off: the title's build, rehydrate and
// copy calls make no structures, and the dispatches of the programs
// translated with host queries are dropped.
//
// The empty top level is built on a list of the layer's and run before
// anything could bind it: a heap slot or a query bound before the first
// build there names it.
//
// The counters' buffer: the sites' counters, the instance misses and the
// committed hits' samples (sites::kSamplesAt + kSamples dwords), then from
// kPositionCountsAt the counts of a replacement that reads positions.
//
// Not here: the rest of rt.rs.
#pragma once

#include <d3d12.h>

#include <functional>
#include <optional>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/rt_passes.h"
#include "larp/shader/emit/sites.h"

namespace larp::gpu::rt {

inline constexpr u32 kCountDwords = shader::emit::sites::kSamplesAt + shader::emit::sites::kSamples;
inline constexpr u32 kPositionCountsAt = 34000 / 4;
inline constexpr u32 kPositionCounts = 16;
static_assert(kCountDwords <= kPositionCountsAt);
inline constexpr u32 kCountsDwords = kPositionCountsAt + kPositionCounts;

// A buffer of the layer's (owned reference) and its card address.
struct OwnedBuffer {
  ID3D12Resource* resource = nullptr;
  u64 gpu = 0;
};

struct ReadyHooks {
  // bvh::hooked: the title's builder is hooked.
  bool (*hooked)() = nullptr;
  // The host device (not owned); none without a host.
  ID3D12Device* (*device)() = nullptr;
  // A device-local buffer shaders may write, starting in `state`.
  std::optional<OwnedBuffer> (*buffer)(u64 size, D3D12_RESOURCE_STATES state, std::string_view what) = nullptr;
  // host::shared_buffer: a mapped buffer of `size` bytes (its mapping in `data`).
  std::optional<OwnedBuffer> (*shared_buffer)(u64 size, u8** data) = nullptr;
  // The positions' pool of `size` bytes in unordered access: reserved where
  // it can be (and the pool's ranges opened over it), else whole.
  std::optional<OwnedBuffer> (*pool)(u64 size) = nullptr;
  // The pool's size (LARP_RT_POSITIONS_MB).
  u64 (*pool_bytes)() = nullptr;
  // Records `record` on a list of the layer's and runs it; false: none.
  bool (*run)(const std::function<void(ID3D12GraphicsCommandList4*)>& record) = nullptr;
};
void set_ready_hooks(const ReadyHooks& hooks) noexcept;

struct Ready {
  ID3D12Device5* device = nullptr;
  Pass decode, positions, triangles, copy, instances;
  OwnedBuffer empty;
  OwnedBuffer counts;
  u8* counts_data = nullptr;
  OwnedBuffer pool;
};

// The device's ray-tracing tier (D3D12_OPTIONS5; none: the query failed).
[[nodiscard]] std::optional<i32> device_tier(ID3D12Device* device);

// The empty top level, built on a list of the layer's and run now.
[[nodiscard]] std::optional<OwnedBuffer> make_empty(ID3D12Device5* device);

// Ready, made at the first ask; none without the builder's hooks or below
// tier 1.1 (said once).
[[nodiscard]] const Ready* ready();
// Ready if it is made, without making it.
[[nodiscard]] const Ready* made();
// The device's tier as read at the making (0 before).
[[nodiscard]] i32 tier();

namespace detail {
// Makes Ready again at the next ask (the objects of the last are released).
void reset_ready_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
