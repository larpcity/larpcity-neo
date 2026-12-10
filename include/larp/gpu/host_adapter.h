// host.rs's checks of the host device at its making and the answers of its adapter: require_shader_caps and
// require_ray_queries (over host_pure's verdicts; a refusal exits with EXIT_UNSUPPORTED_GPU), raytracing_tier, and
// Host's video_memory (with its said budget changes), video_memory_groups, log_video_memory, adapter_memory, is_amd,
// is_discrete_nvidia, is_nvidia_blackwell, nvidia_driver_version (its _from_umd is host_pure's). The adapter is an
// opaque IDXGIAdapter3 (null: the system does not name it) asked through `AdapterCalls` (host_adapter_win.cpp fills
// the real ones), so the answers run on stand-ins in tests and the refdiff. The Rust's OnceLocks in
// is_nvidia_blackwell and nvidia_driver_version are for the Host (gpu-host-5b2): these `_of` forms ask every time.
#pragma once

#include <array>
#include <optional>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_pure.h"

struct ID3D12Device;

namespace larp::gpu::host {

// DXGI_QUERY_VIDEO_MEMORY_INFO: budget, current use, available for reservation, current reservation.
using MemoryInfo = std::array<u64, 4>;
inline constexpr u32 kSegmentLocal = 0;
inline constexpr u32 kSegmentNonLocal = 1;

// Objects are opaque pointers; HRESULTs are i32 (< 0: failed), a failed call taking the thread's error info as the
// windows crate's Error does.
struct AdapterCalls {
  // QueryVideoMemoryInfo(0, group) into `out`.
  i32 (*memory)(void* adapter, u32 group, MemoryInfo* out) = nullptr;
  // GetDesc1 into `out`.
  i32 (*desc)(void* adapter, AdapterInfo* out) = nullptr;
  // CheckInterfaceSupport(IDXGIDevice): the UMD version.
  i32 (*umd_version)(void* adapter, i64* out) = nullptr;
  // std::process::exit (unset: std::exit).
  void (*exit)(i32 code) = nullptr;
  // crate::frame::current (unset: frame::current()).
  u64 (*frame)() = nullptr;
};
// The calls in use (unset entries: the real ones on Windows).
[[nodiscard]] const AdapterCalls& adapter_calls() noexcept;
// Sets the calls (tests, refdiff); set entries replace the real ones.
void set_adapter_calls(const AdapterCalls& calls) noexcept;
// The real calls (host_adapter_win.cpp).
[[nodiscard]] AdapterCalls real_adapter_calls() noexcept;

// ---- the device's required capabilities (logs through DeviceCalls::log) ----

// D3D12_OPTIONS5.RaytracingTier (none: the query failed).
[[nodiscard]] std::optional<i32> raytracing_tier(ID3D12Device* device);
// Stops the run (AdapterCalls::exit, EXIT_UNSUPPORTED_GPU) on a device missing SV_Barycentrics or SM 6.6 mesh
// shaders; warns where either cannot be read.
void require_shader_caps(ID3D12Device* device, bool wine);
// Stops the run on a device with no ray tracing unless `allow_without` (LARP_ALLOW_NO_RT); warns at tier 1.0, where
// the tier cannot be read and where it runs anyway.
void require_ray_queries(ID3D12Device* device, bool wine, bool allow_without);

// ---- the adapter's answers (Host's, on `adapter`) ----

// Budget and use of the card's own memory, then of the PC's shared with it; a budget moved by 256 MB or more since
// the last look (process-wide, as the Rust's static) is said, with log_video_memory.
[[nodiscard]] std::optional<std::array<u64, 4>> video_memory(void* adapter);
// Both memory groups: budget, use, available for reservation, reserved.
[[nodiscard]] std::optional<std::array<MemoryInfo, 2>> video_memory_groups(void* adapter);
// Says video_memory_groups with `when`.
void log_video_memory(void* adapter, std::string_view when);
// DedicatedVideoMemory, or 0.
[[nodiscard]] u64 adapter_memory(void* adapter);
[[nodiscard]] bool is_amd(void* adapter);
[[nodiscard]] bool is_discrete_nvidia(void* adapter);
// Host::is_nvidia_blackwell's answer (asked each time).
[[nodiscard]] bool is_nvidia_blackwell_of(void* adapter, bool wine);
// Host::nvidia_driver_version's answer (asked each time).
[[nodiscard]] std::optional<u32> nvidia_driver_version_of(void* adapter, bool wine);

}  // namespace larp::gpu::host
