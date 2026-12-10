// host.rs's pure helpers (port of larp-gpu host.rs at 06c7b857): the
// registering and retire-gate counters' fields, the clock's and the RAM gate's
// arithmetic, the shader-capability and ray-query verdicts and the texts a
// refused run stops with, the adapter's identity for native pipeline blobs,
// the slots of the fetch inside flights, the line's landable front, flagged
// pieces, closed ranges and the merge of released ranges, the swap chain's
// formats and buffers, the oversized frame generation warning, a texture use's
// class and legal states, NVIDIA's driver version, and the fault texts of
// device-removed data.
//
// Whatever host.rs reads from the system (the time, the RAM free, the
// environment, the device's answers) is an input here. gpu-host-2: nothing of
// the running program calls these until the parts of host.rs that do are
// ported.
#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/pipeline_parts.h"

namespace larp::gpu::host {

// ---- the registering word (host.rs 158-183) ----
// Bits 0..40: the token; 40..52: submissions between the submit guard's entry
// and their post-stamp; 52..64: the re-entrant idle retire gate's depth.
inline constexpr u32 REG_SHIFT = 40;
inline constexpr u64 REG_ONE = u64{1} << REG_SHIFT;
inline constexpr u64 REG_TOKEN_MASK = (u64{1} << REG_SHIFT) - 1;
inline constexpr u64 REG_COUNT_MAX = (u64{1} << 12) - 1;
inline constexpr u64 REG_COUNT_MASK = REG_COUNT_MAX << REG_SHIFT;
inline constexpr u32 RETIRE_GATE_SHIFT = 52;
inline constexpr u64 RETIRE_GATE_ONE = u64{1} << RETIRE_GATE_SHIFT;
inline constexpr u64 RETIRE_GATE_MAX = (u64{1} << 12) - 1;
inline constexpr u64 RETIRE_GATE_MASK = RETIRE_GATE_MAX << RETIRE_GATE_SHIFT;
static_assert((REG_TOKEN_MASK & REG_COUNT_MASK) == 0);
static_assert((REG_TOKEN_MASK & RETIRE_GATE_MASK) == 0);
static_assert((REG_COUNT_MASK & RETIRE_GATE_MASK) == 0);
static_assert((REG_TOKEN_MASK | REG_COUNT_MASK | RETIRE_GATE_MASK) == ~u64{0});
[[nodiscard]] constexpr u64 reg_count(u64 raw) noexcept { return (raw & REG_COUNT_MASK) >> REG_SHIFT; }
[[nodiscard]] constexpr u64 retire_gate_count(u64 raw) noexcept { return (raw & RETIRE_GATE_MASK) >> RETIRE_GATE_SHIFT; }

// ---- the clock and the RAM gate (host.rs 1143-1205) ----
// `long_ago` at the moment `now` (host.rs's `moment()`: the frame count above
// bit 32, tenths of a second below): `moment` is at least `frames` frames and
// `ms` milliseconds before it.
[[nodiscard]] bool long_ago_at(u64 now, u64 moment, u64 ms, u64 frames) noexcept;
// The idle timeout of system-RAM caches with `avail_phys` bytes of RAM free:
// 2,000 ms under 2 GiB, 5,000 under 4 GiB, else (or unknown) 10,000.
[[nodiscard]] u64 ram_idle_ms(std::optional<u64> avail_phys) noexcept;
// `LARP_HOST_RAM_FLOOR_MB`'s value (UTF-8; none where it is unset or not
// Unicode): the megabyte count it parses to as Rust's `trim().parse::<u64>()`
// does, default 768, at most 2^26.
[[nodiscard]] u64 host_ram_floor_from(std::optional<std::string_view> value) noexcept;
// Whether new host copies may be made with `avail` bytes of RAM free: always
// with the floor off (0) or RAM unknown.
[[nodiscard]] bool host_ram_ok_for(std::optional<u64> avail, u64 floor_mb) noexcept;

// ---- shader capabilities and ray queries (host.rs 2598-2913) ----
struct RequiredShaderCaps {
  enum Kind : u8 { Supported, Unknown, Refused } kind = Supported;
  // Unknown: which could not be read; Refused: which are missing.
  bool barycentrics = false;
  bool mesh_shaders = false;
  friend constexpr bool operator==(const RequiredShaderCaps&, const RequiredShaderCaps&) = default;
};
// The verdict for the SV_Barycentrics and SM 6.6 mesh shader probes (none: the
// query failed): any confirmed absence refuses.
[[nodiscard]] RequiredShaderCaps required_shader_caps(std::optional<bool> barycentrics,
                                                      std::optional<bool> mesh_shaders) noexcept;
[[nodiscard]] std::string_view shader_cap_names(bool barycentrics, bool mesh_shaders) noexcept;
[[nodiscard]] std::string shader_caps_refusal(bool missing_barycentrics, bool missing_mesh_shaders, bool wine);

enum class RayQueries : u8 { Supported, Partial, Unknown, AllowedWithout, Refused };
// The verdict for ray-tracing tier `tier` (11 for 1.1; none: the query
// failed), given `LARP_ALLOW_NO_RT`.
[[nodiscard]] RayQueries ray_queries(std::optional<i32> tier, bool allow_without) noexcept;
// A tier as it is written, `1.1` for 11.
[[nodiscard]] std::string tier_text(i32 tier);
inline constexpr std::string_view SUPPORTED_GPUS =
    "https://github.com/larpcity/larp/blob/main/docs/troubleshooting-and-crashes.md";
[[nodiscard]] std::string ray_queries_refusal(i32 tier, bool wine);
[[nodiscard]] std::string ray_queries_partial(bool wine);
// The exit code of a run on an unsupported GPU.
inline constexpr i32 EXIT_UNSUPPORTED_GPU = 78;

// ---- the adapter's identity (host.rs 2984-3022) ----
// What of `DXGI_ADAPTER_DESC1` the identity reads.
struct AdapterDesc {
  std::array<u16, 128> description{};
  u32 vendor = 0;
  u32 device = 0;
  u32 subsys = 0;
  u32 revision = 0;
  u32 flags = 0;
};
// The adapter's name for its identity: the display path through its first
// terminator where there is one past its start, else "desc:" + the
// description, terminated; and whether the description was used.
[[nodiscard]] std::pair<std::vector<u16>, bool> adapter_identity_name(const AdapterDesc& desc,
                                                                      std::optional<std::span<const u16>> display_path);
// None for a software or remote adapter, a zero vendor, device or driver, or a
// name with no terminator past its start; else the hash of the PCI ids and the
// name (ASCII letters lowercased).
[[nodiscard]] std::optional<pipeline::blobs::WindowsIdentity> adapter_identity(const AdapterDesc& desc, std::span<const u16> name,
                                                              u64 driver, bool pix);

// ---- the fetch inside flights (host.rs 4587-4630) ----
inline constexpr u64 INFLIGHT_FETCH_BYTES = u64{64} << 20;
inline constexpr u64 INFLIGHT_SLOT = (u64{64} << 10) + 16;
inline constexpr u32 INFLIGHT_NONE = 0xffff'ffffu;
// One slot per 64 KiB of `bytes`, rounded down to a power of two in [1, 2^15].
[[nodiscard]] u32 inflight_slots(u64 bytes) noexcept;
// Where piece `i` of the card span (its `first` piece, its `skew`) starts in
// its slot.
[[nodiscard]] usize inflight_piece_from(u32 first, u32 skew, u32 i) noexcept;
[[nodiscard]] constexpr bool inflight_gets_slot(u32 k, u32 floor, u32 slots) noexcept { return k - floor < slots; }

// ---- the line (host.rs 5247-5308) ----
// A thing of the line: a flight's (host queue 0 or 1, fence value), or none.
using LineThing = std::optional<std::pair<usize, u64>>;
// How many of the line's things from the front can be landed at fence values
// `completed` (a queue is 0 or 1).
[[nodiscard]] usize landable(std::span<const LineThing> line, std::array<u64, 2> completed) noexcept;
// The (copy, piece) pairs flagged under any range.
[[nodiscard]] std::set<std::pair<usize, u32>> flagged_pieces(std::span<const std::tuple<usize, u32, bool>> flags);
inline constexpr usize LATE_MOST = 256;
// A flight's closed ranges of one host copy and the copy (`from`, by
// identity) the bytes came from.
struct ClosedRanges {
  usize from = 0;
  std::span<const std::pair<usize, usize>> ranges;
};
// What the closed ranges add to the line: (from, address, end) in order.
[[nodiscard]] std::vector<std::tuple<usize, usize, usize>> closed_in_line(std::span<const ClosedRanges> closed);
// Ranges borrowed until one must be added (Rust's `Cow<[(usize, usize)]>`).
class ReleaseRanges {
 public:
  explicit ReleaseRanges(std::span<const std::pair<usize, usize>> borrowed) : view_(borrowed) {}
  [[nodiscard]] std::span<const std::pair<usize, usize>> view() const noexcept {
    return owned_ ? std::span<const std::pair<usize, usize>>(*owned_) : view_;
  }
  [[nodiscard]] bool is_owned() const noexcept { return owned_.has_value(); }
  std::vector<std::pair<usize, usize>>& to_mut() {
    if (!owned_) owned_.emplace(view_.begin(), view_.end());
    return *owned_;
  }

 private:
  std::span<const std::pair<usize, usize>> view_;
  std::optional<std::vector<std::pair<usize, usize>>> owned_;
};
// Adds the ranges not already in `into` (taking its copy only then), handing
// each one already there to `duplicate` in input order.
template <class F>
void merge_release_ranges(ReleaseRanges& into, std::span<const std::pair<usize, usize>> ranges, F&& duplicate) {
  for (const auto& range : ranges) {
    const auto v = into.view();
    if (std::find(v.begin(), v.end(), range) != v.end()) {
      duplicate(range);
    } else {
      into.to_mut().push_back(range);
    }
  }
}

// ---- the swap chain (host.rs 14398-14468) ----
// The swap chain format a presented texture of DXGI format `format` is copied
// into: its own family's.
[[nodiscard]] std::optional<i32> swap_format(i32 format) noexcept;
inline constexpr u32 BUFFERS = 2;
// The swap chain's back buffers: Streamline frame generation's count where it
// is ready, else BUFFERS.
[[nodiscard]] constexpr u32 buffers(bool slfg_ready, u32 slfg_buffers) noexcept {
  return slfg_ready ? slfg_buffers : BUFFERS;
}
// Each axis's scale (at most 1) and the share of the picture's pixels beyond
// what the window shows, if an `output`-sized picture is scaled down into a
// `client`-sized window along either axis.
struct Downscale {
  f64 kept_width = 0;
  f64 kept_height = 0;
  f64 surplus = 0;
};
[[nodiscard]] std::optional<Downscale> downscaled(std::pair<u32, u32> output, std::pair<u32, u32> client) noexcept;
[[nodiscard]] std::optional<std::string> oversized_generation_warning(std::pair<u32, u32> output,
                                                                      std::pair<u32, u32> client);

// ---- texture uses (host.rs 3572, 17507-17532) ----
inline constexpr u32 WRITE_STATES =
    0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2'0000 | 0x8'0000 | 0x40'0000 | 0x80'0000;
inline constexpr u32 TEXTURE_READ = 0x20 | 0x40 | 0x80;
[[nodiscard]] constexpr u32 use_class(u32 state) noexcept { return (state & WRITE_STATES) != 0 ? state : TEXTURE_READ; }
// `state` without the bits the host texture's flags forbid.
[[nodiscard]] u32 legal_for(u32 flags, u32 state) noexcept;

// ---- vendors and faults (host.rs 17631, 18134-18182, 18780) ----
// NVIDIA's public driver version (61664 for 616.64) of a UMD version.
[[nodiscard]] constexpr u32 nvidia_driver_version_from_umd(u64 umd) noexcept {
  const u32 build = static_cast<u32>((umd >> 16) & 0xffff);
  const u32 revision = static_cast<u32>(umd & 0xffff);
  return (build % 10) * 10'000 + revision;
}
// A fault address cut to 48 bits (bit 47 set, nothing above), sign-extended.
[[nodiscard]] constexpr std::optional<u64> sign_extended_fault(u64 va) noexcept {
  if ((va >> 47) == 1) return va | 0xffff'0000'0000'0000ull;
  return std::nullopt;
}
// Where fault address `va` lies against the range `(start, bytes)`.
[[nodiscard]] std::string fault_in(u64 va, std::pair<u64, u64> range);
// The commands between the barriers around command `done` of `history`
// (D3D12_AUTO_BREADCRUMB_OP values; `done` at most its length), with the
// markers (`at`, text) before them.
[[nodiscard]] std::string in_flight(std::span<const i32> history, std::span<const std::pair<u32, std::string>> markers,
                                    usize done);
[[nodiscard]] bool is_nvidia_blackwell_description(std::string_view description);

}  // namespace larp::gpu::host
