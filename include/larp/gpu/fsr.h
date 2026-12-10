// AMD FSR in place of the title's FidelityFX upscaler (port of larp-gpu
// fsr.rs): the second answer of dlss, whose four entry points pass a context
// made for FSR here. The title's descriptions are FidelityFX's public API,
// the same structures AMD's PC runtime takes (ffx), so FSR is the title's own
// calls passed on with what names the console replaced by the host's: the
// backend description, the command list and the resources.
//
// The runtime picks the newest upscaler the card has (FSR 4 on the AMD cards
// that have it, else FSR 3.1); version says which. The third answer of dlss,
// DittoSR, is the same path on its own runtime (ffx::Library::Ditto): a
// context remembers the runtime that made it, and its queries and dispatches
// go to that one.
//
// AMD's documents ask that every input be readable by a compute shader when
// the dispatch is recorded, and the output writable. A title texture's host
// texture is in the layout the title's barriers leave it in: the state the
// title states in the description. So each resource is stated as the title
// states it where that holds the read or unordered access the runtime needs;
// one stated without (the title's reactive and transparency masks) is moved
// for the dispatch and back by a transition of the title's kind
// (barriers::title_transition).
//
// What lives in modules not ported yet (list::with_state, resource's
// host_side, dlss's host resources, dlssfg's note of the dispatch,
// cardzones, the host list's command list and hold, the host's video memory
// line, sharpen's strength) comes through FsrHooks. Not ported: the tracy
// zones and the diagnostics build's report line.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "larp/core/base.h"
#include "larp/gpu/ffx.h"
#include "larp/gpu/list.h"

struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace larp::gpu::draw {
struct State;
}

namespace larp::gpu::fsr {

// ffxApiMessage.
using Message = void(__cdecl*)(u32 kind, const wchar_t* text);

// ffxCreateContextDescUpscale.
struct CreateUpscale {
  ffx::Header header;
  u32 flags = 0;
  std::array<u32, 2> max_render{};
  std::array<u32, 2> max_upscale{};
  Message message = nullptr;
};

// ffxCreateContextDescUpscaleVersion: the version of the headers the
// descriptions' layout is from.
struct UpscaleVersion {
  ffx::Header header;
  u32 version = 0;
};

// ffxDispatchDescUpscale (its booleans as bytes, as the title writes them).
struct DispatchUpscale {
  ffx::Header header;
  void* command_list = nullptr;
  // Colour, depth, motion vectors, exposure, reactive, transparency and
  // composition, output.
  std::array<ffx::Resource, 7> resources{};
  std::array<f32, 2> jitter{};
  std::array<f32, 2> vectors_scale{};
  std::array<u32, 2> render{};
  std::array<u32, 2> upscale{};
  u8 sharpen = 0;
  f32 sharpness = 0;
  f32 frame_ms = 0;
  f32 pre_exposure = 0;
  u8 reset = 0;
  std::array<f32, 2> planes{};
  f32 fov = 0;
  f32 meters = 0;
  u32 flags = 0;
};

static_assert(sizeof(CreateUpscale) == 0x30);
static_assert(offsetof(DispatchUpscale, jitter) == 0x168);
static_assert(offsetof(DispatchUpscale, sharpness) == 0x18C);
static_assert(offsetof(DispatchUpscale, reset) == 0x198);
static_assert(sizeof(DispatchUpscale) == 0x1B0);

inline constexpr usize kOutput = 6;
// The inputs the dispatch cannot do without: colour, depth, motion vectors.
inline constexpr std::array<usize, 3> kRequired = {0, 1, 2};

// FFX_UPSCALE_ENABLE_* create flags the frame generation is told.
inline constexpr u32 kDisplayResolutionMv = 1u << 1;
inline constexpr u32 kMvJittered = 1u << 2;
inline constexpr u32 kDepthInverted = 1u << 3;
// FSR's optional automatic exposure adjustment.
inline constexpr u32 kAutoExposure = 1u << 5;

// Makes a runtime ready (ffx::prepare) and checks that it offers an upscaler
// on the host device: the line to print, or why it is not used. Asked once
// per runtime.
[[nodiscard]] std::expected<std::string, std::string> prepare(ffx::Library library);
// The runtime can answer: prepare found it and an upscaler.
[[nodiscard]] bool ready(ffx::Library library);
// The version that answers: the one the last context made runs, else the
// newest the runtime offers (the one it picks).
[[nodiscard]] std::optional<std::string> version(ffx::Library library);

// The runtime's context: destroyed when the last share goes (the title's
// context's, and each host list's that recorded a dispatch of it).
struct Runtime;

// The FSR side of a context the title made: the runtime's, if it made one.
struct Context {
  std::shared_ptr<Runtime> runtime;
};

// The title's ffxCreateContextDescUpscale (`desc`) made on the PC runtime:
// its flags and sizes, its version description, the host device's backend
// in place of its console's, and a message callback of ours. Returns the
// context and the runtime's result; a refused context has no runtime, and
// its dispatches record nothing.
[[nodiscard]] std::pair<Context, u32> create(ffx::Library library, const u8* desc);

// ffxQuery on an FSR context: the jitter phase count, jitter offset and
// memory queries passed to the runtime on its context, with no chain. None:
// not passed (no runtime context, or another query), for dlss to answer.
[[nodiscard]] std::optional<u32> query(const Context& ctx, u8* desc);

// What the card's time in a dispatch of `library`'s upscaler goes under
// (cardzones).
[[nodiscard]] const char* card_name(ffx::Library library) noexcept;

// What dlssfg is told of an upscaler dispatch (dlssfg::Dispatched): the
// frame's depth, motion vectors and camera.
struct Dispatched {
  void* depth = nullptr;
  void* vectors = nullptr;
  std::array<u32, 2> render{};
  std::array<u32, 2> upscale{};
  std::array<f32, 2> vectors_scale{};
  std::array<f32, 2> jitter{};
  bool reset = false;
  std::array<f32, 2> planes{};
  f32 fov = 0;
  bool depth_inverted = false;
  bool vectors_jittered = false;
  bool vectors_at_output = false;
};

// The work under the title's list: run with its host list and draw state.
using ListBody = void (*)(const list::HostList* host_list, draw::State& state, void* context);

struct FsrHooks {
  // list::with_state(title_list, body): runs `body` with the host list
  // recording the title's list and its state; whether it ran.
  bool (*with_state)(void* title_list, ListBody body, void* context) = nullptr;
  // resource::host_side(resource).is_some().
  bool (*host_side)(void* resource) = nullptr;
  // dlss::input_resource / output_resource: the host texture of a title
  // resource for the dispatch (null: none).
  ID3D12Resource* (*input_resource)(const list::HostList* host_list, void* resource) = nullptr;
  ID3D12Resource* (*output_resource)(const list::HostList* host_list, void* resource) = nullptr;
  // HostList::list (borrowed).
  ID3D12GraphicsCommandList* (*host_list_commands)(const list::HostList* host_list) = nullptr;
  // HostList::hold: the list keeps `held` until it has run.
  void (*host_list_hold)(const list::HostList* host_list, std::shared_ptr<void> held) = nullptr;
  // cardzones::own(list, what).
  void (*cardzones_own)(const list::HostList* host_list, const char* what) = nullptr;
  // dlssfg::dispatched(list, title_list, what).
  void (*dlssfg_dispatched)(const list::HostList* host_list, void* title_list, const Dispatched& what) = nullptr;
  // Host::log_video_memory(when).
  void (*log_video_memory)(const char* when) = nullptr;
  // sharpen::strength(): 0 (off) to 1.
  f32 (*sharpen_strength)() = nullptr;
  // barriers::title_transition (null: that function itself).
  void (*title_transition)(const list::HostList* host_list, usize resource, u32 subresource, u32 before,
                           u32 after) = nullptr;
};
void set_fsr_hooks(const FsrHooks& hooks) noexcept;

// The cardzones mark behind the layer's answer to the title's upscaler
// dispatch.
inline constexpr const char* kAfterUpscaler = "the title's work behind its upscaler dispatch";

// ffxDispatch on an FSR context: the title's description (`desc`) recorded by
// the runtime into the title's host list where the dispatch stands, with the
// host list and host resources in place of the title's, and the layer's
// sharpening. `ctx_flags`: the context's create flags.
[[nodiscard]] u32 dispatch(const Context& ctx, u32 ctx_flags, const u8* desc, void* title_list);

namespace detail {

// LARP_FSR_AUTO_EXPOSURE: auto exposure is taken off only by 0, off, false or
// no.
[[nodiscard]] bool parse_without_auto_exposure(std::optional<std::string_view> value);
// LARP_FSR_PRE_EXPOSURE: a positive finite number, else none.
[[nodiscard]] std::optional<f32> parse_pre_exposure(std::optional<std::string_view> value);
// FfxApiResourceState bits as the legacy D3D12 states the runtime's barriers
// give them (ffxGetDX12StateFromResourceState).
[[nodiscard]] u32 legacy_state(u32 state) noexcept;
// The version description in the chain of the title's creation, if it has
// one.
[[nodiscard]] std::optional<u32> title_version(const u8* desc);

// Since the start: contexts made, destroyed, refused; dispatches recorded,
// failed and with nothing recorded.
struct Counts {
  u64 created = 0, destroyed = 0, refused = 0, evaluated = 0, failed = 0, skipped = 0;
};
[[nodiscard]] Counts counts() noexcept;

}  // namespace detail

}  // namespace larp::gpu::fsr
