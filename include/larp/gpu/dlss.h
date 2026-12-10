// NVIDIA DLSS or AMD FSR in place of the title's FidelityFX upscaler (port
// of larp-gpu dlss.rs, in part): which upscaler answers and at what render
// size, taken at the title's frame reset; the settings menu's line; NGX's
// result names; the preset and jitter variables; and the jitter, phase-count
// and memory queries a DLSS context answers as FSR does.
//
// On by default; LARP_UPSCALER=off (or 0) leaves the title as it is. Which
// upscaler answers (the title's own, DLSS, FSR or DittoSR), and at what part
// of the output size the title renders, is asked for at any time
// (ask_upscaler, ask_scale: the layer's settings) and taken up where the
// title takes up its own settings: at its start and at its frame reset
// (resetting), which makes the render-size targets, the upscaler and its
// context again. A change asks the title for the reset by raising its own
// request on its render thread as it begins a frame (render_frame_begins).
//
// NGX is called by function pointer from the driver's core library
// (_nvngx.dll), not linked: nothing of NVIDIA's is part of this program. Its
// parameter maps are a C++ interface, called through its table of virtual
// functions, whose layout is checked at start (Layout, detail::probe).
//
// On a DLSS context the jitter queries are answered as FSR answers them, and
// a dispatch is a DLSS evaluation recorded into the title's host list where
// the dispatch stands; on an FSR context both are AMD's runtime's (through
// DlssHooks, fsr being its own module). What lives in modules not ported
// (fsr, the host list and its resources, card zones, sharpening, frame
// generation, slotfree) comes through DlssHooks. The diagnostics report is
// not ported.
#pragma once

#include <array>
#include <atomic>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "larp/core/base.h"

struct ID3D12Resource;
struct ID3D12GraphicsCommandList;

namespace larp::gpu::list {
struct HostList;
}
namespace larp::gpu::draw {
struct State;
}

namespace larp::gpu::dlss {

// The upscalers: the title's own (TAA2), DLSS, FSR, DittoSR.
inline constexpr u32 kOwn = 0;
inline constexpr u32 kDlss = 1;
inline constexpr u32 kFsr = 2;
inline constexpr u32 kDitto = 3;

// Both sides of the title's render size are multiples of this.
inline constexpr i32 kGrid = 16;

// FidelityFX API results (ffx_api.h).
inline constexpr u32 kFfxOk = 0;
inline constexpr u32 kFfxError = 1;
inline constexpr u32 kFfxUnknownDesctype = 2;
inline constexpr u32 kFfxParameter = 6;

// NVSDK_NGX_DLSS_Hint_Render_Preset_M: the preset requested by default.
inline constexpr u32 kPresetM = 13;

// What the frame generation is told of a DLSS dispatch (dlssfg::Dispatched).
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

// A dispatch's body, run with the host list recording the title's list and
// its draw state.
using ListBody = void (*)(const list::HostList* host_list, draw::State& state, void* context);

struct DlssHooks {
  // fsr::ready(library) / fsr::version(library), library 0 AMD, 1 DittoSR.
  bool (*fsr_ready)(u8 library) = nullptr;
  std::optional<std::string> (*fsr_version)(u8 library) = nullptr;
  // fsr::create(library, desc): the runtime's context and its result.
  std::pair<std::shared_ptr<void>, u32> (*fsr_create)(u8 library, const u8* desc) = nullptr;
  // fsr::query(context, desc): none where the runtime does not answer.
  std::optional<u32> (*fsr_query)(const void* fsr, u8* desc) = nullptr;
  // fsr::dispatch(context, ctx_flags, desc, title_list).
  u32 (*fsr_dispatch)(const void* fsr, u32 ctx_flags, const u8* desc, void* title_list) = nullptr;
  // slotfree::frame_reset.
  void (*slotfree_frame_reset)() = nullptr;
  // list::with_state(title_list, body): runs `body` with the host list
  // recording the title's list; whether it ran.
  bool (*with_state)(void* title_list, ListBody body, void* context) = nullptr;
  // dlss::input_resource / output_resource (resource, texture and list's
  // parts): the host texture of a title resource (null: none).
  ID3D12Resource* (*input_resource)(const list::HostList* host_list, void* resource) = nullptr;
  ID3D12Resource* (*output_resource)(const list::HostList* host_list, void* resource) = nullptr;
  // HostList::list (borrowed).
  ID3D12GraphicsCommandList* (*host_list_commands)(const list::HostList* host_list) = nullptr;
  // HostList::hold: the list keeps `held` until it has run.
  void (*host_list_hold)(const list::HostList* host_list, std::shared_ptr<void> held) = nullptr;
  // cardzones::own(list, what).
  void (*cardzones_own)(const list::HostList* host_list, const char* what) = nullptr;
  // Host::log_video_memory(when).
  void (*log_video_memory)(const char* when) = nullptr;
  // sharpen::record(list, state, output, hdr).
  void (*sharpen_record)(const list::HostList* host_list, draw::State& state, ID3D12Resource* output,
                         bool hdr) = nullptr;
  // dlssfg::dispatched(list, title_list, what).
  void (*dlssfg_dispatched)(const list::HostList* host_list, void* title_list, const Dispatched& what) = nullptr;
};
void set_dlss_hooks(const DlssHooks& hooks) noexcept;

// The title's upscaler is answered by DLSS or FSR where the host has one;
// LARP_UPSCALER=off (or 0) leaves the title's own, unhooked. Read once.
[[nodiscard]] bool wanted();

// Asks for an upscaler (kOwn, kDlss, kFsr, kDitto); none or any other number:
// the default (DLSS where it is ready, else FSR, else the title's own). From
// any thread, taken at the title's frame reset.
void ask_upscaler(std::optional<u32> which) noexcept;
// `upscaler` (kDlss, kFsr or kDitto) cannot answer in this run: why, for
// status.
void missing(u32 upscaler, std::string_view why);
// Asks for a render size of `scale` of the output size; taken at the title's
// frame reset.
void ask_scale(f64 scale) noexcept;
// The title's frame reset is hooked and its request is the byte at `request`.
void reset_hooked(usize request) noexcept;
// The begin of the render thread's frames is hooked.
void render_thread_hooked() noexcept;
// Neither DLSS nor FSR can answer in this run: why, for status.
void not_used(std::string_view why);
// What is asked for is taken while the title runs.
[[nodiscard]] bool live();
// For the settings menu: how the upscaler stands against what was asked for;
// empty with nothing to say.
[[nodiscard]] std::string status();
// The title's render thread begins a frame: while what is asked is not what
// the title was answered with, its request for the frame reset is raised.
void render_frame_begins() noexcept;
// The upscaler that answers as the title was last told, or as asked before
// it was told anything.
[[nodiscard]] u32 upscaler();
// DLSS or FSR answers.
[[nodiscard]] bool on();
// The title's frame reset is about to set its output and render size: what is
// asked is taken from here on.
void resetting();
// DLSS or FSR answers in place of the title's own upscaler (for the detour of
// its pick).
[[nodiscard]] bool answers();
// The render size DLSS or FSR answers for an output of `width` x `height`:
// each side the scale taken of the output's, to the nearest line of the
// title's grid that is not past the output's.
[[nodiscard]] std::pair<i32, i32> render_size(i32 width, i32 height);
// The title's mode pick went through the detour.
void mode_picked(u32 picked, u32 answered);

// NVSDK_NGX_SUCCEED.
[[nodiscard]] constexpr bool succeeded(u32 result) noexcept { return (result & 0xFFF0'0000u) != 0xBAD0'0000u; }

// What NGX's header says of a failure.
struct ResultName {
  std::string_view name;
  std::string_view meaning;
  friend bool operator==(const ResultName&, const ResultName&) = default;
};
// The name and meaning NGX's header gives a failure (none: a success, or a
// failure the header has no name for).
[[nodiscard]] std::optional<ResultName> result_name(u32 result) noexcept;
// A result code as a message shows it: "0xbad00005 (InvalidParameter: ...)".
[[nodiscard]] std::string result_text(u32 result);
// A feature's FeatureInitResult as a message shows it.
[[nodiscard]] std::string init_result_text(std::optional<i32> init_result);

// The DLSS model folder: LARP_DLSS_PATH (not blank), else `dlss` beside the
// executable where it is a folder.
[[nodiscard]] std::optional<std::string> model_folder();

// ffxQuery answered on a DLSS context (no runtime of its own): the jitter
// phase count and offset as FSR gives them, and no GPU memory. `desc`: the
// title's description, its header first.
[[nodiscard]] u32 answer_query(u8* desc);

// ---- NGX (nvsdk_ngx.h; __cdecl, the Win64 convention) ----

// NVSDK_NGX_Parameter: a C++ object, its virtual function table first.
struct Params {
  const usize* vtable;
};
using GetParams = u32 (*)(Params** out);
using DestroyParams = u32 (*)(Params* params);
using CreateFeature = u32 (*)(void* list, i32 feature, Params* params, void** handle);
using EvaluateFeature = u32 (*)(void* list, const void* handle, const Params* params, const void* progress);
using ReleaseFeature = u32 (*)(void* handle);

// Where each Set and Get overload of NVSDK_NGX_Parameter is in its table.
// Declared: Set for u64, f32, f64, u32, i32, D3D11, D3D12, pointer, the same
// eight Get, then Reset. MSVC places the overloads of one name in reverse
// order of declaration; which layout the core has is found at start.
struct Layout {
  usize set_u32, set_i32, set_f32, set_d3d12, set_pointer, get_u32, get_i32, get_f32;
  std::string_view name;
};
inline constexpr std::array<Layout, 2> kLayouts = {{
    {4, 3, 6, 1, 0, 12, 11, 14, "overloads in reverse order"},
    {3, 4, 1, 6, 7, 11, 12, 9, "overloads in declared order"},
}};

// A parameter map of NGX's and the layout of its table.
struct Map {
  Params* params;
  Layout layout;
  void set_u32(const char* name, u32 value) const;
  void set_i32(const char* name, i32 value) const;
  void set_f32(const char* name, f32 value) const;
  void set_resource(const char* name, void* value) const;
  // A pointer the feature reads at its evaluation: valid until then.
  void set_pointer(const char* name, const void* value) const;
  // A Get overload into eight bytes (wider than any of the kinds read).
  [[nodiscard]] std::optional<u64> get(usize index, const char* name) const;
  [[nodiscard]] std::optional<i32> get_i32(const char* name) const;
  [[nodiscard]] std::optional<u32> get_u32(const char* name) const;
};

// The core's functions and what init gave.
struct Ngx {
  GetParams capability = nullptr;
  GetParams allocate = nullptr;
  DestroyParams destroy = nullptr;
  CreateFeature create = nullptr;
  EvaluateFeature evaluate = nullptr;
  ReleaseFeature release = nullptr;
  Layout layout = kLayouts[0];
  u32 preset = kPresetM;
  bool negate_jitter = false;
};
// NGX, once prepare made it ready.
[[nodiscard]] const Ngx* ngx() noexcept;
// NGX's calls are not thread-safe: every one goes under this.
[[nodiscard]] std::unique_lock<std::mutex> lock();

// Makes NGX ready on the host device (present hooks' host_device), before
// the title runs: loads the core, initialises it with a project identifier,
// asks whether DLSS is there and checks the parameter maps' layout. The line
// to print, or why DLSS is not used.
[[nodiscard]] std::expected<std::string, std::string> prepare();

// What the card's time in the feature's making and evaluation goes under.
inline constexpr const char* kCardUpscaling = "layer: DLSS upscaling";
// cardzones::AFTER_UPSCALER.
inline constexpr const char* kAfterUpscaler = "the title's work behind its upscaler dispatch";

// The FidelityFX entry points the title's imports are given
// (amd_fidelityfx_loader_xbox.dll): a context of ours, for the upscaler taken
// when the title makes it.
u32 create_context(void** context, const u8* desc, const void* alloc);
u32 destroy_context(void** context, const void* alloc);
u32 query(void** context, u8* desc);
u32 dispatch(void** context, const u8* desc);

namespace detail {

[[nodiscard]] bool wanted_for(std::optional<std::string_view> value);
// LARP_DLSS_PRESET's value as NGX's preset number: A..O are 1..15, a number
// 0..15 as it is; unset or blank is M; anything else is the trimmed value,
// refused.
struct PresetRefused {
  std::string value;
};
[[nodiscard]] std::optional<u32> parse_preset(std::optional<std::string_view> value, PresetRefused* refused);
[[nodiscard]] std::string preset_name(u32 preset);
// LARP_DLSS_JITTER=negate.
[[nodiscard]] bool parse_negate_jitter(std::optional<std::string_view> value);
// The folder a variable names: none where it is unset, empty or blank.
[[nodiscard]] std::optional<std::string> folder_of(std::optional<std::string> value);
// FSR's Halton number.
[[nodiscard]] f32 halton(i32 index, i32 base) noexcept;
// The perf-quality value for a render-to-output ratio.
[[nodiscard]] i32 perf_quality(f32 ratio) noexcept;
// Only the dispatch following a successful evaluation can reproject from a
// feature's history: the title's motion vectors span one frame.
class History {
 public:
  // Called under the NGX lock, together with the evaluation.
  [[nodiscard]] bool needs_reset(u64 dispatch, bool title_reset) const noexcept {
    return title_reset || next_.load(std::memory_order_relaxed) != dispatch;
  }
  // The feature has a history that `dispatch` does not follow.
  [[nodiscard]] bool skipped(u64 dispatch) const noexcept {
    const u64 next = next_.load(std::memory_order_relaxed);
    return next != 0 && next != dispatch;
  }
  void evaluated(u64 dispatch, u32 result) noexcept {
    next_.store(succeeded(result) ? dispatch + 1 : 0, std::memory_order_relaxed);
  }

 private:
  // Context dispatches start at one; zero: no history.
  std::atomic<u64> next_{0};
};
// Which layout the core's parameter maps have: an integer and a float set
// and read back on a map of its own.
[[nodiscard]] std::optional<Layout> probe(GetParams allocate, DestroyParams destroy);
// NGX as prepare leaves it (tests: a fake core); none forgets it.
void install_ngx(std::optional<Ngx> ngx);
struct Counts {
  u64 created = 0, released = 0, forced = 0, evaluated = 0, failed = 0, resets = 0, skipped = 0, no_exposure = 0;
};
[[nodiscard]] Counts counts() noexcept;
// Queries answered: phase count, jitter offset, memory, unknown.
[[nodiscard]] std::array<u64, 4> queries() noexcept;
// Forgets what was asked and taken (tests).
void reset_for_test() noexcept;

}  // namespace detail

}  // namespace larp::gpu::dlss
