// Sharpening of the upscaled picture, one strength for whichever upscaler
// answers the title's (port of larp-gpu sharpen.rs): FSR sharpens with its
// own RCAS, given the strength in its dispatch (fsr); DLSS has no sharpening
// of its own, so an NVIDIA Image Scaling pass of ours in its sharpen-only
// mode runs on DLSS's output, in the title's list where the dispatch stands.
// With the title's own upscaler nothing is sharpened. Off by default, as on
// the console.
//
// The pass (record): NVIDIA's sources (Image Scaling SDK 1.0.3, MIT:
// src/gpu/nis/LICENSE.txt), unchanged, NVSharpen with the options NVIDIA's
// NISOptimizer gives sharpening alone on its own cards, compiled by
// D3DCompile at the first pass (cs_5_1). NIS reads one texture and writes
// another; DLSS wrote the title's output, so the output's first subresource
// is copied into a texture of ours (made for its size and format, again when
// they change) and NIS writes from that back into the output. The output
// stands in the unordered access layout the title hands it in; it is taken
// to the copy's layout and back around the copy. Our texture rests in the
// common layout. Root signature, pipeline and the shader-visible heap of the
// two views are ours; the title's next draw or dispatch sets its own again
// (draw::State::after_foreign).
//
// The mode follows the context's FFX_HDR: NIS's linear HDR mode (no clamp)
// with it, the SDR mode (clamped to [0, 1]) without.
//
// A failure (the compiler, the host's objects, a format the host cannot
// sample or store) is said once and gives the pass up for the run: the
// picture stays as DLSS made it.
//
// The host device and compiler, and shows::wrote, come through
// present::PresentHooks; the host list's parts, cardzones and dlss's
// upscaler through SharpenHooks, until host.rs, cardzones.rs and dlss.rs
// are ported. Not ported: the diagnostics build's report line and op note.
#pragma once

#include <array>
#include <string>

#include "larp/core/base.h"
#include "larp/gpu/list.h"

struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace larp::gpu::draw {
struct State;
}

namespace larp::gpu::sharpen {

// Asks for a strength, 0 (off) to 1 (a value that is no number: 0); taken at
// the next dispatch.
void ask(f64 strength) noexcept;
// The strength asked for, 0 (off) to 1.
[[nodiscard]] f32 strength() noexcept;

// NISOptimizer (NIS_Config.h) for sharpening alone on NVIDIA's cards: 32 by
// 32 pixels to a group of 128 threads.
inline constexpr u32 kBlock = 32;
inline constexpr u32 kThreads = 128;
// Views in our heap, used as a ring: a pass writes two, which last until its
// list has run.
inline constexpr u32 kViews = 64;

// dlss.rs's upscaler numbers.
inline constexpr u32 kDlss = 1;
inline constexpr u32 kFsr = 2;

// NISConfig (NIS_Config.h), the shader's constants in their order.
struct Config {
  f32 detect_ratio = 0;
  f32 detect_thres = 0;
  f32 min_contrast_ratio = 0;
  f32 ratio_norm = 0;
  f32 contrast_boost = 0;
  f32 eps = 0;
  f32 sharp_start_y = 0;
  f32 sharp_scale_y = 0;
  f32 sharp_strength_min = 0;
  f32 sharp_strength_scale = 0;
  f32 sharp_limit_min = 0;
  f32 sharp_limit_scale = 0;
  std::array<f32, 2> scale{};
  std::array<f32, 2> dst_norm{};
  std::array<f32, 2> src_norm{};
  std::array<u32, 4> input_viewport{};
  std::array<u32, 4> output_viewport{};
  std::array<f32, 2> reserved{};
};
// The constants' 32-bit values.
inline constexpr u32 kConstants = sizeof(Config) / 4;
static_assert(kConstants == 28);

struct SharpenHooks {
  // HostList::list (borrowed).
  ID3D12GraphicsCommandList* (*host_list_commands)(const list::HostList* host_list) = nullptr;
  // HostList::keep: the list holds `object` until it has run.
  void (*host_list_keep)(const list::HostList* host_list, ID3D12Resource* object) = nullptr;
  // cardzones::own(list, what).
  void (*cardzones_own)(const list::HostList* host_list, const char* what) = nullptr;
  // dlss::upscaler: the upscaler that answers the title's (kDlss, kFsr, or
  // another; null: 0).
  u32 (*dlss_upscaler)() = nullptr;
};
void set_sharpen_hooks(const SharpenHooks& hooks) noexcept;

// A DLSS evaluation was recorded into `host_list` (dlss's dispatch), writing
// `output` (the host texture of the title's output, borrowed) in linear HDR
// (`hdr`, the context's FFX_HDR) or not: where a strength is asked, the pass
// is recorded behind it, and the title's state is set again by its next draw
// or dispatch (`state`).
void record(const list::HostList* host_list, draw::State& state, ID3D12Resource* output, bool hdr);

// For the settings menu: which sharpener runs, or why none.
[[nodiscard]] std::string status();

namespace detail {

// NVSharpenUpdateConfig (NIS_Config.h) for the whole of a `width` x `height`
// texture, sharpness `sharpness`, linear HDR (`hdr`) or SDR.
[[nodiscard]] Config config(f32 sharpness, u32 width, u32 height, bool hdr) noexcept;
// The shader's source: NIS's options ahead of its main file, its header in
// the place the main file includes it.
[[nodiscard]] std::string source(bool hdr);
// Why the pass was given up for the run (empty: it was not).
[[nodiscard]] std::string given_up();

}  // namespace detail

}  // namespace larp::gpu::sharpen
