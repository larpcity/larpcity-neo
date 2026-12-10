// DLSS Frame Generation and Reflex through NVIDIA Streamline (port of
// larp-gpu slfg.rs): the second frame generation backend.
//
// `LARP_FG_BACKEND` picks the backend of DLSS frame generation:
// - `streamline` (or `sl`; opt-in, never the default): Streamline's
//   `sl.interposer.dll` and its plugins (`sl.dlss_g.dll`, `sl.reflex.dll`,
//   `sl.pcl.dll`, `sl.common.dll`, `nvngx_dlssg.dll`) are loaded from a folder
//   (`dir`) when the host device is made; the direct queue is made through
//   Streamline's device proxy and the swap chain through its DXGI factory
//   proxy, so the swap chain is Streamline's and DLSS-G generates and paces
//   the frames itself at each of our presents. Every present is tagged with
//   the copies of the frame's depth and motion vectors that dlssfg takes at
//   the title's upscaler dispatch, and with constants made from the same
//   camera. Reflex's sleep and PCL markers go through Streamline.
// - `ngx` (the default): larp's own path (dlssfg).
//
// `LARP_STREAMLINE_DIR` names the folder; without it the first of
// `<exe>\streamline`, `<exe>\dlss` and `LARP_DLSS_PATH` that holds the
// interposer. `LARP_STREAMLINE_VERIFY=0` skips the signature check of the
// interposer. `LARP_STREAMLINE_LOG=<folder>`: Streamline's own verbose log
// there. `LARP_SL_BUFFERS` (2..8, default 4): back buffers of the swap chain
// while Streamline owns it.
//
// How many frames are generated follows the layer's frame generation setting,
// within what DLSS-G says this card gives (and mfg's unlocker). Anything
// missing leaves the plain present as it was, with a warning.
//
// Without the backend asked for (or `prefer`), nothing here runs: `init` is
// not called, nothing is loaded, and every hook sees it as off.
#pragma once

#include <d3d12.h>
#include <dxgi1_6.h>

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/slfg_abi.h"

namespace larp::gpu::slfg {

// The frame's inputs dlssfg took at the title's upscaler dispatch.
struct Inputs {
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* vectors = nullptr;
  std::array<u32, 2> render{};
  std::array<u32, 2> vectors_size{};
  // ForStreamline::constants(false): `reset` is set here as well where the
  // sizes changed.
  abi::Constants constants;
  // Held until a later present (the copies the tags name).
  std::shared_ptr<void> keep;
};

// What slfg takes from dlssfg and dlss until they are ported.
struct SlfgHooks {
  // dlssfg::asked_count: frames to generate to each the layer's setting asks
  // (0: off).
  u32 (*asked_count)() = nullptr;
  // dlssfg::for_streamline(enabled).
  std::optional<Inputs> (*for_streamline)(bool enabled) = nullptr;
  // dlss::model_folder (none: none).
  std::optional<std::filesystem::path> (*dlss_model_folder)() = nullptr;
};
void set_slfg_hooks(const SlfgHooks& hooks) noexcept;

// Whether DLSS frame generation goes through Streamline.
[[nodiscard]] bool backend_streamline();
// Picks the Streamline backend without LARP_FG_BACKEND (`larp run` with MFG
// Unlocker asked for and Streamline found); before the host device is made.
void prefer() noexcept;
// Frame generation through Streamline can run: device and swap chain are its
// proxies.
[[nodiscard]] bool live() noexcept;
// The device was handed to Streamline for frame generation.
[[nodiscard]] bool ready() noexcept;
// Reflex goes through Streamline.
[[nodiscard]] bool reflex_ready() noexcept;
// The back buffers of a swap chain Streamline owns.
[[nodiscard]] u32 buffers();
// The folder Streamline is loaded from.
[[nodiscard]] std::optional<std::filesystem::path> dir();

// A file of Streamline's that is not there, and the folders searched.
struct MissingFile {
  std::string_view file;
  std::vector<std::filesystem::path> searched;
};
// The folder `dir` gives if the interposer and every plugin of frame
// generation are in it, else the first file missing.
[[nodiscard]] std::variant<std::filesystem::path, MissingFile> find_runtime();

// Loads Streamline and asks for DLSS-G, Reflex and PCL; once, before the host
// device is made, only with the backend asked for. Fails soft.
void init();
// The host device is made: handed to Streamline, the direct queue made
// through its device proxy; the native queue behind that proxy (a reference
// of the caller's), or null.
[[nodiscard]] ID3D12CommandQueue* device_made(ID3D12Device* device);
// Streamline's proxy of `factory` and its proxy of the direct queue (both
// references of the caller's), for the swap chain; none where not ready.
[[nodiscard]] std::optional<std::pair<IDXGIFactory2*, ID3D12CommandQueue*>> swap_chain_factory(IDXGIFactory2* factory);
// The swap chain was made through the proxy (or not, with `error`).
void swap_chain_made(bool proxied, HRESULT error);

// Reflex through Streamline: slReflexSetOptions, slReflexSleep and
// slPCLSetMarker; the SL result (-1: not there).
[[nodiscard]] i32 reflex_set(u32 mode);
[[nodiscard]] i32 reflex_sleep(u64 frame);
[[nodiscard]] i32 pcl_marker(u64 frame, u32 kind);

// Before the present of frame `frame` (its Reflex number) of a back buffer of
// `size`: the frame's constants and tags, and frame generation switched as
// the layer asks.
void before_present(u64 frame, std::array<u32, 2> size);
// After the present: what DLSS-G says it showed.
void after_present();
// Before the swap chain's buffers are made again: frame generation off.
void resizing();
// Frames shown for each of the title's (1: none generated).
[[nodiscard]] u32 shown_per_frame() noexcept;
// For the layer's menu: what Streamline does, or why it does not.
[[nodiscard]] std::optional<std::string> status();

namespace detail {
// LARP_FG_BACKEND names Streamline (`streamline` or `sl`).
[[nodiscard]] bool asks_streamline(std::optional<std::string_view> value);
// LARP_SL_BUFFERS: 2..8, else 4.
[[nodiscard]] u32 buffers_from(std::optional<std::string_view> value);
// slInit's plugin folders: Streamline's first, the DLSS model folder second
// when distinct.
[[nodiscard]] std::vector<std::filesystem::path> plugin_search_paths(const std::filesystem::path& streamline_dir,
                                                                     const std::filesystem::path* dlss_dir);
[[nodiscard]] bool same_path(const std::filesystem::path& a, const std::filesystem::path& b);
// The place of the first card the host device is tried on: not a software
// adapter (a card without a description is tried too).
[[nodiscard]] std::optional<usize> first_tried(std::span<const std::optional<DXGI_ADAPTER_DESC1>> listed);
// Why Streamline stays out: the device was made on another card than its
// support was checked on.
[[nodiscard]] std::optional<std::string> another_card(std::optional<LUID> checked, LUID made);
// Frame numbers given to Streamline: 32-bit, never 0.
[[nodiscard]] constexpr u32 index(u64 frame) noexcept {
  const auto low = static_cast<u32>(frame);
  return low == 0 ? 1 : low;
}

// Streamline's functions, for tests (a loaded interposer's otherwise).
struct Api {
  abi::SlSetTagForFrame set_tag_for_frame = nullptr;
  abi::SlSetConstants set_constants = nullptr;
  abi::SlGetNewFrameToken get_new_frame_token = nullptr;
  abi::SlDlssgSetOptions dlssg_set_options = nullptr;
  abi::SlDlssgGetState dlssg_get_state = nullptr;
  abi::SlReflexSetOptions reflex_set_options = nullptr;
  abi::SlReflexSleep reflex_sleep = nullptr;
  abi::SlPclSetMarker pcl_set_marker = nullptr;
};
// Streamline as live with `api` (device and swap chain proxied), its state
// fresh.
void install_for_test(const Api& api);
// Streamline gone again, its state fresh.
void reset_for_test();
}  // namespace detail

}  // namespace larp::gpu::slfg
