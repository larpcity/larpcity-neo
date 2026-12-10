// The layer's own frame generation from the title's motion vectors and depth
// (port of larp-gpu mvfg.rs): the third of dlssfg's generators, beside
// NVIDIA's and AMD's. It needs neither vendor's runtime, so it runs on any
// card, and it generates one to five frames to each of the title's (2x to
// 6x).
//
// Ported from the frame generator written for the PS5 version of the same
// title (src/gpu/mvfg.hlsl, the Rust's mvfg.hlsl as it is, says where from):
// B's texels are carried to the time being generated (the nearest wins a
// place), the gaps that leaves get their motion from a pyramid fill checked
// against A's own motion, and each pixel of the generated frame is taken from
// A and B where both see it, from the one that does where only one does, and
// from the same place in both where the title's motion does not describe
// what is shown.
//
// It is given what FSR's generation is given (Frame) and keeps the rest
// itself: the frame before's picture, depth and motion vectors, copied at the
// end of each generation into textures of its own. The first frame after it
// is made, or after a reset, has no frame before: the generated frames are
// the title's picture.
//
// The passes are recorded on the caller's list, with a root signature,
// pipelines and a shader-visible heap of their own; the shaders are compiled
// by the host's D3DCompile when the first context is made. A failure there
// makes no context, and the caller says why. The host device and the
// compiler come through present::PresentHooks (host_device, host_compile)
// until host.rs is ported; the compiler's own message is the host's to log
// (host_compile gives none), so "did not compile" says no more here.
//
// `put_interface` (the Rust's `interface`, a macro of the Windows headers)
// is a pass of the same shader for any generator given the title's picture
// without its interface (hudless): it puts the interface back, unmoved, over
// the frames generated from such pictures.
#pragma once

#include <array>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "larp/core/base.h"

struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace larp::gpu::mvfg {

// The most frames generated to one of the title's.
inline constexpr u32 kMost = 5;
// Pyramid levels below the render size (7 textures in all).
inline constexpr usize kLevels = 6;
// Descriptors in one generated frame's table: t0-t5, then u0 (dilated
// motion), u1 (keys), u2-u8 (the levels), u9 (the output).
inline constexpr u32 kTable = 16;
inline constexpr u32 kSrvs = 6;
// Tables in our heap, used as a ring: each lasts until its list has run.
inline constexpr u32 kTables = 96;
// The constants' 32-bit values (`Constants` in the shader).
inline constexpr u32 kConstants = 16;

// The passes, by the shader's PASS number.
inline constexpr usize kClear = 0, kPrep = 1, kKeys = 2, kScatter = 3, kDown = 4, kUp = 5, kResolve = 6,
                       kInterface = 7, kPasses = 8;

// The shader's flags.
inline constexpr u32 kDepthInverted = 1, kHdr = 2, kShowB = 4;

// `Constants` in the shader.
struct Constants {
  std::array<u32, 2> rsz{};
  std::array<u32, 2> rsz_a{};
  std::array<u32, 2> osz{};
  std::array<f32, 2> vscale{};
  std::array<f32, 2> vscale_a{};
  f32 t = 0;
  u32 level = 0;
  u32 flags = 0;
  f32 near_plane = 0;
  f32 far_plane = 0;
  u32 pad = 0;
};
static_assert(sizeof(Constants) == kConstants * 4);

// The rules turned off for comparing, as the shader's flag bits, from
// LARP_MVFG_OFF's value: names separated by commas (nogap, noedge, noshade,
// nocore, noboth, nofringe), and `mvflip` for vectors that point the other
// way; other names count for nothing.
[[nodiscard]] u32 switch_flags(std::string_view list) noexcept;

// A format a shader can read a texture of `format` through (DXGI_FORMATs):
// depth formats and typeless ones by their data.
[[nodiscard]] u32 read_format(u32 format) noexcept;
// A format the generated pictures can be written through (no sRGB storage).
[[nodiscard]] u32 write_format(u32 format) noexcept;

// The sizes of the pyramid's kLevels + 1 textures for inputs of `render`:
// the render size, then each half of the one before (rounded up, 1 at
// least).
[[nodiscard]] std::array<std::array<u32, 2>, kLevels + 1> level_sizes(std::array<u32, 2> render) noexcept;
// The card memory a context for pictures of `size` from inputs of `render`
// takes, in bytes, as the Rust counts it.
[[nodiscard]] u64 context_memory(std::array<u32, 2> size, std::array<u32, 2> render) noexcept;

// What one generation is given.
struct Frame {
  // Our copies of the frame's depth and motion vectors, in the state of a
  // shader's read outside the pixel stage.
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* vectors = nullptr;
  // The title's picture, in the same state; and the generated ones'
  // textures, in the state of unordered access. Each is left as it was.
  ID3D12Resource* picture = nullptr;
  std::span<ID3D12Resource* const> outputs;
  std::array<u32, 2> size{};
  u32 format = 0;  // DXGI_FORMAT
  // The part of the depth and motion vectors in use, and the vectors' scale
  // to its pixels.
  std::array<u32, 2> render{};
  std::array<f32, 2> vectors_scale{};
  // The two plane distances, in the title's order.
  std::array<f32, 2> planes{};
  bool depth_inverted = false;
  bool reset = false;
};

// A frame generation context: for pictures of one size and format, and
// inputs of one render size at most.
class Context {
 public:
  // A context for pictures of `size` and `format`, from inputs of `render`
  // at most; unexpected: what failed.
  [[nodiscard]] static std::expected<std::unique_ptr<Context>, std::string> make(std::array<u32, 2> size, u32 format,
                                                                                std::array<u32, 2> render);
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  // Records the generation of `f.outputs.size()` frames (kMost at most)
  // between the frame before and `f`'s picture on `list`, at even steps;
  // unexpected: what failed. The context's resources must outlive the list's
  // run, as must the caller's.
  [[nodiscard]] std::expected<void, std::string> generate(ID3D12GraphicsCommandList* list, const Frame& f);

  // The card memory it took, in bytes.
  [[nodiscard]] u64 memory() const noexcept;

  struct State;

 private:
  explicit Context(std::unique_ptr<State> state) noexcept;
  std::unique_ptr<State> state_;
};

// Whether `put_interface` can run: its shader compiled (the first call
// compiles it).
[[nodiscard]] bool interface_ready();

// Records on `list` the title's interface put back over `outputs`, frames
// generated from its pictures without it: where `picture` (the title's) and
// `hudless` (the same before the interface was drawn) differ, `picture`'s,
// unmoved, so the interface does not move with the scene. `picture` and
// `hudless` of `size` and `format`, in the state of a shader's read outside
// the pixel stage; the outputs in that of unordered access; each left as it
// was. Unexpected: what failed.
[[nodiscard]] std::expected<void, std::string> put_interface(ID3D12GraphicsCommandList* list, ID3D12Resource* picture,
                                                         ID3D12Resource* hudless,
                                                         std::span<ID3D12Resource* const> outputs,
                                                         std::array<u32, 2> size, u32 format);

}  // namespace larp::gpu::mvfg
