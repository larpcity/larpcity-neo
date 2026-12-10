// Presented frames written to PNG files, to see what reaches the screen
// (port of larp-gpu capture.rs, its part outside builds with diagnostics):
// with LARP_CAPTURE=<folder>, every frame whose number is a power of two (the
// frames the log reports) is saved as frame-<n>.png, at half size; and the
// frames LARP_CAPTURE_FRAMES lists, those LARP_CAPTURE_WORLD adds, and a
// frame asked for on demand (key, F7; or a file named `now` in the folder).
//
// Not ported: what builds with diagnostics add (the target dumps, the
// operations, cells and bytes of a captured frame, the ring of lines before
// the world). The pictures are compressed by a deflate encoder of our own
// (greedy LZ77, fixed Huffman codes; zlib's own reads them) where the Rust
// has zlib-rs at level 3: the files are valid PNGs of the same pixels, not
// the same bytes.
#pragma once

#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "larp/core/base.h"

struct ID3D12Device;
struct ID3D12GraphicsCommandList;
struct ID3D12Resource;

namespace larp::gpu::capture {

// The folder frames go to (LARP_CAPTURE, read once), if capturing.
[[nodiscard]] const std::optional<std::filesystem::path>& folder();

// The capture key was pressed (larp_hle's input: F7, in builds with
// diagnostics): the frame three presents on is captured.
void key();

// Frames listed in LARP_CAPTURE_FRAMES (comma-separated), saved too; with
// LARP_CAPTURE_WORLD also the 2nd, 6th, 30th and 80th frame after the first
// one that ran 500 draws or more; and a frame asked for on demand (key, or a
// file named `now` in the folder: the frame two on is captured and the file
// removed).
[[nodiscard]] bool listed(u64 n);

// At the present of `frame`: the draws run on the host so far.
void frame_drew(u64 frame, u64 drawn);

// Whether frame `n` is saved.
[[nodiscard]] bool wanted(u64 n);

// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart) as frame `n`
// (frame-<n>.png, at half size). The rows are taken here; the picture is
// compressed and written by a thread of its own.
void save(u64 n, u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows);

// A copy of a texture's subresource 0 recorded into a readback buffer at the
// footprint given. It owns one reference to the buffer and releases it when
// it is destroyed, as the Rust's owned ID3D12Resource is dropped; it can be
// moved but not copied.
struct ReadBack {
  ID3D12Resource* buffer = nullptr;  // owned: one reference
  u64 offset = 0;
  u32 format = 0;  // DXGI_FORMAT
  u32 width = 0;
  u32 height = 0;
  u32 row_pitch = 0;

  ReadBack() = default;
  ReadBack(ID3D12Resource* owned, u64 offset, u32 format, u32 width, u32 height, u32 row_pitch) noexcept
      : buffer(owned), offset(offset), format(format), width(width), height(height), row_pitch(row_pitch) {}
  ReadBack(const ReadBack&) = delete;
  ReadBack& operator=(const ReadBack&) = delete;
  ReadBack(ReadBack&& other) noexcept;
  ReadBack& operator=(ReadBack&& other) noexcept;
  ~ReadBack();
};
// Records a copy of subresource 0 of `texture` (in the copy-source state)
// into a readback buffer (none: it could not be made).
[[nodiscard]] std::optional<ReadBack> read_back(ID3D12Device* device, ID3D12GraphicsCommandList* list,
                                                ID3D12Resource* texture);
// Saves a frame read back by read_back, once the copy has run (8-bit colour
// only; other formats are said and not saved).
void save_read_back(u64 frame, const ReadBack& back);

namespace detail {

// The filter byte 0 per row, then the RGB of every other pixel of every
// other row: the half-size picture's raw PNG data, (width / 2) x (height /
// 2), 1 at least.
[[nodiscard]] std::vector<u8> half_rgb(u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows);
// A zlib stream (RFC 1950) of `data`.
[[nodiscard]] std::vector<u8> zlib(std::span<const u8> data);
// The PNG file of 8-bit RGB `raw` (half_rgb's) of `width` x `height`.
[[nodiscard]] std::vector<u8> png(u32 width, u32 height, std::span<const u8> raw);
// Rust's u64::from_str: digits, one leading '+' allowed, no overflow.
[[nodiscard]] std::optional<u64> parse_u64(std::string_view text) noexcept;

}  // namespace detail

}  // namespace larp::gpu::capture
