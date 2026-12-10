// larp-gpu capture.rs: presented frames written to PNG files (see capture.h).
#include "larp/gpu/capture.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <format>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include "env_win.h"
#include "larp/core/crc32.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/queue.h"

namespace larp::gpu::capture {
namespace {

constexpr std::string_view kModule = "larp_gpu::capture";

// The frame asked for on demand (listed), u64::MAX for none.
std::atomic<u64> g_now{UINT64_MAX};
// The first frame that ran 500 draws or more (LARP_CAPTURE_WORLD).
std::atomic<u64> g_world{UINT64_MAX};

// std::env::var_os: the value as it is, none where unset.
std::optional<std::wstring> var_os(const wchar_t* name) {
  std::wstring wide(64, L'\0');
  for (;;) {
    SetLastError(ERROR_SUCCESS);
    const DWORD n = GetEnvironmentVariableW(name, wide.data(), static_cast<DWORD>(wide.size()));
    if (n == 0) {
      if (GetLastError() == ERROR_ENVVAR_NOT_FOUND) return std::nullopt;
      return std::wstring();
    }
    if (n < wide.size()) {
      wide.resize(n);
      return wide;
    }
    wide.resize(n);
  }
}

// larp_core::switch::on(name): unset or an off word is off; an on word on;
// anything else on, with a warning.
bool switch_on(const wchar_t* wname, const char* name) {
  const auto raw = env::var(wname);
  if (!raw) return false;
  std::string said(switches::detail::trimmed(*raw));
  for (char& ch : said)
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
  if (said == "1" || said == "on" || said == "true" || said == "yes") return true;
  if (said.empty() || said == "0" || said == "off" || said == "false" || said == "no") return false;
  log_text(Level::Warn, "larp_core::switch",
           std::format("{}: \"{}\" is not a switch word, read as on; use 1 or 0", name, *raw));
  return true;
}

// Whether `frame` is one asked for on demand: the frame of g_now and, with
// LARP_CAPTURE_FRAMES=<n>, the n - 1 after it. For an event no key press can
// be timed to: the key is pressed ahead of it and the event falls inside the
// run of frames.
bool on_demand(u64 frame) {
  static const u64 frames = [] {
    const auto v = env::var(L"LARP_CAPTURE_FRAMES");
    const auto n = v ? detail::parse_u64(*v) : std::nullopt;
    return n && *n != 0 ? *n : u64{1};
  }();
  const u64 now = g_now.load(std::memory_order_relaxed);
  return now != UINT64_MAX && frame >= now && frame - now < frames;
}

// Whether LARP_CAPTURE_WORLD is on.
bool world_on() {
  static const bool on = switch_on(L"LARP_CAPTURE_WORLD", "LARP_CAPTURE_WORLD");
  return on;
}

std::string shown(const std::filesystem::path& path) { return path.string(); }

// ---- deflate, fixed Huffman codes ----

constexpr std::array<u16, 29> kLengthBase = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                             31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr std::array<u8, 29> kLengthExtra = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                             2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr std::array<u16, 30> kDistBase = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,   33,   49,   65,   97,   129,
                                           193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr std::array<u8, 30> kDistExtra = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                           6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

constexpr usize kWindow = 32'768;
constexpr usize kMaxMatch = 258;
constexpr int kChain = 16;

struct Bits {
  std::vector<u8>& out;
  u64 acc = 0;
  int n = 0;
  // `count` bits of `value`, least significant first.
  void put(u32 value, int count) {
    acc |= u64{value} << n;
    n += count;
    while (n >= 8) {
      out.push_back(static_cast<u8>(acc));
      acc >>= 8;
      n -= 8;
    }
  }
  // A Huffman code of `len` bits, most significant first.
  void code(u32 c, int len) {
    u32 r = 0;
    for (int i = 0; i < len; ++i) r |= ((c >> i) & 1u) << (len - 1 - i);
    put(r, len);
  }
  void flush() {
    if (n > 0) out.push_back(static_cast<u8>(acc));
    acc = 0;
    n = 0;
  }
};

void symbol(Bits& b, u32 s) {
  if (s <= 143) b.code(0x30 + s, 8);
  else if (s <= 255) b.code(0x190 + (s - 144), 9);
  else if (s <= 279) b.code(s - 256, 7);
  else b.code(0xC0 + (s - 280), 8);
}

void match(Bits& b, usize length, usize distance) {
  usize l = 0;
  while (l + 1 < kLengthBase.size() && kLengthBase[l + 1] <= length) ++l;
  symbol(b, static_cast<u32>(257 + l));
  b.put(static_cast<u32>(length - kLengthBase[l]), kLengthExtra[l]);
  usize d = 0;
  while (d + 1 < kDistBase.size() && kDistBase[d + 1] <= distance) ++d;
  b.code(static_cast<u32>(d), 5);
  b.put(static_cast<u32>(distance - kDistBase[d]), kDistExtra[d]);
}

u32 adler32(std::span<const u8> data) {
  u32 a = 1, s = 0;
  usize i = 0;
  while (i < data.size()) {
    const usize end = std::min(data.size(), i + 5552);
    for (; i < end; ++i) {
      a += data[i];
      s += a;
    }
    a %= 65521;
    s %= 65521;
  }
  return (s << 16) | a;
}

void be32(std::vector<u8>& out, u32 v) {
  for (int k = 3; k >= 0; --k) out.push_back(static_cast<u8>(v >> (8 * k)));
}

void chunk(std::vector<u8>& png, const char (&kind)[5], std::span<const u8> data) {
  be32(png, static_cast<u32>(data.size()));
  const usize start = png.size();
  png.insert(png.end(), kind, kind + 4);
  png.insert(png.end(), data.begin(), data.end());
  be32(png, crc32(0, std::span<const u8>(png).subspan(start)));
}

void save_as(const std::string& name, u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows) {
  const auto& f = folder();
  if (!f) return;
  const u32 w = std::max(width / 2, 1u), h = std::max(height / 2, 1u);
  std::vector<u8> raw = detail::half_rgb(width, height, pitch, bgra, rows);
  const std::filesystem::path path = *f / (name + ".png");
  // The thread is detached: nothing may leave it (an exception would end
  // the process, where the Rust's panic ends only its thread).
  auto write = [path, w, h, raw = std::move(raw)] {
    try {
      const std::vector<u8> png = detail::png(w, h, raw);
      // Win32 rather than iostreams, so the error said is the one that
      // happened (iostreams set no error code).
      const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                      FILE_ATTRIBUTE_NORMAL, nullptr);
      DWORD wrote = 0;
      const bool ok = file != INVALID_HANDLE_VALUE &&
                      WriteFile(file, png.data(), static_cast<DWORD>(png.size()), &wrote, nullptr) != 0 &&
                      wrote == png.size();
      const DWORD error = ok ? 0 : GetLastError();
      if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
      if (ok) {
        log_text(Level::Trace, kModule, std::format("capture: picture saved path={}", shown(path)));
      } else {
        const std::error_code e(static_cast<int>(error), std::system_category());
        log_text(Level::Warn, kModule,
                 std::format("capture: picture not saved error={} path={}", e.message(), shown(path)));
      }
    } catch (const std::exception& e) {
      log_text(Level::Warn, kModule, std::format("capture: picture not saved error={}", e.what()));
    } catch (...) {
      log_text(Level::Warn, kModule, "capture: picture not saved");
    }
  };
  try {
    std::thread(std::move(write)).detach();
  } catch (const std::system_error& e) {
    log_text(Level::Warn, kModule, std::format("capture: picture not saved; no thread for it error={}", e.what()));
  }
}

}  // namespace

const std::optional<std::filesystem::path>& folder() {
  static const std::optional<std::filesystem::path> f = []() -> std::optional<std::filesystem::path> {
    const auto v = var_os(L"LARP_CAPTURE");
    if (!v) return std::nullopt;
    return std::filesystem::path(*v);
  }();
  return f;
}

void key() {
  if (!folder()) {
    log_text(Level::Warn, kModule,
             "capture key: no capture folder (LARP_CAPTURE; CAPTURE=1 at the launch); nothing captured");
    return;
  }
  const u64 frame = queue::presented() + 3;
  g_now.store(frame, std::memory_order_relaxed);
  log_text(Level::Debug, kModule, std::format("capture key: this frame is captured with its targets frame={}", frame));
}

bool listed(u64 n) {
  static const std::vector<u64> list = [] {
    std::vector<u64> out;
    const std::string v = env::var(L"LARP_CAPTURE_FRAMES").value_or(std::string());
    std::string_view all = v;
    for (;;) {
      const usize comma = all.find(',');
      if (const auto f = detail::parse_u64(switches::detail::trimmed(all.substr(0, comma)))) out.push_back(*f);
      if (comma == std::string_view::npos) break;
      all.remove_prefix(comma + 1);
    }
    return out;
  }();
  const bool named = std::find(list.begin(), list.end(), n) != list.end();
  // A file named `now` in the capture folder: a frame is captured (and the
  // file removed), as at the capture key.
  static std::atomic<u64> checked{UINT64_MAX};
  if (checked.exchange(n, std::memory_order_relaxed) != n) {
    if (const auto& f = folder()) {
      std::error_code e;
      if (std::filesystem::remove(*f / "now", e) && !e) g_now.store(n + 2, std::memory_order_relaxed);
    }
  }
  const bool asked = on_demand(n);
  const u64 first = g_world.load(std::memory_order_relaxed);
  const u64 after = n - first;
  return named || asked || (first != UINT64_MAX && (after == 2 || after == 6 || after == 30 || after == 80));
}

void frame_drew(u64 frame, u64 drawn) {
  static std::atomic<u64> last{0};
  const u64 before = last.exchange(drawn, std::memory_order_relaxed);
  u64 none = UINT64_MAX;
  if (world_on() && drawn - std::min(drawn, before) >= 500 &&
      g_world.compare_exchange_strong(none, frame, std::memory_order_relaxed, std::memory_order_relaxed))
    log_text(Level::Debug, kModule,
             std::format("capture: the first frame of 500 draws or more; frames {} and {} are captured frame={}",
                         frame + 2, frame + 6, frame));
}

bool wanted(u64 n) {
  // Before the world, with LARP_CAPTURE_WORLD: every 16th frame too (small
  // pictures of menus, loading screens and title cards).
  const bool before_world = world_on() && n % 16 == 0 && g_world.load(std::memory_order_relaxed) == UINT64_MAX;
  // In the world: every 8th frame's picture (LARP_CAPTURE_WORLD_EVERY=<n>:
  // every nth instead).
  static const u64 every = [] {
    const auto v = env::var(L"LARP_CAPTURE_WORLD_EVERY");
    const auto n = v ? detail::parse_u64(switches::detail::trimmed(*v)) : std::nullopt;
    return n && *n != 0 ? *n : u64{8};
  }();
  const u64 first = g_world.load(std::memory_order_relaxed);
  const bool in_world = world_on() && first != UINT64_MAX && n > first && (n - first) % every == 0;
  return folder().has_value() && ((n != 0 && (n & (n - 1)) == 0) || listed(n) || before_world || in_world);
}

void save(u64 n, u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows) {
  save_as(std::format("frame-{}", n), width, height, pitch, bgra, rows);
}

ReadBack::ReadBack(ReadBack&& other) noexcept
    : buffer(std::exchange(other.buffer, nullptr)),
      offset(other.offset),
      format(other.format),
      width(other.width),
      height(other.height),
      row_pitch(other.row_pitch) {}

ReadBack& ReadBack::operator=(ReadBack&& other) noexcept {
  if (this != &other) {
    if (buffer != nullptr) buffer->Release();
    buffer = std::exchange(other.buffer, nullptr);
    offset = other.offset;
    format = other.format;
    width = other.width;
    height = other.height;
    row_pitch = other.row_pitch;
  }
  return *this;
}

ReadBack::~ReadBack() {
  if (buffer != nullptr) buffer->Release();
}

std::optional<ReadBack> read_back(ID3D12Device* device, ID3D12GraphicsCommandList* list, ID3D12Resource* texture) {
  constexpr u32 sub = 0;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
  u64 total = 0;
  const D3D12_RESOURCE_DESC desc = texture->GetDesc();
  device->GetCopyableFootprints(&desc, sub, 1, 0, &footprint, nullptr, nullptr, &total);
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC buffer_desc{};
  buffer_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  buffer_desc.Width = total;
  buffer_desc.Height = 1;
  buffer_desc.DepthOrArraySize = 1;
  buffer_desc.MipLevels = 1;
  buffer_desc.SampleDesc = {1, 0};
  buffer_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* buffer = nullptr;
  if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                             nullptr, IID_PPV_ARGS(&buffer))) ||
      buffer == nullptr)
    return std::nullopt;
  hostmem::committed(hostmem::Pool::Diagnostics, heap, buffer);
  D3D12_TEXTURE_COPY_LOCATION to{};
  to.pResource = buffer;
  to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  to.PlacedFootprint = footprint;
  D3D12_TEXTURE_COPY_LOCATION from{};
  from.pResource = texture;
  from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  from.SubresourceIndex = sub;
  list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
  return std::optional<ReadBack>(std::in_place, buffer,
                                 footprint.Offset,
                                 static_cast<u32>(footprint.Footprint.Format),
                                 footprint.Footprint.Width,
                                 footprint.Footprint.Height,
                                 footprint.Footprint.RowPitch);
}

void save_read_back(u64 frame, const ReadBack& back) {
  bool bgra = false;
  switch (static_cast<DXGI_FORMAT>(back.format)) {
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: bgra = false; break;
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: bgra = true; break;
    default:
      log_text(Level::Warn, kModule, std::format("capture: picture not saved; not 8-bit colour format={}", back.format));
      return;
  }
  void* data = nullptr;
  // The copy finished (every submission is waited for); the mapping spans
  // the footprint's rows.
  if (FAILED(back.buffer->Map(0, nullptr, &data))) return;
  const usize len = usize{back.row_pitch} * back.height;
  save(frame, back.width, back.height, back.row_pitch, bgra,
       {static_cast<const u8*>(data) + back.offset, len});
  back.buffer->Unmap(0, nullptr);
}

namespace detail {

std::vector<u8> half_rgb(u32 width, u32 height, usize pitch, bool bgra, std::span<const u8> rows) {
  const u32 w = std::max(width / 2, 1u), h = std::max(height / 2, 1u);
  std::vector<u8> raw;
  raw.reserve((usize{w} * 3 + 1) * h);
  for (usize y = 0; y < h; ++y) {
    raw.push_back(0);
    const u8* row = rows.data() + std::min<usize>(2 * y, height - 1) * pitch;
    for (usize x = 0; x < w; ++x) {
      const u8* p = row + std::min<usize>(2 * x, width - 1) * 4;
      if (bgra) {
        raw.insert(raw.end(), {p[2], p[1], p[0]});
      } else {
        raw.insert(raw.end(), p, p + 3);
      }
    }
  }
  return raw;
}

std::vector<u8> zlib(std::span<const u8> data) {
  std::vector<u8> out = {0x78, 0x5E};
  out.reserve(data.size() / 2 + 64);
  Bits b{out};
  b.put(1, 1);  // the final block
  b.put(1, 2);  // fixed Huffman codes
  constexpr usize kHash = 1u << 15;
  std::vector<i32> head(kHash, -1);
  std::vector<i32> prev(kWindow, -1);
  const auto hash = [&](usize i) {
    const u32 v = u32{data[i]} | (u32{data[i + 1]} << 8) | (u32{data[i + 2]} << 16);
    return static_cast<usize>((v * 2654435761u) >> 17) & (kHash - 1);
  };
  const auto insert = [&](usize i) {
    if (i + 3 > data.size()) return;
    const usize h = hash(i);
    prev[i % kWindow] = head[h];
    head[h] = static_cast<i32>(i);
  };
  usize i = 0;
  while (i < data.size()) {
    usize best = 0, best_at = 0;
    if (i + 3 <= data.size()) {
      const usize most = std::min(kMaxMatch, data.size() - i);
      i32 at = head[hash(i)];
      for (int k = 0; k < kChain && at >= 0; ++k) {
        const usize c = static_cast<usize>(at);
        if (c >= i || i - c > kWindow) break;
        usize len = 0;
        while (len < most && data[c + len] == data[i + len]) ++len;
        if (len > best) {
          best = len;
          best_at = c;
          if (len == most) break;
        }
        at = prev[c % kWindow];
      }
    }
    if (best >= 3) {
      match(b, best, i - best_at);
      for (usize k = 0; k < best; ++k) insert(i + k);
      i += best;
    } else {
      symbol(b, data[i]);
      insert(i);
      ++i;
    }
  }
  symbol(b, 256);
  b.flush();
  be32(out, adler32(data));
  return out;
}

std::vector<u8> png(u32 width, u32 height, std::span<const u8> raw) {
  std::vector<u8> out = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  std::vector<u8> header;
  be32(header, width);
  be32(header, height);
  header.insert(header.end(), {8, 2, 0, 0, 0});  // 8-bit RGB
  chunk(out, "IHDR", header);
  chunk(out, "IDAT", zlib(raw));
  chunk(out, "IEND", {});
  return out;
}

std::optional<u64> parse_u64(std::string_view text) noexcept {
  if (text.starts_with('+')) text.remove_prefix(1);
  if (text.empty()) return std::nullopt;
  u64 v = 0;
  for (const char ch : text) {
    if (ch < '0' || ch > '9') return std::nullopt;
    const u64 d = static_cast<u64>(ch - '0');
    if (v > (UINT64_MAX - d) / 10) return std::nullopt;
    v = v * 10 + d;
  }
  return v;
}

}  // namespace detail

}  // namespace larp::gpu::capture
