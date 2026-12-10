// Presented frames saved as PNG files (capture.rs): the deflate encoder and
// the PNG against zlib's decoder, the frames chosen by the environment, and a
// texture read back from the host's device and saved.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/core/crc32.h"
#include "larp/formats/deflate.h"
#include "larp/gpu/capture.h"
#include "larp/gpu/queue.h"

using namespace larp;
namespace cap = larp::gpu::capture;

namespace {

u32 be(std::span<const u8> b, usize at) {
  return (u32{b[at]} << 24) | (u32{b[at + 1]} << 16) | (u32{b[at + 2]} << 8) | b[at + 3];
}

bool round_trips(const std::vector<u8>& data) {
  const auto z = cap::detail::zlib(data);
  std::vector<u8> back(data.size() + 1);
  const auto n = deflate::zlib_inflate(z, back);
  return n && *n == data.size() && std::equal(data.begin(), data.end(), back.begin());
}

// The chunks of a PNG file, each checked (its CRC); empty: not a PNG.
struct Chunk {
  std::string kind;
  std::vector<u8> data;
};
std::vector<Chunk> chunks(std::span<const u8> png) {
  constexpr std::array<u8, 8> sig = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  if (png.size() < 8 || !std::equal(sig.begin(), sig.end(), png.begin())) return {};
  std::vector<Chunk> out;
  usize at = 8;
  while (at + 12 <= png.size()) {
    const u32 len = be(png, at);
    if (at + 12 + len > png.size()) return {};
    if (crc32(0, png.subspan(at + 4, 4 + len)) != be(png, at + 8 + len)) return {};
    out.push_back({std::string(reinterpret_cast<const char*>(&png[at + 4]), 4),
                   std::vector<u8>(png.begin() + static_cast<std::ptrdiff_t>(at + 8),
                                   png.begin() + static_cast<std::ptrdiff_t>(at + 8 + len))});
    at += 12 + len;
  }
  return at == png.size() ? out : std::vector<Chunk>{};
}

// The raw (filtered) rows of an 8-bit RGB PNG of `w` x `h` (empty: not one).
std::vector<u8> pixels(std::span<const u8> png, u32 w, u32 h) {
  const auto cs = chunks(png);
  if (cs.size() != 3 || cs[0].kind != "IHDR" || cs[1].kind != "IDAT" || cs[2].kind != "IEND") return {};
  const auto& ih = cs[0].data;
  if (ih.size() != 13 || be(ih, 0) != w || be(ih, 4) != h || ih[8] != 8 || ih[9] != 2) return {};
  std::vector<u8> raw((usize{w} * 3 + 1) * h);
  const auto n = deflate::zlib_inflate(cs[1].data, raw);
  return n && *n == raw.size() ? raw : std::vector<u8>{};
}

std::filesystem::path g_dir;

// The file, once its writer has finished it (it ends in IEND), within 10 s.
std::vector<u8> wait_for(const std::filesystem::path& path) {
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < until) {
    std::ifstream in(path, std::ios::binary);
    if (in) {
      std::vector<u8> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      if (bytes.size() >= 12 && std::memcmp(&bytes[bytes.size() - 8], "IEND", 4) == 0) return bytes;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return {};
}

// The capture's environment, set before the module first reads it (it reads
// each variable once for the run).
void environment() {
  if (!g_dir.empty()) return;
  g_dir = std::filesystem::temp_directory_path() / std::format("larp-capture-test-{}", GetCurrentProcessId());
  std::filesystem::create_directories(g_dir);
  SetEnvironmentVariableW(L"LARP_CAPTURE", g_dir.wstring().c_str());
  SetEnvironmentVariableW(L"LARP_CAPTURE_FRAMES", L"5, +7,x");
  SetEnvironmentVariableW(L"LARP_CAPTURE_WORLD", L" on ");
  SetEnvironmentVariableW(L"LARP_CAPTURE_WORLD_EVERY", L" 4 ");
}

}  // namespace

TEST(gpu_capture_numbers_as_rust_parses_them) {
  CHECK(cap::detail::parse_u64("0") == 0u);
  CHECK(cap::detail::parse_u64("+7") == 7u);
  CHECK(cap::detail::parse_u64("18446744073709551615") == UINT64_MAX);
  CHECK(!cap::detail::parse_u64("18446744073709551616"));
  CHECK(!cap::detail::parse_u64(""));
  CHECK(!cap::detail::parse_u64("+"));
  CHECK(!cap::detail::parse_u64("++1"));
  CHECK(!cap::detail::parse_u64("-1"));
  CHECK(!cap::detail::parse_u64(" 1"));
}

TEST(gpu_capture_deflate_is_read_back_by_zlib) {
  CHECK(round_trips({}));
  CHECK(round_trips({42}));
  CHECK(round_trips({1, 2}));
  std::mt19937 rng(7);
  std::vector<u8> noise(100'000);
  for (auto& b : noise) b = static_cast<u8>(rng());
  CHECK(round_trips(noise));
  // Runs, repeats at every distance up to the window, and the longest
  // matches.
  std::vector<u8> runs(1'000'000);
  for (usize i = 0; i < runs.size(); ++i) runs[i] = static_cast<u8>((i / 300) % 7);
  CHECK(round_trips(runs));
  std::vector<u8> distant(70'000);
  for (usize i = 0; i < 32'768; ++i) distant[i] = static_cast<u8>(rng());
  for (usize i = 32'768; i < distant.size(); ++i) distant[i] = distant[i - 32'768];
  CHECK(round_trips(distant));
  std::vector<u8> mixed(200'000);
  for (usize i = 0; i < mixed.size(); ++i) mixed[i] = static_cast<u8>(i % 251 < 120 ? rng() % 4 : i % 13);
  CHECK(round_trips(mixed));
  // A picture-like stream compresses (20,416 bytes here: greedy matches end
  // at each run's end).
  CHECK(cap::detail::zlib(runs).size() < runs.size() / 40);
}

TEST(gpu_capture_half_size_rgb_as_the_rust_takes_it) {
  // 3 x 3 RGBA, pitch 16: texel (x, y) = (x, y, 10 * x + y, 255).
  std::vector<u8> rows(16 * 3, 0xEE);
  for (u32 y = 0; y < 3; ++y)
    for (u32 x = 0; x < 3; ++x) {
      u8* p = &rows[y * 16 + x * 4];
      p[0] = static_cast<u8>(x);
      p[1] = static_cast<u8>(y);
      p[2] = static_cast<u8>(10 * x + y);
      p[3] = 255;
    }
  // 1 x 1: the texel at (0, 0).
  CHECK(cap::detail::half_rgb(3, 3, 16, false, rows) == (std::vector<u8>{0, 0, 0, 0}));
  // 2 x 1 of a 4 x 3 view of the same rows (x past the width: its last).
  std::vector<u8> wide(16 * 3);
  for (u32 y = 0; y < 3; ++y)
    for (u32 x = 0; x < 4; ++x) {
      u8* p = &wide[y * 16 + x * 4];
      p[0] = static_cast<u8>(x);
      p[1] = static_cast<u8>(y);
      p[2] = static_cast<u8>(100 + x);
    }
  CHECK(cap::detail::half_rgb(4, 3, 16, false, wide) == (std::vector<u8>{0, 0, 0, 100, 2, 0, 102}));
  // BGRA: blue and red swapped.
  CHECK(cap::detail::half_rgb(4, 3, 16, true, wide) == (std::vector<u8>{0, 100, 0, 0, 102, 0, 2}));
  // 1 x 1 pictures stay 1 x 1, from the first texel.
  CHECK(cap::detail::half_rgb(1, 1, 16, false, rows) == (std::vector<u8>{0, 0, 0, 0}));
}

TEST(gpu_capture_png_is_a_png_of_the_rows) {
  std::vector<u8> raw;
  for (u32 y = 0; y < 5; ++y) {
    raw.push_back(0);
    for (u32 x = 0; x < 7; ++x) raw.insert(raw.end(), {static_cast<u8>(x * 30), static_cast<u8>(y * 50), 77});
  }
  const auto png = cap::detail::png(7, 5, raw);
  CHECK(pixels(png, 7, 5) == raw);
  CHECK(chunks(png).size() == 3);
  CHECK(pixels(png, 7, 4).empty());
}

TEST(gpu_capture_frames_chosen_by_the_environment) {
  environment();
  CHECK(cap::folder() == g_dir);
  // Powers of two, and the listed frames ("x" is no number; "+7" is 7).
  CHECK(cap::wanted(1) && cap::wanted(2) && cap::wanted(1024));
  CHECK(cap::wanted(5) && cap::wanted(7));
  CHECK(!cap::wanted(9));
  // Before the world (LARP_CAPTURE_WORLD on): every 16th too.
  CHECK(cap::wanted(48) && cap::wanted(0));
  // The key: three presents on, one frame (the list's value is no single
  // number).
  const u64 at = gpu::queue::presented() + 3;
  cap::key();
  CHECK(cap::listed(at));
  CHECK(!cap::listed(at + 1));
  // A file named `now`: the frame two on, and the file goes.
  { std::ofstream(g_dir / "now") << ""; }
  CHECK(!cap::listed(20));
  CHECK(!std::filesystem::exists(g_dir / "now"));
  CHECK(cap::listed(22));
  CHECK(!cap::listed(21));
  // The world: the first frame of 500 draws or more since the last present.
  cap::frame_drew(100, 400);
  CHECK(!cap::listed(102));
  cap::frame_drew(101, 950);
  cap::frame_drew(102, 5000);  // only the first counts
  CHECK(cap::listed(103) && cap::listed(107) && cap::listed(131) && cap::listed(181));
  CHECK(!cap::listed(104));
  // In the world: every 4th frame (LARP_CAPTURE_WORLD_EVERY, trimmed), and
  // no longer every 16th.
  CHECK(cap::wanted(105) && cap::wanted(109));
  CHECK(!cap::wanted(106));
  CHECK(!cap::wanted(112));
}

TEST(gpu_capture_saves_rows_and_a_texture_read_back) {
  environment();
  // Rows given: BGRA, 6 x 4 with a pitch of 32.
  std::vector<u8> rows(32 * 4);
  for (u32 y = 0; y < 4; ++y)
    for (u32 x = 0; x < 6; ++x) {
      u8* p = &rows[y * 32 + x * 4];
      p[0] = static_cast<u8>(200 + x);  // blue
      p[1] = static_cast<u8>(10 * y);
      p[2] = static_cast<u8>(x + y);  // red
    }
  cap::save(77, 6, 4, 32, true, rows);
  const auto png = wait_for(g_dir / "frame-77.png");
  std::vector<u8> want;
  for (u32 y = 0; y < 2; ++y) {
    want.push_back(0);
    for (u32 x = 0; x < 3; ++x)
      want.insert(want.end(), {static_cast<u8>(2 * x + 2 * y), static_cast<u8>(20 * y), static_cast<u8>(200 + 2 * x)});
  }
  CHECK(pixels(png, 3, 2) == want);

  // A texture cleared on the host's device, read back and saved.
  ID3D12Device* device = nullptr;
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create =
      d3d12 != nullptr ? reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")))
                       : nullptr;
  if (create == nullptr ||
      FAILED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&device)))) {
    std::printf("(no host D3D12 device: no texture read back)\n");
    return;
  }
  ID3D12CommandQueue* queue = nullptr;
  ID3D12CommandAllocator* allocator = nullptr;
  ID3D12GraphicsCommandList* list = nullptr;
  ID3D12DescriptorHeap* rtvs = nullptr;
  ID3D12Resource* texture = nullptr;
  D3D12_COMMAND_QUEUE_DESC q{};
  q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  D3D12_DESCRIPTOR_HEAP_DESC h{};
  h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  h.NumDescriptors = 1;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = 40;
  d.Height = 30;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  d.SampleDesc.Count = 1;
  d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  CHECK(SUCCEEDED(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))) &&
        SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) &&
        SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr,
                                            IID_PPV_ARGS(&list))) &&
        SUCCEEDED(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&rtvs))) &&
        SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                                  nullptr, IID_PPV_ARGS(&texture))));
  if (texture == nullptr) return;
  const auto at = rtvs->GetCPUDescriptorHandleForHeapStart();
  device->CreateRenderTargetView(texture, nullptr, at);
  const f32 colour[4] = {1.0f, 0.5f, 0.0f, 1.0f};
  list->ClearRenderTargetView(at, colour, 0, nullptr);
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = texture;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
  b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
  list->ResourceBarrier(1, &b);
  auto back = cap::read_back(device, list, texture);
  CHECK(back.has_value());
  CHECK(back && back->width == 40 && back->height == 30 && back->format == DXGI_FORMAT_R8G8B8A8_UNORM &&
        back->row_pitch == 256);
  CHECK(SUCCEEDED(list->Close()));
  ID3D12CommandList* lists[1] = {list};
  queue->ExecuteCommandLists(1, lists);
  ID3D12Fence* fence = nullptr;
  CHECK(SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))));
  queue->Signal(fence, 1);
  while (fence->GetCompletedValue() < 1) Sleep(1);
  if (back) {
    cap::save_read_back(4096, *back);
    const auto saved = wait_for(g_dir / "frame-4096.png");
    const auto got = pixels(saved, 20, 15);
    CHECK(got.size() == usize{61} * 15);
    bool all = !got.empty();
    for (usize y = 0; y < 15 && all; ++y) {
      all = got[y * 61] == 0;
      for (usize x = 0; x < 20 && all; ++x) {
        const u8* p = &got[y * 61 + 1 + x * 3];
        all = p[0] == 255 && (p[1] == 127 || p[1] == 128) && p[2] == 0;
      }
    }
    CHECK(all);
    // Not 8-bit colour: said, and nothing saved.
    back->buffer->AddRef();  // the second holder's own reference
    const cap::ReadBack other(back->buffer, back->offset, DXGI_FORMAT_R16G16B16A16_FLOAT, back->width, back->height,
                              back->row_pitch);
    cap::save_read_back(4097, other);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!std::filesystem::exists(g_dir / "frame-4097.png"));
    // Moved: the reference goes with it, and is released once.
    cap::ReadBack moved = std::move(*back);
    CHECK(back->buffer == nullptr && moved.buffer != nullptr);
    moved.buffer->AddRef();
    CHECK(moved.buffer->Release() == 2);  // `moved` and `other`
  }
  for (IUnknown* u : std::initializer_list<IUnknown*>{fence, texture, rtvs, list, allocator, queue, device})
    if (u != nullptr) u->Release();
  std::error_code e;
  std::filesystem::remove_all(g_dir, e);
}
