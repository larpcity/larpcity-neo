// Sharpening of the upscaled picture (sharpen.rs): the strength asked, NIS's
// constants, the shader's source, the settings menu's line, and the pass run
// on the host's device over an edge (D3DCompile from the system's
// d3dcompiler_47.dll standing in for the host's compiler).
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/sharpen.h"

using namespace larp;
namespace sh = larp::gpu::sharpen;

namespace {

bool close_to(f32 a, f32 b) { return std::fabs(a - b) <= 1e-6f * std::max(1.0f, std::fabs(b)); }

u32 g_upscaler = 0;

using Compile = HRESULT(WINAPI*)(const void*, SIZE_T, const char*, const void*, void*, const char*, const char*, UINT,
                                 UINT, ID3DBlob**, ID3DBlob**);
Compile compiler() {
  static const Compile f = [] {
    const HMODULE module = LoadLibraryExW(L"d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return module == nullptr ? nullptr
                             : reinterpret_cast<Compile>(reinterpret_cast<void*>(GetProcAddress(module, "D3DCompile")));
  }();
  return f;
}
std::optional<std::vector<u8>> compile(std::string_view source, const char* entry, const char* target) {
  ID3DBlob* code = nullptr;
  ID3DBlob* errors = nullptr;
  const HRESULT hr =
      compiler()(source.data(), source.size(), "larp", nullptr, nullptr, entry, target, 0, 0, &code, &errors);
  if (errors != nullptr) {
    if (FAILED(hr))
      std::printf("%.*s\n", static_cast<int>(errors->GetBufferSize()),
                  static_cast<const char*>(errors->GetBufferPointer()));
    errors->Release();
  }
  if (FAILED(hr) || code == nullptr) return std::nullopt;
  std::vector<u8> out(static_cast<const u8*>(code->GetBufferPointer()),
                      static_cast<const u8*>(code->GetBufferPointer()) + code->GetBufferSize());
  code->Release();
  return out;
}

ID3D12Device* g_device = nullptr;
ID3D12GraphicsCommandList* g_list = nullptr;
int g_zones = 0;
ID3D12Resource* g_kept = nullptr;
int g_shown = 0;

}  // namespace

TEST(gpu_sharpen_strength_asked) {
  sh::ask(0.5);
  CHECK(sh::strength() == 0.5f);
  sh::ask(2.0);
  CHECK(sh::strength() == 1.0f);
  sh::ask(-1.0);
  CHECK(sh::strength() == 0.0f);
  sh::ask(std::numeric_limits<f64>::quiet_NaN());
  CHECK(sh::strength() == 0.0f);
  sh::ask(std::numeric_limits<f64>::infinity());
  CHECK(sh::strength() == 0.0f);
  sh::ask(0.0);
}

TEST(gpu_sharpen_nis_constants_as_nvsharpenupdateconfig) {
  // The middle, SDR.
  auto c = sh::detail::config(0.5f, 1920, 1080, false);
  CHECK(close_to(c.detect_ratio, 2.0f * 1127.0f / 1024.0f));
  CHECK(close_to(c.detect_thres, 64.0f / 1024.0f));
  CHECK(close_to(c.min_contrast_ratio, 2.0f));
  CHECK(close_to(c.ratio_norm, 1.0f / 8.0f));
  CHECK(c.contrast_boost == 1.0f && close_to(c.eps, 1.0f / 255.0f));
  CHECK(close_to(c.sharp_start_y, 0.45f) && close_to(c.sharp_scale_y, 1.0f / (0.9f - 0.45f)));
  CHECK(close_to(c.sharp_strength_min, 0.4f) && close_to(c.sharp_strength_scale, 1.2f));
  CHECK(close_to(c.sharp_limit_min, 0.14f) && close_to(c.sharp_limit_scale, 0.36f));
  CHECK(c.scale == (std::array<f32, 2>{1, 1}));
  CHECK(close_to(c.dst_norm[0], 1.0f / 1920) && close_to(c.src_norm[1], 1.0f / 1080));
  CHECK(c.input_viewport == (std::array<u32, 4>{0, 0, 1920, 1080}) && c.output_viewport == c.input_viewport);
  // Off end, SDR: the floors.
  c = sh::detail::config(0.0f, 64, 64, false);
  CHECK(c.sharp_strength_min == 0.0f);
  CHECK(close_to(c.sharp_strength_scale, 1.6f - 0.5f * 1.75f * 1.8f));
  CHECK(close_to(c.sharp_limit_min, 0.1f) && close_to(c.sharp_limit_scale, 0.5f - 0.5f * 0.6f - 0.1f));
  // Full, linear HDR.
  c = sh::detail::config(1.0f, 64, 64, true);
  CHECK(close_to(c.detect_thres, 32.0f / 1024.0f) && close_to(c.min_contrast_ratio, 1.5f));
  CHECK(close_to(c.ratio_norm, 1.0f / 3.5f) && close_to(c.sharp_start_y, 0.3f));
  CHECK(close_to(c.sharp_strength_min, 1.0875f) && close_to(c.sharp_strength_scale, 3.325f - 1.0875f));
  CHECK(close_to(c.sharp_limit_min, 0.275f) && close_to(c.sharp_limit_scale, 0.975f - 0.275f));
  // Past the ends: clamped.
  CHECK(sh::detail::config(7.0f, 64, 64, true).sharp_strength_min == c.sharp_strength_min);
}

TEST(gpu_sharpen_source_is_nis_with_its_options) {
  const std::string sdr = sh::detail::source(false);
  CHECK(sdr.starts_with("#define NIS_SCALER 0\n#define NIS_HDR_MODE 0\n#define NIS_CLAMP_OUTPUT 1\n"
                        "#define NIS_BLOCK_WIDTH 32\n#define NIS_BLOCK_HEIGHT 32\n#define NIS_THREAD_GROUP_SIZE 128\n"));
  CHECK(sh::detail::source(true).starts_with("#define NIS_SCALER 0\n#define NIS_HDR_MODE 1\n#define NIS_CLAMP_OUTPUT 0\n"));
  // The header in the place the main file includes it.
  CHECK(sdr.find("#include \"NIS_Scaler.h\"") == std::string::npos);
  CHECK(sdr.find("NVSharpen") != std::string::npos);
  CHECK(sdr.find("The MIT License") != std::string::npos);
}

TEST(gpu_sharpen_menu_line_by_upscaler) {
  sh::SharpenHooks hooks;
  hooks.dlss_upscaler = [] { return g_upscaler; };
  sh::set_sharpen_hooks(hooks);
  sh::ask(0.0);
  CHECK(sh::status() == "Off.");
  sh::ask(0.5);
  g_upscaler = sh::kFsr;
  CHECK(sh::status() == "FSR's own sharpening (RCAS).");
  g_upscaler = 0;
  CHECK(sh::status() == "The title's own upscaler is not sharpened.");
  g_upscaler = 3;  // DittoSR
  CHECK(sh::status() == "The title's own upscaler is not sharpened.");
  g_upscaler = sh::kDlss;
  // (Before any DLSS evaluation; record's test below says the mode after.)
  const std::string before = sh::status();
  CHECK(before == "NVIDIA Image Scaling on DLSS's picture." ||
        before == "NVIDIA Image Scaling on DLSS's picture (SDR).");
  sh::ask(0.0);
  sh::set_sharpen_hooks({});
}

TEST(gpu_sharpen_pass_sharpens_dlss_output_on_the_host_device) {
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create =
      d3d12 != nullptr ? reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")))
                       : nullptr;
  if (create == nullptr || compiler() == nullptr ||
      FAILED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device)))) {
    std::printf("(no host D3D12 device or D3DCompile: the pass not run)\n");
    return;
  }
  D3D12_FEATURE_DATA_D3D12_OPTIONS12 options12{};
  if (FAILED(g_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &options12, sizeof options12)) ||
      !options12.EnhancedBarriersSupported) {
    std::printf("(no enhanced barriers on this device: the pass not run)\n");
    g_device->Release();
    return;
  }
  const auto saved = gpu::present::present_hooks();
  auto present = saved;
  present.host_device = [] { return g_device; };
  present.host_compile = compile;
  present.shows_wrote = [](usize, ID3D12Resource*, const char*) { ++g_shown; };
  gpu::present::set_present_hooks(present);
  sh::SharpenHooks hooks;
  hooks.host_list_commands = [](const gpu::list::HostList*) { return g_list; };
  hooks.host_list_keep = [](const gpu::list::HostList*, ID3D12Resource* r) {
    r->AddRef();
    if (g_kept != nullptr) g_kept->Release();
    g_kept = r;
  };
  hooks.cardzones_own = [](const gpu::list::HostList*, const char* what) {
    if (std::string_view(what) == "layer: NIS sharpening of DLSS's picture") ++g_zones;
  };
  hooks.dlss_upscaler = [] { return sh::kDlss; };
  sh::set_sharpen_hooks(hooks);

  constexpr u32 kW = 64, kH = 64;
  ID3D12CommandQueue* queue = nullptr;
  ID3D12CommandAllocator* allocator = nullptr;
  ID3D12DescriptorHeap* rtvs = nullptr;
  ID3D12Resource* output = nullptr;
  ID3D12Resource* back = nullptr;
  ID3D12Fence* fence = nullptr;
  D3D12_COMMAND_QUEUE_DESC q{};
  q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  D3D12_DESCRIPTOR_HEAP_DESC h{};
  h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  h.NumDescriptors = 1;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = kW;
  d.Height = kH;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  d.SampleDesc.Count = 1;
  d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  D3D12_HEAP_PROPERTIES readback{};
  readback.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC b{};
  b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  b.Width = u64{kW} * kH * 4;
  b.Height = 1;
  b.DepthOrArraySize = 1;
  b.MipLevels = 1;
  b.SampleDesc.Count = 1;
  b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  CHECK(SUCCEEDED(g_device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))) &&
        SUCCEEDED(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) &&
        SUCCEEDED(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr,
                                              IID_PPV_ARGS(&g_list))) &&
        SUCCEEDED(g_device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&rtvs))) &&
        SUCCEEDED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d,
                                                    D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr,
                                                    IID_PPV_ARGS(&output))) &&
        SUCCEEDED(g_device->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &b,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&back))) &&
        SUCCEEDED(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))));
  if (fence != nullptr) {
    // A soft edge, as an upscaler leaves one: dark grey on the left, light
    // grey on the right, a smooth step between x 24 and 40. (A hard step is
    // left as it is: NIS's ringing reduction keeps each pixel within its
    // neighbours.)
    const auto at = rtvs->GetCPUDescriptorHandleForHeapStart();
    g_device->CreateRenderTargetView(output, nullptr, at);
    for (u32 x = 0; x < kW; ++x) {
      const f32 t = std::clamp((static_cast<f32>(x) - 24.0f) / 16.0f, 0.0f, 1.0f);
      const f32 v = 0.3f + 0.4f * t * t * (3.0f - 2.0f * t);
      const f32 grey[4] = {v, v, v, 1.0f};
      const D3D12_RECT column = {static_cast<LONG>(x), 0, static_cast<LONG>(x + 1), kH};
      g_list->ClearRenderTargetView(at, grey, 1, &column);
    }
    D3D12_RESOURCE_BARRIER t{};
    t.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    t.Transition.pResource = output;
    t.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    t.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    t.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    g_list->ResourceBarrier(1, &t);

    // The title's output in the unordered access layout, as DLSS leaves it.
    sh::ask(1.0);
    gpu::draw::State state;
    state.host_pipeline = 7;
    const auto* list = reinterpret_cast<const gpu::list::HostList*>(&g_zones);
    sh::record(list, state, output, false);
    CHECK(sh::detail::given_up().empty());
    if (!sh::detail::given_up().empty()) std::printf("given up: %s\n", sh::detail::given_up().c_str());
    CHECK(g_zones == 1);
    CHECK(g_shown == 2);
    CHECK(g_kept != nullptr && g_kept != output);
    CHECK(state.host_pipeline == 0);  // the title's state set again
    CHECK(sh::status() == "NVIDIA Image Scaling on DLSS's picture (SDR).");

    t.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    t.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    g_list->ResourceBarrier(1, &t);
    D3D12_TEXTURE_COPY_LOCATION to{};
    to.pResource = back;
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, kW, kH, 1, kW * 4};
    D3D12_TEXTURE_COPY_LOCATION from{};
    from.pResource = output;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    g_list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    CHECK(SUCCEEDED(g_list->Close()));
    ID3D12CommandList* lists[1] = {g_list};
    queue->ExecuteCommandLists(1, lists);
    queue->Signal(fence, 1);
    while (fence->GetCompletedValue() < 1) Sleep(1);
    CHECK(SUCCEEDED(g_device->GetDeviceRemovedReason()));
    void* p = nullptr;
    if (SUCCEEDED(back->Map(0, nullptr, &p))) {
      const u8* px = static_cast<const u8*>(p);
      const auto red = [&](u32 x, u32 y) { return int{px[(usize{y} * kW + x) * 4]}; };
      const int dark8 = red(4, 32), light8 = red(60, 32);
      // Far from the edge: unchanged.
      CHECK(dark8 >= 76 && dark8 <= 77);
      CHECK(light8 >= 178 && light8 <= 179);
      // Along the step: the contrast raised, darker on the dark side and
      // lighter on the light one.
      std::printf("row:");
      for (u32 x = 20; x < 44; ++x) std::printf(" %d", red(x, 32));
      std::printf("\n");
      const auto before = [](u32 x) {
        const f32 t = std::clamp((static_cast<f32>(x) - 24.0f) / 16.0f, 0.0f, 1.0f);
        return static_cast<int>(std::lround((0.3f + 0.4f * t * t * (3.0f - 2.0f * t)) * 255.0f));
      };
      int dark_side = 0, light_side = 0;
      for (u32 x = 25; x < 30; ++x) {
        CHECK(red(x, 32) <= before(x));
        dark_side += before(x) - red(x, 32);
      }
      for (u32 x = 35; x < 40; ++x) {
        CHECK(red(x, 32) >= before(x));
        light_side += red(x, 32) - before(x);
      }
      CHECK(dark_side >= 4);
      CHECK(light_side >= 3);
      back->Unmap(0, nullptr);
    }
  }
  sh::ask(0.0);
  sh::set_sharpen_hooks({});
  gpu::present::set_present_hooks(saved);
  for (IUnknown* u : std::initializer_list<IUnknown*>{g_kept, fence, back, output, rtvs, g_list, allocator, queue})
    if (u != nullptr) u->Release();
  g_kept = nullptr;
  g_list = nullptr;
}
