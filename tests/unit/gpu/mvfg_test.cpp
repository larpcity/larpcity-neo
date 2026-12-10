// The layer's own frame generation (mvfg.rs): its rules switches, formats and
// sizes, and the passes run on the host's device (D3DCompile from the
// system's d3dcompiler_47.dll standing in for the host's compiler).
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/present_hooks.h"

using namespace larp;
namespace mv = larp::gpu::mvfg;

namespace {

ID3D12Device* g_device = nullptr;

bool device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
}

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
  const HRESULT hr = compiler()(source.data(), source.size(), "larp", nullptr, nullptr, entry, target, 0, 0, &code,
                                &errors);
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

constexpr u32 kW = 64, kH = 32;

// A queue, a list and the means to run it and read textures back.
struct Gpu {
  ID3D12CommandQueue* queue = nullptr;
  ID3D12CommandAllocator* allocator = nullptr;
  ID3D12GraphicsCommandList* list = nullptr;
  ID3D12Fence* fence = nullptr;
  ID3D12DescriptorHeap* rtvs = nullptr;
  u64 value = 0;
  std::vector<ID3D12Resource*> kept;

  bool open() {
    D3D12_COMMAND_QUEUE_DESC q{};
    q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    D3D12_DESCRIPTOR_HEAP_DESC h{};
    h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    h.NumDescriptors = 8;
    return SUCCEEDED(g_device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))) &&
           SUCCEEDED(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) &&
           SUCCEEDED(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr,
                                                 IID_PPV_ARGS(&list))) &&
           SUCCEEDED(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) &&
           SUCCEEDED(g_device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&rtvs)));
  }
  ~Gpu() {
    for (auto* r : kept) r->Release();
    for (IUnknown* u : std::initializer_list<IUnknown*>{rtvs, fence, list, allocator, queue})
      if (u != nullptr) u->Release();
  }
  bool run() {
    if (FAILED(list->Close())) return false;
    ID3D12CommandList* lists[1] = {list};
    queue->ExecuteCommandLists(1, lists);
    queue->Signal(fence, ++value);
    while (fence->GetCompletedValue() < value) Sleep(1);
    return SUCCEEDED(allocator->Reset()) && SUCCEEDED(list->Reset(allocator, nullptr));
  }
  ID3D12Resource* texture(DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = kW;
    d.Height = kH;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = format;
    d.SampleDesc.Count = 1;
    d.Flags = flags;
    ID3D12Resource* r = nullptr;
    if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r))))
      return nullptr;
    kept.push_back(r);
    return r;
  }
  static D3D12_RESOURCE_BARRIER move(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    return b;
  }
  // Clears render target `r` (resting as a shader's read outside the pixel
  // stage) to `rgba`, recorded on the list.
  void fill(ID3D12Resource* r, std::array<f32, 4> rgba) {
    auto at = rtvs->GetCPUDescriptorHandleForHeapStart();
    g_device->CreateRenderTargetView(r, nullptr, at);
    const auto in = move(r, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
    list->ResourceBarrier(1, &in);
    list->ClearRenderTargetView(at, rgba.data(), 0, nullptr);
    const auto out = move(r, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    list->ResourceBarrier(1, &out);
  }
  // The texels of RGBA8 texture `r`, resting in unordered access.
  std::vector<u32> read(ID3D12Resource* r) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = u64{kW} * kH * 4;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* back = nullptr;
    if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&back))))
      return {};
    const auto in = move(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &in);
    D3D12_TEXTURE_COPY_LOCATION to{};
    to.pResource = back;
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, kW, kH, 1, kW * 4};
    D3D12_TEXTURE_COPY_LOCATION from{};
    from.pResource = r;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    const auto out = move(r, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list->ResourceBarrier(1, &out);
    std::vector<u32> texels;
    if (run()) {
      void* p = nullptr;
      if (SUCCEEDED(back->Map(0, nullptr, &p))) {
        texels.resize(usize{kW} * kH);
        std::memcpy(texels.data(), p, texels.size() * 4);
        back->Unmap(0, nullptr);
      }
    }
    back->Release();
    return texels;
  }
};

// Whether every texel is `rgba` within `slack` per channel.
bool all_near(const std::vector<u32>& texels, u32 rgba, int slack) {
  if (texels.empty()) return false;
  for (const u32 t : texels)
    for (int c = 0; c < 4; ++c) {
      const int a = static_cast<int>((t >> (8 * c)) & 0xff), b = static_cast<int>((rgba >> (8 * c)) & 0xff);
      if (a - b > slack || b - a > slack) return false;
    }
  return true;
}

}  // namespace

TEST(gpu_mvfg_switches_formats_and_sizes_as_the_rust) {
  CHECK(mv::switch_flags("") == 0);
  CHECK(mv::switch_flags("nogap") == 8);
  CHECK(mv::switch_flags(" nogap , mvflip,bogus,") == (8u | 256u));
  CHECK(mv::switch_flags("noedge,noshade,nocore,noboth") == (16u | 32u | 64u | 128u));
  CHECK(mv::switch_flags("nofringe") == 0x8000'0000u);
  // str::trim's whitespace is Unicode's (a no-break space here).
  CHECK(mv::switch_flags("\xc2\xa0nogap") == 8);
  CHECK(mv::switch_flags("NOGAP") == 0);

  CHECK(mv::read_format(DXGI_FORMAT_D32_FLOAT) == DXGI_FORMAT_R32_FLOAT);
  CHECK(mv::read_format(DXGI_FORMAT_R32_TYPELESS) == DXGI_FORMAT_R32_FLOAT);
  CHECK(mv::read_format(DXGI_FORMAT_D32_FLOAT_S8X24_UINT) == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS);
  CHECK(mv::read_format(DXGI_FORMAT_D24_UNORM_S8_UINT) == DXGI_FORMAT_R24_UNORM_X8_TYPELESS);
  CHECK(mv::read_format(DXGI_FORMAT_D16_UNORM) == DXGI_FORMAT_R16_UNORM);
  CHECK(mv::read_format(DXGI_FORMAT_R16G16_TYPELESS) == DXGI_FORMAT_R16G16_FLOAT);
  CHECK(mv::read_format(DXGI_FORMAT_R16G16B16A16_TYPELESS) == DXGI_FORMAT_R16G16B16A16_FLOAT);
  CHECK(mv::read_format(DXGI_FORMAT_R10G10B10A2_TYPELESS) == DXGI_FORMAT_R10G10B10A2_UNORM);
  CHECK(mv::read_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
  CHECK(mv::write_format(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) == DXGI_FORMAT_R8G8B8A8_UNORM);
  CHECK(mv::write_format(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) == DXGI_FORMAT_B8G8R8A8_UNORM);
  CHECK(mv::write_format(DXGI_FORMAT_B8G8R8A8_TYPELESS) == DXGI_FORMAT_B8G8R8A8_UNORM);
  CHECK(mv::write_format(DXGI_FORMAT_R16G16B16A16_FLOAT) == DXGI_FORMAT_R16G16B16A16_FLOAT);

  const auto levels = mv::level_sizes({1920, 1080});
  constexpr std::array<std::array<u32, 2>, 7> want = {
      {{1920, 1080}, {960, 540}, {480, 270}, {240, 135}, {120, 68}, {60, 34}, {30, 17}}};
  CHECK(levels == want);
  for (const auto& s : mv::level_sizes({1, 1})) CHECK(s == (std::array<u32, 2>{1, 1}));
  CHECK(mv::level_sizes({0, 3})[1] == (std::array<u32, 2>{1, 2}));
  // 8 * 1280 * 720 * 2 + 1280 * 720 * 4 + 4 * 1920 * 1080.
  CHECK(mv::context_memory({1920, 1080}, {1280, 720}) == 26'726'400);
  CHECK(mv::context_memory({0, 0}, {0, 0}) == 4);
}

TEST(gpu_mvfg_generates_and_puts_the_interface_back_on_the_host_device) {
  if (!device() || compiler() == nullptr) {
    std::printf("(no host D3D12 device or D3DCompile: the passes not run)\n");
    return;
  }
  const auto saved = gpu::present::present_hooks();
  auto hooks = saved;
  hooks.host_device = [] { return g_device; };
  hooks.host_compile = compile;
  gpu::present::set_present_hooks(hooks);

  Gpu gpu;
  CHECK(gpu.open());
  constexpr auto kRt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
  auto* picture = gpu.texture(DXGI_FORMAT_R8G8B8A8_UNORM, kRt, kRead);
  auto* depth = gpu.texture(DXGI_FORMAT_R32_FLOAT, kRt, kRead);
  auto* vectors = gpu.texture(DXGI_FORMAT_R16G16_FLOAT, kRt, kRead);
  std::array<ID3D12Resource*, 2> outputs = {
      gpu.texture(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
      gpu.texture(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
  CHECK(picture != nullptr && depth != nullptr && vectors != nullptr && outputs[0] != nullptr && outputs[1] != nullptr);

  auto context = mv::Context::make({kW, kH}, DXGI_FORMAT_R8G8B8A8_UNORM, {kW, kH});
  if (!context) std::printf("%s\n", context.error().c_str());
  CHECK(context.has_value());
  if (context) {
    mv::Context& c = **context;
    CHECK(c.memory() == mv::context_memory({kW, kH}, {kW, kH}));
    CHECK(mv::interface_ready());
    mv::Frame f;
    f.depth = depth;
    f.vectors = vectors;
    f.picture = picture;
    f.outputs = outputs;
    f.size = {kW, kH};
    f.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    f.render = {kW, kH};
    f.vectors_scale = {1, 1};
    f.planes = {0.1f, 1000.0f};

    // A frame that does not fit is refused.
    mv::Frame big = f;
    big.render = {kW + 1, kH};
    const auto refused = c.generate(gpu.list, big);
    CHECK(!refused && refused.error() == "the frame (64x32 format 28, render 65x32) does not fit the context");
    // No outputs: nothing to do.
    mv::Frame none = f;
    none.outputs = {};
    CHECK(c.generate(gpu.list, none).has_value());

    constexpr u32 kRed = 0xff00'00ff, kBlue = 0xffff'0000, kGreen = 0xff00'ff00;
    // The first frame has none before: the generated frames are the picture.
    gpu.fill(picture, {1, 0, 0, 1});
    gpu.fill(depth, {0.5f, 0, 0, 0});
    gpu.fill(vectors, {0, 0, 0, 0});
    CHECK(c.generate(gpu.list, f).has_value());
    CHECK(gpu.run());
    CHECK(all_near(gpu.read(outputs[0]), kRed, 0));
    CHECK(all_near(gpu.read(outputs[1]), kRed, 0));

    // The same still picture again: every pass runs, and what stands still
    // is generated as it is.
    gpu.fill(picture, {1, 0, 0, 1});
    CHECK(c.generate(gpu.list, f).has_value());
    CHECK(gpu.run());
    CHECK(all_near(gpu.read(outputs[0]), kRed, 1));
    CHECK(all_near(gpu.read(outputs[1]), kRed, 1));

    // A reset shows the new picture as it is.
    gpu.fill(picture, {0, 0, 1, 1});
    mv::Frame reset = f;
    reset.reset = true;
    CHECK(c.generate(gpu.list, reset).has_value());
    CHECK(gpu.run());
    CHECK(all_near(gpu.read(outputs[0]), kBlue, 0));
    CHECK(all_near(gpu.read(outputs[1]), kBlue, 0));

    // The interface: where the picture and the one without it differ, the
    // picture's; where they are alike, the frame is left as it was.
    auto* hudless = gpu.texture(DXGI_FORMAT_R8G8B8A8_UNORM, kRt, kRead);
    gpu.fill(picture, {0, 1, 0, 1});
    gpu.fill(hudless, {0, 1, 0, 1});
    CHECK(mv::put_interface(gpu.list, picture, hudless, std::span(outputs).first(1), {kW, kH},
                        DXGI_FORMAT_R8G8B8A8_UNORM)
              .has_value());
    CHECK(gpu.run());
    CHECK(all_near(gpu.read(outputs[0]), kBlue, 0));
    gpu.fill(hudless, {1, 0, 0, 1});
    CHECK(mv::put_interface(gpu.list, picture, hudless, outputs, {kW, kH}, DXGI_FORMAT_R8G8B8A8_UNORM).has_value());
    CHECK(gpu.run());
    CHECK(all_near(gpu.read(outputs[0]), kGreen, 0));
    CHECK(all_near(gpu.read(outputs[1]), kGreen, 0));
    // Pictures of different sizes are refused.
    auto* other = gpu.texture(DXGI_FORMAT_R32_FLOAT, kRt, kRead);
    const auto differ = mv::put_interface(gpu.list, picture, other, outputs, {kW, kH}, DXGI_FORMAT_R8G8B8A8_UNORM);
    CHECK(!differ && differ.error() ==
                         "the picture (64x32 format 28) and the one without the interface (64x32 format 41) differ");
  }
  gpu::present::set_present_hooks(saved);
}
