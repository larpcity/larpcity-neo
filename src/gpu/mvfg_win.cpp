// larp-gpu mvfg.rs: the layer's own frame generation (see mvfg.h).
#include "larp/gpu/mvfg.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/residency.h"
#include "larp/gpu/root.h"

// The shader source, src/gpu/mvfg.hlsl (cmake/Embed.cmake).
extern "C" const unsigned char larp_mvfg_hlsl[];
extern "C" const larp::usize larp_mvfg_hlsl_size;

namespace larp::gpu::mvfg {
namespace {

constexpr std::string_view kModule = "larp_gpu::mvfg";

std::string_view source() noexcept {
  return {reinterpret_cast<const char*>(larp_mvfg_hlsl), larp_mvfg_hlsl_size};
}

// The windows crate's Error's Display of a failed call (From<HRESULT>).
std::string error(HRESULT hr) { return host::error_text(host::error_from_thread(static_cast<i32>(hr))); }

ID3D12Device* host_device() {
  const auto device = present::present_hooks().host_device;
  return device != nullptr ? device() : nullptr;
}

u32 switches() {
  static const u32 flags = [] {
    const auto list = env::var(L"LARP_MVFG_OFF");
    if (!list) return 0u;
    const u32 f = switch_flags(*list);
    if (f != 0)
      log_text(Level::Info, kModule,
               std::format("MVFG frame generation: rules off by LARP_MVFG_OFF={} flags={:#x}", *list, f));
    return f;
  }();
  return flags;
}

// A reference of ours.
template <class T>
struct Ref {
  T* p = nullptr;
  Ref() = default;
  explicit Ref(T* adopt) noexcept : p(adopt) {}
  Ref(const Ref& o) noexcept : p(o.p) {
    if (p != nullptr) p->AddRef();
  }
  Ref& operator=(Ref o) noexcept {
    std::swap(p, o.p);
    return *this;
  }
  ~Ref() {
    if (p != nullptr) p->Release();
  }
  T* get() const noexcept { return p; }
  explicit operator bool() const noexcept { return p != nullptr; }
};

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                                  D3D12_RESOURCE_STATES after) noexcept {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  b.Transition.pResource = resource;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = before;
  b.Transition.StateAfter = after;
  return b;
}

D3D12_RESOURCE_BARRIER all_uav() noexcept {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  b.UAV.pResource = nullptr;
  return b;
}

// The root signature, the pipelines and the heap, made once for the run.
struct Shared {
  ID3D12RootSignature* root = nullptr;
  std::vector<ID3D12PipelineState*> pipelines;
  ID3D12DescriptorHeap* views = nullptr;
  usize cpu = 0;
  u64 gpu = 0;
  u32 step = 0;
  std::atomic<u32> next{0};
};

std::expected<Shared*, std::string> make_shared(ID3D12Device* device) {
  const auto range = [](D3D12_DESCRIPTOR_RANGE_TYPE kind, u32 count, u32 at) {
    D3D12_DESCRIPTOR_RANGE r{};
    r.RangeType = kind;
    r.NumDescriptors = count;
    r.BaseShaderRegister = 0;
    r.RegisterSpace = 0;
    r.OffsetInDescriptorsFromTableStart = at;
    return r;
  };
  const D3D12_DESCRIPTOR_RANGE ranges[2] = {range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kSrvs, 0),
                                            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kTable - kSrvs, kSrvs)};
  D3D12_ROOT_PARAMETER params[2]{};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[0].Constants = {0, 0, kConstants};
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable = {2, ranges};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_STATIC_SAMPLER_DESC sampler{};
  sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  sampler.MaxLOD = std::numeric_limits<f32>::max();
  sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC desc{};
  desc.NumParameters = 2;
  desc.pParameters = params;
  desc.NumStaticSamplers = 1;
  desc.pStaticSamplers = &sampler;
  desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

  // The host's D3D12SerializeRootSignature (root.h).
  ID3DBlob* blob = nullptr;
  HRESULT hr = root::serialize(reinterpret_cast<const root::Desc*>(&desc), D3D_ROOT_SIGNATURE_VERSION_1,
                               reinterpret_cast<void**>(&blob), nullptr);
  if (FAILED(hr)) return std::unexpected(std::format("its root signature ({})", error(hr)));
  if (blob == nullptr) return std::unexpected(std::string("its root signature (no blob)"));
  Ref<ID3D12RootSignature> root;
  hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root.p));
  blob->Release();
  if (FAILED(hr)) return std::unexpected(std::format("its root signature ({})", error(hr)));
  const auto kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  D3D12_DESCRIPTOR_HEAP_DESC heap{};
  heap.Type = kind;
  heap.NumDescriptors = kTable * kTables;
  heap.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  Ref<ID3D12DescriptorHeap> views;
  hr = device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&views.p));
  if (FAILED(hr)) return std::unexpected(std::format("its heap ({})", error(hr)));

  const auto compile = present::present_hooks().host_compile;
  const auto started = std::chrono::steady_clock::now();
  std::vector<Ref<ID3D12PipelineState>> pipelines;
  pipelines.reserve(kPasses);
  for (usize pass = 0; pass < kPasses; ++pass) {
    const std::string text = std::format("#define PASS {}\n{}", pass, source());
    const auto code = compile != nullptr ? compile(text, "main", "cs_5_1") : std::nullopt;
    if (!code) return std::unexpected(std::format("its pass {} did not compile", pass));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
    pso.pRootSignature = root.get();
    pso.CS = {code->data(), code->size()};
    Ref<ID3D12PipelineState> made;
    hr = device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&made.p));
    if (FAILED(hr)) return std::unexpected(std::format("its pass {}'s pipeline ({})", pass, error(hr)));
    pipelines.push_back(made);
  }
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started);
  log_text(Level::Info, kModule,
           std::format("MVFG frame generation: {} passes compiled ms={}", kPasses, static_cast<u64>(ms.count())));

  // Kept for the run.
  auto* shared = new Shared;
  shared->cpu = views.get()->GetCPUDescriptorHandleForHeapStart().ptr;
  shared->gpu = views.get()->GetGPUDescriptorHandleForHeapStart().ptr;
  shared->step = device->GetDescriptorHandleIncrementSize(kind);
  std::swap(shared->views, views.p);
  std::swap(shared->root, root.p);
  for (auto& p : pipelines) shared->pipelines.push_back(std::exchange(p.p, nullptr));
  return shared;
}

std::expected<Shared*, std::string> shared(ID3D12Device* device) {
  static const std::expected<Shared*, std::string> made = make_shared(device);
  return made;
}

D3D12_HEAP_PROPERTIES heap_default() noexcept {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  return heap;
}

std::expected<Ref<ID3D12Resource>, std::string> make_resource(const D3D12_RESOURCE_DESC& desc,
                                                              D3D12_RESOURCE_STATES state, std::string_view what) {
  ID3D12Device* const device = host_device();
  if (device == nullptr) return std::unexpected(std::string("no host device"));
  const D3D12_HEAP_PROPERTIES heap = heap_default();
  Ref<ID3D12Resource> made;
  const HRESULT hr =
      device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&made.p));
  if (FAILED(hr)) return std::unexpected(std::format("{} could not be made ({})", what, error(hr)));
  if (!made) return std::unexpected(std::format("{} could not be made", what));
  hostmem::committed(hostmem::Pool::FrameGen, heap, made.get());
  residency::set_resource(device, made.get(), residency::Priority::Critical);
  return made;
}

D3D12_RESOURCE_DESC texture_desc(std::array<u32, 2> size, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags) noexcept {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = std::max(size[0], 1u);
  d.Height = std::max(size[1], 1u);
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = format;
  d.SampleDesc = {1, 0};
  d.Flags = flags;
  return d;
}

// The state our history copies rest in: a shader's read outside the pixel
// stage, as the inputs.
constexpr D3D12_RESOURCE_STATES kHistoryRest = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

DXGI_FORMAT fmt(u32 f) noexcept { return static_cast<DXGI_FORMAT>(f); }

void srv(ID3D12Device* device, ID3D12Resource* resource, u32 format, D3D12_CPU_DESCRIPTOR_HANDLE at) {
  D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
  desc.Format = fmt(read_format(format));
  desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  desc.Texture2D.MostDetailedMip = 0;
  desc.Texture2D.MipLevels = 1;
  device->CreateShaderResourceView(resource, &desc, at);
}

void uav_tex(ID3D12Device* device, ID3D12Resource* resource, u32 format, D3D12_CPU_DESCRIPTOR_HANDLE at) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
  desc.Format = fmt(format);
  desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  desc.Texture2D = {0, 0};
  device->CreateUnorderedAccessView(resource, nullptr, &desc, at);
}

u32 format_of(ID3D12Resource* r) { return static_cast<u32>(r->GetDesc().Format); }

}  // namespace

u32 switch_flags(std::string_view list) noexcept {
  u32 flags = 0;
  while (true) {
    const usize comma = list.find(',');
    const std::string_view name = switches::detail::trimmed(list.substr(0, comma));
    if (name == "nogap") flags |= 8;
    else if (name == "noedge") flags |= 16;
    else if (name == "noshade") flags |= 32;
    else if (name == "nocore") flags |= 64;
    else if (name == "noboth") flags |= 128;
    else if (name == "mvflip") flags |= 256;
    else if (name == "nofringe") flags |= 0x8000'0000u;
    if (comma == std::string_view::npos) break;
    list.remove_prefix(comma + 1);
  }
  return flags;
}

u32 read_format(u32 format) noexcept {
  switch (fmt(format)) {
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_TYPELESS: return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32G8X24_TYPELESS: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24G8_TYPELESS: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_TYPELESS: return DXGI_FORMAT_R16_UNORM;
    case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
    default: return format;
  }
}

u32 write_format(u32 format) noexcept {
  const u32 read = read_format(format);
  switch (fmt(read)) {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM;
    default: return read;
  }
}

std::array<std::array<u32, 2>, kLevels + 1> level_sizes(std::array<u32, 2> render) noexcept {
  std::array<std::array<u32, 2>, kLevels + 1> out{};
  auto s = render;
  for (usize l = 0; l <= kLevels; ++l) {
    if (l > 0) s = {std::max((s[0] + 1) / 2, 1u), std::max((s[1] + 1) / 2, 1u)};
    out[l] = s;
  }
  return out;
}

u64 context_memory(std::array<u32, 2> size, std::array<u32, 2> render) noexcept {
  const u64 elements = u64{std::max(render[0], 1u)} * std::max(render[1], 1u);
  return 8 * u64{render[0]} * render[1] * 2 + elements * 4 + 4 * u64{size[0]} * size[1];
}

// The frame before: our copies of its picture, depth and motion vectors, the
// part of the latter in use and their scale; `valid` once a generation has
// copied them.
struct History {
  Ref<ID3D12Resource> picture;
  Ref<ID3D12Resource> depth;
  Ref<ID3D12Resource> vectors;
  std::array<u32, 2> render{};
  std::array<f32, 2> vectors_scale{};
  bool valid = false;
};

struct Context::State {
  std::array<u32, 2> size{};
  u32 format = 0;
  std::array<u32, 2> render{};
  Ref<ID3D12Resource> dilated;
  Ref<ID3D12Resource> keys;
  std::vector<Ref<ID3D12Resource>> levels;
  std::array<std::array<u32, 2>, kLevels + 1> level_size{};
  std::mutex history_lock;
  History history;
  u64 memory = 0;
};

Context::Context(std::unique_ptr<State> state) noexcept : state_(std::move(state)) {}
Context::~Context() = default;
u64 Context::memory() const noexcept { return state_->memory; }

std::expected<std::unique_ptr<Context>, std::string> Context::make(std::array<u32, 2> size, u32 format,
                                                                   std::array<u32, 2> render) {
  ID3D12Device* const device = host_device();
  if (device == nullptr) return std::unexpected(std::string("no host device"));
  if (auto s = shared(device); !s) return std::unexpected(s.error());
  const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  const auto state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  auto st = std::make_unique<State>();
  st->size = size;
  st->format = format;
  st->render = render;
  auto dilated = make_resource(texture_desc(render, DXGI_FORMAT_R16G16B16A16_FLOAT, uav), state, "the dilated motion");
  if (!dilated) return std::unexpected(dilated.error());
  st->dilated = *dilated;
  const u64 elements = u64{std::max(render[0], 1u)} * std::max(render[1], 1u);
  D3D12_RESOURCE_DESC keys{};
  keys.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  keys.Width = elements * 4;
  keys.Height = 1;
  keys.DepthOrArraySize = 1;
  keys.MipLevels = 1;
  keys.Format = DXGI_FORMAT_UNKNOWN;
  keys.SampleDesc = {1, 0};
  keys.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  keys.Flags = uav;
  auto k = make_resource(keys, state, "the scatter keys");
  if (!k) return std::unexpected(k.error());
  st->keys = *k;
  st->level_size = level_sizes(render);
  for (const auto& s : st->level_size) {
    auto level = make_resource(texture_desc(s, DXGI_FORMAT_R16G16B16A16_FLOAT, uav), state, "a motion level");
    if (!level) return std::unexpected(level.error());
    st->levels.push_back(*level);
  }
  auto picture = make_resource(texture_desc(size, fmt(format), D3D12_RESOURCE_FLAG_NONE), kHistoryRest,
                               "the picture before");
  if (!picture) return std::unexpected(picture.error());
  st->history.picture = *picture;
  st->memory = context_memory(size, render);
  return std::unique_ptr<Context>(new Context(std::move(st)));
}

std::expected<void, std::string> Context::generate(ID3D12GraphicsCommandList* list, const Frame& f) {
  ID3D12Device* const device = host_device();
  if (device == nullptr) return std::unexpected(std::string("no host device"));
  const auto made = shared(device);
  if (!made) return std::unexpected(made.error());
  Shared& sh = **made;
  State& st = *state_;
  if (f.size != st.size || f.format != st.format || f.render[0] > st.render[0] || f.render[1] > st.render[1])
    return std::unexpected(std::format("the frame ({}x{} format {}, render {}x{}) does not fit the context", f.size[0],
                                       f.size[1], f.format, f.render[0], f.render[1]));
  const usize count = std::min<usize>(f.outputs.size(), kMost);
  if (count == 0) return {};
  const std::lock_guard guard(st.history_lock);
  History& history = st.history;
  // Our copies of the frame's depth and motion vectors for the next
  // generation: like the inputs, made again when theirs change.
  const auto like = [](ID3D12Resource* r) {
    D3D12_RESOURCE_DESC d = r->GetDesc();
    d.Alignment = 0;
    d.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    return d;
  };
  const auto fits = [](const Ref<ID3D12Resource>& ours, ID3D12Resource* theirs) {
    if (!ours) return false;
    const D3D12_RESOURCE_DESC a = ours.get()->GetDesc();
    const D3D12_RESOURCE_DESC b = theirs->GetDesc();
    return a.Width == b.Width && a.Height == b.Height && a.Format == b.Format;
  };
  if (!fits(history.depth, f.depth) || !fits(history.vectors, f.vectors)) {
    auto depth = make_resource(like(f.depth), kHistoryRest, "the depth before");
    if (!depth) return std::unexpected(depth.error());
    history.depth = *depth;
    auto vectors = make_resource(like(f.vectors), kHistoryRest, "the motion vectors before");
    if (!vectors) return std::unexpected(vectors.error());
    history.vectors = *vectors;
    history.valid = false;
  }
  if (!history.depth || !history.vectors) return std::unexpected(std::string("no copies of the frame before"));
  ID3D12Resource* const depth_a = history.depth.get();
  ID3D12Resource* const vectors_a = history.vectors.get();
  const bool show_b = !history.valid || f.reset;
  u32 flags = switches();
  if (f.depth_inverted) flags |= kDepthInverted;
  if (read_format(f.format) == DXGI_FORMAT_R16G16B16A16_FLOAT) flags |= kHdr;
  if (show_b) flags |= kShowB;
  const auto a_render = history.valid ? history.render : f.render;
  const auto a_scale = history.valid ? history.vectors_scale : f.vectors_scale;
  Constants base;
  base.rsz = {std::max(f.render[0], 1u), std::max(f.render[1], 1u)};
  base.rsz_a = {std::max(a_render[0], 1u), std::max(a_render[1], 1u)};
  base.osz = f.size;
  base.vscale = f.vectors_scale;
  base.vscale_a = a_scale;
  base.t = 0.5f;
  base.level = 0;
  base.flags = flags;
  base.near_plane = f.planes[0];
  base.far_plane = f.planes[1];

  // The tables: one per generated frame, alike but for the output.
  const u32 first = sh.next.fetch_add(static_cast<u32>(count), std::memory_order_relaxed);
  std::vector<D3D12_GPU_DESCRIPTOR_HANDLE> tables;
  tables.reserve(count);
  for (usize k = 0; k < count; ++k) {
    const u32 slot = (first + static_cast<u32>(k)) % kTables * kTable;
    const auto cpu = [&](u32 at) { return D3D12_CPU_DESCRIPTOR_HANDLE{sh.cpu + usize{(slot + at) * sh.step}}; };
    srv(device, history.picture.get(), f.format, cpu(0));
    srv(device, f.picture, f.format, cpu(1));
    srv(device, f.depth, format_of(f.depth), cpu(2));
    srv(device, f.vectors, format_of(f.vectors), cpu(3));
    srv(device, depth_a, format_of(depth_a), cpu(4));
    srv(device, vectors_a, format_of(vectors_a), cpu(5));
    uav_tex(device, st.dilated.get(), DXGI_FORMAT_R16G16B16A16_FLOAT, cpu(6));
    D3D12_UNORDERED_ACCESS_VIEW_DESC keys{};
    keys.Format = DXGI_FORMAT_R32_UINT;
    keys.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    keys.Buffer.FirstElement = 0;
    keys.Buffer.NumElements = std::max(st.render[0], 1u) * std::max(st.render[1], 1u);
    device->CreateUnorderedAccessView(st.keys.get(), nullptr, &keys, cpu(7));
    for (usize l = 0; l < st.levels.size(); ++l)
      uav_tex(device, st.levels[l].get(), DXGI_FORMAT_R16G16B16A16_FLOAT, cpu(8 + static_cast<u32>(l)));
    uav_tex(device, f.outputs[k], write_format(f.format), cpu(15));
    tables.push_back(D3D12_GPU_DESCRIPTOR_HANDLE{sh.gpu + u64{slot * sh.step}});
  }

  const D3D12_RESOURCE_BARRIER uav = all_uav();
  const auto dispatch = [&](usize pass, D3D12_GPU_DESCRIPTOR_HANDLE table, const Constants& c,
                            std::array<u32, 2> size) {
    list->SetPipelineState(sh.pipelines[pass]);
    list->SetComputeRoot32BitConstants(0, kConstants, &c, 0);
    list->SetComputeRootDescriptorTable(1, table);
    list->Dispatch((size[0] + 7) / 8, (size[1] + 7) / 8, 1);
    list->ResourceBarrier(1, &uav);
  };
  ID3D12DescriptorHeap* const heaps[1] = {sh.views};
  list->SetDescriptorHeaps(1, heaps);
  list->SetComputeRootSignature(sh.root);
  if (!show_b) dispatch(kPrep, tables[0], base, f.render);
  for (usize k = 0; k < tables.size(); ++k) {
    Constants c = base;
    c.t = static_cast<f32>(k + 1) / static_cast<f32>(count + 1);
    if (!show_b) {
      dispatch(kClear, tables[k], c, f.render);
      dispatch(kKeys, tables[k], c, f.render);
      dispatch(kScatter, tables[k], c, f.render);
      for (usize l = 0; l < kLevels; ++l) {
        c.level = static_cast<u32>(l);
        dispatch(kDown, tables[k], c, st.level_size[l + 1]);
      }
      for (usize l = kLevels; l-- > 0;) {
        c.level = static_cast<u32>(l);
        dispatch(kUp, tables[k], c, st.level_size[l]);
      }
      c.level = 0;
    }
    dispatch(kResolve, tables[k], c, f.size);
  }
  // This frame becomes the frame before.
  const auto copy = [&](ID3D12Resource* from, ID3D12Resource* to) {
    const D3D12_RESOURCE_BARRIER before[2] = {
        transition(from, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
        transition(to, kHistoryRest, D3D12_RESOURCE_STATE_COPY_DEST)};
    list->ResourceBarrier(2, before);
    list->CopyResource(to, from);
    const D3D12_RESOURCE_BARRIER after[2] = {
        transition(from, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
        transition(to, D3D12_RESOURCE_STATE_COPY_DEST, kHistoryRest)};
    list->ResourceBarrier(2, after);
  };
  copy(f.picture, history.picture.get());
  copy(f.depth, depth_a);
  copy(f.vectors, vectors_a);
  history.render = f.render;
  history.vectors_scale = f.vectors_scale;
  history.valid = true;
  return {};
}

bool interface_ready() {
  ID3D12Device* const device = host_device();
  return device != nullptr && shared(device).has_value();
}

std::expected<void, std::string> put_interface(ID3D12GraphicsCommandList* list, ID3D12Resource* picture,
                                           ID3D12Resource* hudless, std::span<ID3D12Resource* const> outputs,
                                           std::array<u32, 2> size, u32 format) {
  ID3D12Device* const device = host_device();
  if (device == nullptr) return std::unexpected(std::string("no host device"));
  const auto made = shared(device);
  if (!made) return std::unexpected(made.error());
  Shared& sh = **made;
  const D3D12_RESOURCE_DESC a = picture->GetDesc();
  const D3D12_RESOURCE_DESC b = hudless->GetDesc();
  if (a.Width != b.Width || a.Height != b.Height ||
      read_format(static_cast<u32>(a.Format)) != read_format(static_cast<u32>(b.Format)))
    return std::unexpected(std::format(
        "the picture ({}x{} format {}) and the one without the interface ({}x{} format {}) differ", a.Width, a.Height,
        static_cast<u32>(a.Format), b.Width, b.Height, static_cast<u32>(b.Format)));
  if (outputs.empty()) return {};
  u32 flags = 0;
  if (read_format(format) == DXGI_FORMAT_R16G16B16A16_FLOAT) flags |= kHdr;
  Constants constants;
  constants.osz = size;
  constants.flags = flags;
  // One table a frame: t0 the picture, t1 the one without the interface, u9
  // the frame; the pass reads no other.
  const u32 first = sh.next.fetch_add(static_cast<u32>(outputs.size()), std::memory_order_relaxed);
  std::vector<D3D12_GPU_DESCRIPTOR_HANDLE> tables;
  tables.reserve(outputs.size());
  for (usize k = 0; k < outputs.size(); ++k) {
    const u32 slot = (first + static_cast<u32>(k)) % kTables * kTable;
    const auto cpu = [&](u32 at) { return D3D12_CPU_DESCRIPTOR_HANDLE{sh.cpu + usize{(slot + at) * sh.step}}; };
    srv(device, picture, format, cpu(0));
    srv(device, hudless, format, cpu(1));
    uav_tex(device, outputs[k], write_format(format), cpu(15));
    tables.push_back(D3D12_GPU_DESCRIPTOR_HANDLE{sh.gpu + u64{slot * sh.step}});
  }
  const D3D12_RESOURCE_BARRIER uav = all_uav();
  // (the generator's writes to the frames finished before they are read here)
  list->ResourceBarrier(1, &uav);
  ID3D12DescriptorHeap* const heaps[1] = {sh.views};
  list->SetDescriptorHeaps(1, heaps);
  list->SetComputeRootSignature(sh.root);
  list->SetPipelineState(sh.pipelines[kInterface]);
  list->SetComputeRoot32BitConstants(0, kConstants, &constants, 0);
  for (const auto table : tables) {
    list->SetComputeRootDescriptorTable(1, table);
    list->Dispatch((size[0] + 7) / 8, (size[1] + 7) / 8, 1);
  }
  list->ResourceBarrier(1, &uav);
  return {};
}

}  // namespace larp::gpu::mvfg
