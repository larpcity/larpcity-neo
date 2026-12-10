// larp-gpu sharpen.rs: NVIDIA Image Scaling on DLSS's picture (see sharpen.h).
#include "larp/gpu/sharpen.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <mutex>
#include <optional>
#include <string_view>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/layouts.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/residency.h"
#include "larp/gpu/root.h"

// NIS's sources, src/gpu/nis (cmake/Embed.cmake).
extern "C" const unsigned char larp_nis_main[];
extern "C" const larp::usize larp_nis_main_size;
extern "C" const unsigned char larp_nis_scaler[];
extern "C" const larp::usize larp_nis_scaler_size;

namespace larp::gpu::sharpen {
namespace {

constexpr std::string_view kModule = "larp_gpu::sharpen";

SharpenHooks g_hooks;

// The strength asked for, 0 (off) to 1, as an f32's bits.
std::atomic<u32> g_asked{0};

// Why the pass was given up for the run.
std::mutex g_given_up_lock;
std::optional<std::string> g_given_up;
std::atomic<bool> g_gave_up{false};
// The frame of the last DLSS evaluation (record; 0: none yet) and whether it
// was HDR.
std::atomic<u64> g_last_dlss{0};
std::atomic<bool> g_hdr{false};
// Passes recorded; copies of the output made since the start.
std::atomic<u64> g_passes{0};
std::atomic<u64> g_made{0};

// The first subresource, as a barrier's range.
constexpr std::array<u32, 6> kFirst{};

void give_up(const std::string& why) {
  {
    const std::lock_guard guard(g_given_up_lock);
    if (g_given_up) return;
    g_given_up = why;
    g_gave_up.store(true, std::memory_order_release);
  }
  log_text(Level::Warn, kModule,
           std::format("sharpening: NVIDIA Image Scaling given up for the run; DLSS's picture is not sharpened: {}", why));
}

std::string error(HRESULT hr) { return host::error_text(host::error_from_thread(static_cast<i32>(hr))); }

std::string_view embedded(const unsigned char* bytes, usize size) {
  return {reinterpret_cast<const char*>(bytes), size};
}

ID3D12Device* host_device() {
  const auto device = present::present_hooks().host_device;
  return device != nullptr ? device() : nullptr;
}

void shows_wrote(usize cpu, ID3D12Resource* resource, const char* what) {
  if (const auto wrote = present::present_hooks().shows_wrote) wrote(cpu, resource, what);
}

// D3D12_RESOURCE_DESC as the windows crate's Debug shows it.
std::string debug(const D3D12_RESOURCE_DESC& d) {
  return std::format(
      "D3D12_RESOURCE_DESC {{ Dimension: D3D12_RESOURCE_DIMENSION({}), Alignment: {}, Width: {}, Height: {}, "
      "DepthOrArraySize: {}, MipLevels: {}, Format: DXGI_FORMAT({}), SampleDesc: DXGI_SAMPLE_DESC {{ Count: {}, "
      "Quality: {} }}, Layout: D3D12_TEXTURE_LAYOUT({}), Flags: D3D12_RESOURCE_FLAGS({}) }}",
      static_cast<i32>(d.Dimension), d.Alignment, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels,
      static_cast<i32>(d.Format), d.SampleDesc.Count, d.SampleDesc.Quality, static_cast<i32>(d.Layout),
      static_cast<i32>(d.Flags));
}

// What the pass records with: the heap of its views, the root signature, a
// pipeline for each mode (SDR, linear HDR; made at its first pass, null if
// it could not be), and our texture.
struct Pass {
  ID3D12DescriptorHeap* views = nullptr;
  usize cpu = 0;
  u64 gpu = 0;
  u32 step = 0;
  std::atomic<u32> next{0};
  ID3D12RootSignature* root = nullptr;
  std::array<std::once_flag, 2> made;
  std::array<ID3D12PipelineState*, 2> pipelines{};
  std::mutex copy_lock;
  ID3D12Resource* copy = nullptr;

  // The pipeline of the linear HDR mode (`hdr`) or the SDR one.
  ID3D12PipelineState* pipeline(ID3D12Device* device, bool hdr) {
    const usize at = hdr ? 1 : 0;
    std::call_once(made[at], [&] {
      const auto compile = present::present_hooks().host_compile;
      const auto code = compile != nullptr ? compile(detail::source(hdr), "main", "cs_5_1") : std::nullopt;
      if (!code) {
        give_up(std::format("its pipeline, HDR {} (the shader did not compile)", hdr));
        return;
      }
      D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
      desc.pRootSignature = root;
      desc.CS = {code->data(), code->size()};
      const HRESULT hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pipelines[at]));
      if (FAILED(hr)) {
        pipelines[at] = nullptr;
        give_up(std::format("its pipeline, HDR {} ({})", hdr, error(hr)));
      }
    });
    return pipelines[at];
  }

  // Our texture for an output of `desc`: the one there is if it has the
  // output's size and format, else a new one in the common layout. A new
  // reference (null: given up).
  ID3D12Resource* copy_for(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, bool hdr);
};

// Whether shaders on the host can sample `format` and store to it through a
// typed unordered access view.
bool usable(ID3D12Device* device, DXGI_FORMAT format) {
  D3D12_FEATURE_DATA_FORMAT_SUPPORT support{};
  support.Format = format;
  const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof support);
  return SUCCEEDED(hr) && (support.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) != 0 &&
         (support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) != 0 &&
         (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE) != 0;
}

ID3D12Resource* Pass::copy_for(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, bool hdr) {
  const std::lock_guard guard(copy_lock);
  if (copy != nullptr) {
    const D3D12_RESOURCE_DESC d = copy->GetDesc();
    if (d.Width == desc.Width && d.Height == desc.Height && d.Format == desc.Format) {
      copy->AddRef();
      return copy;
    }
  }
  if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1 ||
      desc.SampleDesc.Count != 1) {
    give_up(std::format("the output is no plain 2D texture ({})", debug(desc)));
    return nullptr;
  }
  if (!usable(device, desc.Format)) {
    give_up(std::format("the output's format {} cannot be sampled and stored by shaders on this host",
                        static_cast<i32>(desc.Format)));
    return nullptr;
  }
  D3D12_RESOURCE_DESC made_desc = desc;
  made_desc.MipLevels = 1;
  made_desc.Alignment = 0;
  made_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  made_desc.Flags = D3D12_RESOURCE_FLAG_NONE;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  ID3D12Resource* made_texture = nullptr;
  // The common state is the common layout.
  const HRESULT hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &made_desc,
                                                     D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&made_texture));
  if (FAILED(hr) || made_texture == nullptr) {
    const std::string result =
        FAILED(hr) ? std::format("Err({})", error(hr)) : std::string("Ok(())");
    give_up(std::format("a copy of the output ({}x{}, format {}: {})", desc.Width, desc.Height,
                        static_cast<i32>(desc.Format), result));
    return nullptr;
  }
  hostmem::committed(hostmem::Pool::Sharpen, heap, made_texture);
  residency::set_resource(device, made_texture, residency::Priority::Critical);
  g_made.fetch_add(1, std::memory_order_relaxed);
  log_text(Level::Info, kModule,
           std::format("sharpening: NVIDIA Image Scaling on DLSS's picture; a copy of the output made for its size and "
                       "format size={}x{} format={} mode={} strength={}",
                       desc.Width, desc.Height, static_cast<i32>(desc.Format), hdr ? "linear HDR" : "SDR", strength()));
  if (copy != nullptr) copy->Release();
  copy = made_texture;
  copy->AddRef();
  return made_texture;
}

Pass* make_pass(ID3D12Device* device) {
  const auto kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  const auto range = [](D3D12_DESCRIPTOR_RANGE_TYPE type, u32 at) {
    D3D12_DESCRIPTOR_RANGE r{};
    r.RangeType = type;
    r.NumDescriptors = 1;
    r.OffsetInDescriptorsFromTableStart = at;
    return r;
  };
  // t0, then u0.
  const D3D12_DESCRIPTOR_RANGE ranges[2] = {range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0),
                                            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)};
  D3D12_ROOT_PARAMETER params[2]{};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  params[0].Constants = {0, 0, kConstants};
  params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
  params[1].DescriptorTable = {2, ranges};
  params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  // s0: NIS's samplerLinearClamp.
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
  const auto failed = [](HRESULT hr) {
    give_up(std::format("its heap or root signature ({})", error(hr)));
    return nullptr;
  };
  // The host's D3D12SerializeRootSignature (root.h).
  ID3DBlob* blob = nullptr;
  HRESULT hr = root::serialize(reinterpret_cast<const root::Desc*>(&desc), D3D_ROOT_SIGNATURE_VERSION_1,
                               reinterpret_cast<void**>(&blob), nullptr);
  if (FAILED(hr)) return failed(hr);
  if (blob == nullptr) {
    give_up(std::format("its heap or root signature ({})", host::error_text(host::error_empty())));
    return nullptr;
  }
  ID3D12RootSignature* root = nullptr;
  hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
  blob->Release();
  if (FAILED(hr)) return failed(hr);
  D3D12_DESCRIPTOR_HEAP_DESC heap{};
  heap.Type = kind;
  heap.NumDescriptors = kViews;
  heap.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  ID3D12DescriptorHeap* views = nullptr;
  hr = device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&views));
  if (FAILED(hr)) {
    root->Release();
    return failed(hr);
  }
  auto* p = new Pass;  // kept for the run
  p->views = views;
  p->cpu = views->GetCPUDescriptorHandleForHeapStart().ptr;
  p->gpu = views->GetGPUDescriptorHandleForHeapStart().ptr;
  p->step = device->GetDescriptorHandleIncrementSize(kind);
  p->root = root;
  return p;
}

Pass* pass(ID3D12Device* device) {
  static Pass* const made = make_pass(device);
  return made;
}

}  // namespace

void set_sharpen_hooks(const SharpenHooks& hooks) noexcept { g_hooks = hooks; }

void ask(f64 strength) noexcept {
  const f32 s = std::isfinite(strength) ? static_cast<f32>(std::clamp(strength, 0.0, 1.0)) : 0.0f;
  g_asked.store(std::bit_cast<u32>(s), std::memory_order_relaxed);
}

f32 strength() noexcept { return std::bit_cast<f32>(g_asked.load(std::memory_order_relaxed)); }

void record(const list::HostList* host_list, draw::State& state, ID3D12Resource* output, bool hdr) {
  g_last_dlss.store(std::max<u64>(frame::current(), 1), std::memory_order_relaxed);
  g_hdr.store(hdr, std::memory_order_relaxed);
  const f32 s = strength();
  if (s <= 0.0f || g_gave_up.load(std::memory_order_acquire)) return;
  if (output == nullptr) return;
  ID3D12Device* const device = host_device();
  if (device == nullptr) return;
  Pass* const p = pass(device);
  if (p == nullptr) return;
  ID3D12PipelineState* const pipeline = p->pipeline(device, hdr);
  if (pipeline == nullptr) return;
  const D3D12_RESOURCE_DESC desc = output->GetDesc();
  ID3D12Resource* const copy = p->copy_for(device, desc, hdr);
  if (copy == nullptr) return;
  if (g_hooks.host_list_commands == nullptr) {
    copy->Release();
    return;
  }
  ID3D12GraphicsCommandList* const l = g_hooks.host_list_commands(host_list);
  const u32 width = static_cast<u32>(desc.Width), height = desc.Height;
  const Config constants = detail::config(s, width, height, hdr);
  const u32 slot = p->next.fetch_add(1, std::memory_order_relaxed) % (kViews / 2) * 2;
  const auto cpu = [&](u32 at) { return D3D12_CPU_DESCRIPTOR_HANDLE{p->cpu + usize{(slot + at) * p->step}}; };
  D3D12_SHADER_RESOURCE_VIEW_DESC read{};
  read.Format = desc.Format;
  read.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  read.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  read.Texture2D.MostDetailedMip = 0;
  read.Texture2D.MipLevels = 1;
  D3D12_UNORDERED_ACCESS_VIEW_DESC write{};
  write.Format = desc.Format;
  write.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  const auto location = [](ID3D12Resource* texture) {
    D3D12_TEXTURE_COPY_LOCATION at{};
    at.pResource = texture;
    at.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    at.SubresourceIndex = 0;
    return at;
  };
  const auto [output_there, output_back] =
      barriers::around(output, kFirst, barriers::kLayoutUnorderedAccess, barriers::kAccessCopySource);
  const auto [copy_there, copy_back] = barriers::around(copy, kFirst, barriers::kLayoutCommon, barriers::kAccessCopyDest);
  if (g_hooks.cardzones_own != nullptr) g_hooks.cardzones_own(host_list, "layer: NIS sharpening of DLSS's picture");
  device->CreateShaderResourceView(copy, &read, cpu(0));
  shows_wrote(cpu(0).ptr, copy, "as NIS's view of its copy of the upscaled picture");
  device->CreateUnorderedAccessView(output, nullptr, &write, cpu(1));
  shows_wrote(cpu(1).ptr, output, "as NIS's view of the upscaled picture");
  const std::array there = {output_there, copy_there};
  barriers::record_textures(l, there);
  const auto to = location(copy), from = location(output);
  l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
  const std::array back = {output_back, copy_back};
  barriers::record_textures(l, back);
  ID3D12DescriptorHeap* const heaps[1] = {p->views};
  l->SetDescriptorHeaps(1, heaps);
  l->SetComputeRootSignature(p->root);
  l->SetPipelineState(pipeline);
  l->SetComputeRoot32BitConstants(0, kConstants, &constants, 0);
  l->SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE{p->gpu + u64{slot * p->step}});
  l->Dispatch((width + kBlock - 1) / kBlock, (height + kBlock - 1) / kBlock, 1);
  if (g_hooks.host_list_keep != nullptr) g_hooks.host_list_keep(host_list, copy);
  copy->Release();
  state.after_foreign(host_list);
  g_passes.fetch_add(1, std::memory_order_relaxed);
}

std::string status() {
  if (strength() <= 0.0f) return std::string(present::text("status.sharpen_off", "Off."));
  if (const std::string why = detail::given_up(); !why.empty()) {
    const std::string_view args[1] = {why};
    return present::format_template(present::text("status.sharpen_nis_failed", "NVIDIA Image Scaling failed: {0}."),
                                    args);
  }
  const u32 upscaler = g_hooks.dlss_upscaler != nullptr ? g_hooks.dlss_upscaler() : 0;
  if (upscaler == kDlss && g_last_dlss.load(std::memory_order_relaxed) != 0) {
    const std::string_view mode =
        g_hdr.load(std::memory_order_relaxed) ? present::text("status.sharpen_mode_hdr", "linear HDR") : "SDR";
    const std::string_view args[1] = {mode};
    return present::format_template(
        present::text("status.sharpen_nis_mode", "NVIDIA Image Scaling on DLSS's picture ({0})."), args);
  }
  if (upscaler == kDlss)
    return std::string(present::text("status.sharpen_nis", "NVIDIA Image Scaling on DLSS's picture."));
  if (upscaler == kFsr) return std::string(present::text("status.sharpen_fsr", "FSR's own sharpening (RCAS)."));
  return std::string(
      present::text("status.sharpen_title_unsupported", "The title's own upscaler is not sharpened."));
}

namespace detail {

Config config(f32 sharpness, u32 width, u32 height, bool hdr) noexcept {
  const f32 slider = std::clamp(sharpness, 0.0f, 1.0f) - 0.5f;
  // Different scales below and above the middle: 0 sharpens nothing, 1 not
  // too much.
  const f32 max_scale = slider >= 0.0f ? 1.25f : 1.75f;
  const f32 min_scale = slider >= 0.0f ? 1.25f : 1.0f;
  const f32 limit_scale = slider >= 0.0f ? 1.25f : 1.0f;
  const f32 detect_thres = hdr ? 32.0f / 1024.0f : 64.0f / 1024.0f;
  const f32 min_contrast = hdr ? 1.5f : 2.0f;
  const f32 max_contrast = hdr ? 5.0f : 10.0f;
  const f32 start_y = hdr ? 0.3f : 0.45f;
  const f32 end_y = hdr ? 0.5f : 0.9f;
  f32 strength_min, strength_max, limit_min, limit_max;
  if (hdr) {
    strength_min = std::max(0.4f + slider * min_scale * 1.1f, 0.0f);
    strength_max = 2.2f + slider * max_scale * 1.8f;
    limit_min = std::max(0.10f + slider * limit_scale * 0.28f, 0.06f);
    limit_max = 0.6f + slider * limit_scale * 0.6f;
  } else {
    strength_min = std::max(0.4f + slider * min_scale * 1.2f, 0.0f);
    strength_max = 1.6f + slider * max_scale * 1.8f;
    limit_min = std::max(0.14f + slider * limit_scale * 0.32f, 0.1f);
    limit_max = 0.5f + slider * limit_scale * 0.6f;
  }
  const std::array<f32, 2> norm = {1.0f / static_cast<f32>(width), 1.0f / static_cast<f32>(height)};
  Config c;
  c.detect_ratio = 2.0f * 1127.0f / 1024.0f;
  c.detect_thres = detect_thres;
  c.min_contrast_ratio = min_contrast;
  c.ratio_norm = 1.0f / (max_contrast - min_contrast);
  c.contrast_boost = 1.0f;
  c.eps = 1.0f / 255.0f;
  c.sharp_start_y = start_y;
  c.sharp_scale_y = 1.0f / (end_y - start_y);
  c.sharp_strength_min = strength_min;
  c.sharp_strength_scale = strength_max - strength_min;
  c.sharp_limit_min = limit_min;
  c.sharp_limit_scale = limit_max - limit_min;
  c.scale = {1.0f, 1.0f};
  c.dst_norm = norm;
  c.src_norm = norm;
  c.input_viewport = {0, 0, width, height};
  c.output_viewport = {0, 0, width, height};
  c.reserved = {0.0f, 0.0f};
  return c;
}

std::string source(bool hdr) {
  std::string out = std::format(
      "#define NIS_SCALER 0\n#define NIS_HDR_MODE {}\n#define NIS_CLAMP_OUTPUT {}\n#define NIS_BLOCK_WIDTH {}\n"
      "#define NIS_BLOCK_HEIGHT {}\n#define NIS_THREAD_GROUP_SIZE {}\n",
      hdr ? 1 : 0, hdr ? 0 : 1, kBlock, kBlock, kThreads);
  const std::string_view main = embedded(larp_nis_main, larp_nis_main_size);
  constexpr std::string_view include = "#include \"NIS_Scaler.h\"";
  const usize at = main.find(include);
  if (at == std::string_view::npos) {
    out += main;
  } else {
    out += main.substr(0, at);
    out += embedded(larp_nis_scaler, larp_nis_scaler_size);
    out += main.substr(at + include.size());
  }
  return out;
}

std::string given_up() {
  const std::lock_guard guard(g_given_up_lock);
  return g_given_up.value_or(std::string());
}

}  // namespace detail

}  // namespace larp::gpu::sharpen
