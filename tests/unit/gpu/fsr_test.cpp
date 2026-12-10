// FSR in place of the title's FidelityFX upscaler (fsr.rs): the environment's
// overrides (the Rust's own tests), the description layouts, the state map,
// and create, query, dispatch and destroy through a runtime of functions
// standing in for AMD's (the dispatch's resources made on the host's D3D12
// device, where there is one).
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/present_hooks.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace fx = larp::gpu::ffx;
namespace fsr = larp::gpu::fsr;

namespace {

// ---- A runtime of functions standing in for AMD's ----
int g_device_stand_in = 0;
ID3D12Device* g_real_device = nullptr;
ID3D12Device* device() {
  return g_real_device != nullptr ? g_real_device : reinterpret_cast<ID3D12Device*>(&g_device_stand_in);
}
int g_context_stand_in = 0;

struct Seen {
  u32 create_result = fx::kOk;
  u32 dispatch_result = fx::kOk;
  int created = 0, destroyed = 0, queried = 0, dispatched = 0;
  u32 flags = 0;
  std::array<u32, 2> max_render{}, max_upscale{};
  bool message_set = false;
  bool backend_first = false;
  std::optional<u32> version;
  u64 query_kind = 0;
  u64 query_next = 1;
  u32 query_word = 0;
  fsr::DispatchUpscale dispatch{};
};
Seen g_seen;

u32 __cdecl create(fx::Context* context, fx::Header* header, const void*) {
  ++g_seen.created;
  auto* c = reinterpret_cast<fsr::CreateUpscale*>(header);
  g_seen.flags = c->flags;
  g_seen.max_render = c->max_render;
  g_seen.max_upscale = c->max_upscale;
  g_seen.message_set = c->message != nullptr;
  const fx::Header* b = c->header.next;
  g_seen.backend_first = b != nullptr && b->kind == fx::kCreateBackendDx12 &&
                         reinterpret_cast<const fx::BackendDx12*>(b)->device == device();
  g_seen.version.reset();
  if (b != nullptr && b->next != nullptr && b->next->kind == fx::kCreateUpscaleVersion)
    g_seen.version = reinterpret_cast<const fsr::UpscaleVersion*>(b->next)->version;
  if (c->message != nullptr) c->message(1, L"a word from the runtime\r\n");
  if (g_seen.create_result != fx::kOk) return g_seen.create_result;
  *context = &g_context_stand_in;
  return fx::kOk;
}
u32 __cdecl destroy(fx::Context* context, const void*) {
  if (*context == &g_context_stand_in) ++g_seen.destroyed;
  return fx::kOk;
}
u32 __cdecl query(fx::Context* context, fx::Header* header) {
  if (header->kind == fx::kQueryGetProviderVersion && context != nullptr) {
    reinterpret_cast<fx::ProviderVersion*>(header)->name = "FSR 4.0.2";
    return fx::kOk;
  }
  if (context == nullptr || *context != &g_context_stand_in) return fx::kParameter;
  ++g_seen.queried;
  g_seen.query_kind = header->kind;
  g_seen.query_next = reinterpret_cast<u64>(header->next);
  std::memcpy(&g_seen.query_word, reinterpret_cast<const u8*>(header) + 16, 4);
  return fx::kOk;
}
u32 __cdecl dispatch(fx::Context* context, const fx::Header* header) {
  if (context == nullptr || *context != &g_context_stand_in) return fx::kParameter;
  ++g_seen.dispatched;
  std::memcpy(&g_seen.dispatch, header, sizeof g_seen.dispatch);
  return g_seen.dispatch_result;
}

fx::Api g_api{create, destroy, nullptr, query, dispatch};

// ---- The hooks ----
int g_title_list = 0;
int g_host_list = 0;
ID3D12GraphicsCommandList* const kCommands = reinterpret_cast<ID3D12GraphicsCommandList*>(&g_host_list);
std::array<ID3D12Resource*, 7> g_host{};
std::vector<std::string> g_zones;
std::vector<std::array<u32, 3>> g_transitions;  // place, before, after
std::array<int, 7> g_named{};                   // the title's resources' stand-ins
int g_holds = 0;
std::shared_ptr<void> g_held;
std::optional<fsr::Dispatched> g_told;
std::vector<std::string> g_memory;
f32 g_strength = 0;

usize place_of(usize resource) {
  for (usize i = 0; i < 7; ++i)
    if (resource == reinterpret_cast<usize>(&g_named[i])) return i;
  return 99;
}

fsr::FsrHooks hooks() {
  fsr::FsrHooks h;
  h.with_state = [](void* title_list, fsr::ListBody body, void* context) {
    if (title_list != &g_title_list) return false;
    gpu::draw::State state;
    body(reinterpret_cast<const gpu::list::HostList*>(&g_host_list), state, context);
    return true;
  };
  h.host_side = [](void* resource) { return place_of(reinterpret_cast<usize>(resource)) < 7; };
  h.input_resource = [](const gpu::list::HostList*, void* r) {
    const usize i = place_of(reinterpret_cast<usize>(r));
    return i < 7 ? g_host[i] : nullptr;
  };
  h.output_resource = h.input_resource;
  h.host_list_commands = [](const gpu::list::HostList*) { return kCommands; };
  h.host_list_hold = [](const gpu::list::HostList*, std::shared_ptr<void> held) {
    ++g_holds;
    g_held = std::move(held);
  };
  h.cardzones_own = [](const gpu::list::HostList*, const char* what) { g_zones.emplace_back(what); };
  h.dlssfg_dispatched = [](const gpu::list::HostList*, void* title_list, const fsr::Dispatched& what) {
    if (title_list == &g_title_list) g_told = what;
  };
  h.log_video_memory = [](const char* when) { g_memory.emplace_back(when); };
  h.sharpen_strength = [] { return g_strength; };
  h.title_transition = [](const gpu::list::HostList*, usize resource, u32 sub, u32 before, u32 after) {
    if (sub == 0xffffffffu) g_transitions.push_back({static_cast<u32>(place_of(resource)), before, after});
  };
  return h;
}

// The title's create description: its header chained to its console backend
// and, with `version`, the headers' version.
struct TitleCreate {
  fsr::CreateUpscale create;
  fx::Header console{0x77, nullptr};
  fsr::UpscaleVersion version;
};
void title_create(TitleCreate& t, u32 flags, std::optional<u32> version) {
  t.create.header = {fx::kCreateUpscale, &t.console};
  t.create.flags = flags;
  t.create.max_render = {1920, 1080};
  t.create.max_upscale = {3840, 2160};
  if (version) {
    t.version.header = {fx::kCreateUpscaleVersion, nullptr};
    t.version.version = *version;
    t.console.next = &t.version.header;
  }
}

}  // namespace

TEST(gpu_fsr_auto_exposure_override_only_disables_explicitly) {
  CHECK(!fsr::detail::parse_without_auto_exposure(std::nullopt));
  CHECK(!fsr::detail::parse_without_auto_exposure("1"));
  CHECK(!fsr::detail::parse_without_auto_exposure("on"));
  CHECK(!fsr::detail::parse_without_auto_exposure(" true "));
  CHECK(fsr::detail::parse_without_auto_exposure("0"));
  CHECK(fsr::detail::parse_without_auto_exposure(" off "));
  CHECK(fsr::detail::parse_without_auto_exposure("FALSE"));
  CHECK(fsr::detail::parse_without_auto_exposure("no"));
}

TEST(gpu_fsr_pre_exposure_override_accepts_only_positive_finite_floats) {
  CHECK(fsr::detail::parse_pre_exposure(std::nullopt) == std::nullopt);
  CHECK(fsr::detail::parse_pre_exposure("0.25") == std::optional<f32>(0.25f));
  CHECK(fsr::detail::parse_pre_exposure(" 1.0 ") == std::optional<f32>(1.0f));
  CHECK(fsr::detail::parse_pre_exposure("+2") == std::optional<f32>(2.0f));
  CHECK(fsr::detail::parse_pre_exposure("0") == std::nullopt);
  CHECK(fsr::detail::parse_pre_exposure("-0.25") == std::nullopt);
  CHECK(fsr::detail::parse_pre_exposure("NaN") == std::nullopt);
  CHECK(fsr::detail::parse_pre_exposure("inf") == std::nullopt);
  CHECK(fsr::detail::parse_pre_exposure("invalid") == std::nullopt);
  CHECK(fsr::detail::parse_pre_exposure("1.0x") == std::nullopt);
}

TEST(gpu_fsr_states_as_the_runtime_s_legacy_states) {
  CHECK(fsr::detail::legacy_state(fx::kStateUnorderedAccess) == 0x8);
  CHECK(fsr::detail::legacy_state(fx::kStateComputeRead) == 0x40);
  CHECK(fsr::detail::legacy_state(fx::kStatePixelComputeRead) == 0xC0);
  CHECK(fsr::detail::legacy_state(1u << 4) == 0x800);
  CHECK(fsr::detail::legacy_state(1u << 5) == 0x400);
  CHECK(fsr::detail::legacy_state(1u << 6) == 0x200);
  CHECK(fsr::detail::legacy_state(1u << 8) == 0x4);
  CHECK(fsr::detail::legacy_state(1u << 9) == 0x10);
  CHECK(fsr::detail::legacy_state(1u << 0) == 0);
  CHECK(fsr::detail::legacy_state((1u << 8) | (1u << 4)) == 0x804);
  CHECK(std::string(fsr::card_name(fx::Library::Amd)) == "layer: FSR upscaling");
  CHECK(std::string(fsr::card_name(fx::Library::Ditto)) == "layer: DittoSR upscaling");
}

TEST(gpu_fsr_version_found_in_the_title_s_chain) {
  TitleCreate t;
  title_create(t, 0, std::nullopt);
  CHECK(fsr::detail::title_version(reinterpret_cast<const u8*>(&t.create)) == std::nullopt);
  TitleCreate v;
  title_create(v, 0, (1u << 22) | (4u << 12) | 2);
  CHECK(fsr::detail::title_version(reinterpret_cast<const u8*>(&v.create)) ==
        std::optional<u32>((1u << 22) | (4u << 12) | 2));
}

TEST(gpu_fsr_create_query_dispatch_and_destroy_through_the_runtime) {
  const auto saved = gpu::present::present_hooks();
  auto present = saved;
  present.host_device = device;
  gpu::present::set_present_hooks(present);
  fsr::set_fsr_hooks(hooks());
  const auto lib = fx::Library::Ditto;  // no environment override applies
  const fsr::detail::Counts before = fsr::detail::counts();

  // No runtime: refused, an error, no runtime context.
  fx::detail::set_api(lib, nullptr);
  TitleCreate t;
  title_create(t, fsr::kAutoExposure | fsr::kDepthInverted, (1u << 22) | (1u << 12) | 4);
  auto [none, refused] = fsr::create(lib, reinterpret_cast<const u8*>(&t.create));
  CHECK(none.runtime == nullptr && refused == fx::kError);
  CHECK(fsr::detail::counts().refused == before.refused + 1);
  CHECK(fsr::dispatch(none, 0, reinterpret_cast<const u8*>(&t.create), &g_title_list) == fx::kError);

  // The runtime refuses: its result, passed on.
  fx::detail::set_api(lib, &g_api);
  g_seen.create_result = 6;
  CHECK(fsr::create(lib, reinterpret_cast<const u8*>(&t.create)).second == 6);
  g_seen.create_result = fx::kOk;

  // Made: the title's flags and sizes, the host's backend first, then the
  // title's version description; a message callback of ours; the memory
  // lines around it; the provider's version answers.
  g_memory.clear();
  auto [ctx, made] = fsr::create(lib, reinterpret_cast<const u8*>(&t.create));
  CHECK(made == fx::kOk && ctx.runtime != nullptr);
  CHECK(g_seen.flags == (fsr::kAutoExposure | fsr::kDepthInverted));
  CHK(g_seen.max_render == std::array<u32, 2>{1920, 1080} && g_seen.max_upscale == std::array<u32, 2>{3840, 2160});
  CHECK(g_seen.backend_first && g_seen.message_set);
  CHECK(g_seen.version == std::optional<u32>((1u << 22) | (1u << 12) | 4));
  CHECK(g_memory.size() == 2 && g_memory[0].starts_with("right before") && g_memory[1].starts_with("right after"));
  CHECK(fsr::version(lib) == std::optional<std::string>("FSR 4.0.2"));
  CHECK(fsr::detail::counts().created == before.created + 1);

  // Queries: the three the runtime answers, with no chain; others not.
  std::array<u64, 5> q{fx::kQueryUpscaleJitterPhaseCount, 0x1234, 77, 0, 0};
  CHECK(fsr::query(ctx, reinterpret_cast<u8*>(q.data())) == std::optional<u32>(fx::kOk));
  CHECK(g_seen.query_kind == fx::kQueryUpscaleJitterPhaseCount && g_seen.query_next == 0 && g_seen.query_word == 77);
  CHECK(q[1] == 0x1234);  // the title's own description untouched
  q[0] = fx::kQueryUpscaleGpuMemory;
  CHECK(fsr::query(ctx, reinterpret_cast<u8*>(q.data())) == std::optional<u32>(fx::kOk));
  q[0] = fx::kQueryUpscaleJitterOffset;
  CHECK(fsr::query(ctx, reinterpret_cast<u8*>(q.data())) == std::optional<u32>(fx::kOk));
  q[0] = 0x0002'0007;
  CHECK(fsr::query(ctx, reinterpret_cast<u8*>(q.data())) == std::nullopt);
  CHECK(fsr::query(none, reinterpret_cast<u8*>(q.data())) == std::nullopt);
  CHECK(g_seen.queried == 3);

  // A dispatch whose required resources have no host copy records nothing.
  fsr::DispatchUpscale d{};
  d.header = {fx::kDispatchUpscale, reinterpret_cast<fx::Header*>(&g_device_stand_in)};
  for (usize i = 0; i < 7; ++i) d.resources[i].resource = &g_named[i];
  g_host = {};
  g_zones.clear();
  const auto* desc = reinterpret_cast<const u8*>(&d);
  CHECK(fsr::dispatch(ctx, 0, desc, &g_title_list) == fx::kError);
  CHECK(g_seen.dispatched == 0 && g_holds == 0);
  CHECK(g_zones == std::vector<std::string>{"layer: upscaler (FSR)"});
  // A list that is no title list's: nothing ran.
  const u64 skipped = fsr::detail::counts().skipped;
  CHECK(fsr::dispatch(ctx, 0, desc, &g_device_stand_in) == fx::kError);
  CHECK(fsr::detail::counts().skipped == skipped + 1);

  // With host resources (on the host's device).
  const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto make_device =
      d3d12 != nullptr ? reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12CreateDevice")))
                       : nullptr;
  ID3D12Device* real = nullptr;
  if (make_device == nullptr || FAILED(make_device(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device),
                                                   reinterpret_cast<void**>(&real)))) {
    std::printf("(no host D3D12 device: the recorded dispatch not run)\n");
  } else {
    std::array<ID3D12Resource*, 7> textures{};
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC r{};
    r.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    r.Width = 64;
    r.Height = 32;
    r.DepthOrArraySize = 1;
    r.MipLevels = 1;
    r.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    r.SampleDesc.Count = 1;
    r.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    bool made_all = true;
    for (usize i = 0; i < 7; ++i)
      made_all = made_all && SUCCEEDED(real->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &r,
                                                                       D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                                       IID_PPV_ARGS(&textures[i])));
    CHECK(made_all);
    if (made_all) {
      g_host = textures;
      // The colour and depth read by a pixel shader and a compute one; the
      // motion vectors by compute; the reactive mask (4) left as a render
      // target: moved for the dispatch and back; the output as unordered
      // access; the exposure (3) not given.
      d.resources[0].state = fx::kStatePixelComputeRead;
      d.resources[1].state = fx::kStatePixelComputeRead;
      d.resources[2].state = fx::kStateComputeRead;
      d.resources[3].resource = nullptr;
      g_host[3] = nullptr;
      d.resources[4].state = 1u << 8;
      d.resources[5].state = fx::kStateComputeRead;
      d.resources[6].state = fx::kStateUnorderedAccess;
      d.jitter = {0.25f, -0.5f};
      d.render = {1280, 720};
      d.upscale = {2560, 1440};
      d.reset = 1;
      d.fov = 1.2f;
      d.sharpness = 0.9f;  // the title asks none; ours goes in its place
      g_strength = 0.4f;
      g_zones.clear();
      g_transitions.clear();
      g_told.reset();
      CHECK(fsr::dispatch(ctx, fsr::kDepthInverted | fsr::kMvJittered, desc, &g_title_list) == fx::kOk);
      CHECK(g_seen.dispatched == 1);
      const fsr::DispatchUpscale& s = g_seen.dispatch;
      CHECK(s.header.kind == fx::kDispatchUpscale && s.header.next == nullptr);
      CHECK(s.command_list == kCommands);
      CHECK(s.resources[0].resource == textures[0] && s.resources[6].resource == textures[6]);
      CHECK(s.resources[0].description.width == 64 && s.resources[0].description.height == 32);
      CHECK(s.resources[3].resource == nullptr);
      CHECK(s.resources[0].state == fx::kStatePixelComputeRead);
      CHECK(s.resources[4].state == fx::kStateComputeRead);  // stated as moved
      CHECK(s.sharpen == 1 && s.sharpness == 0.4f);
      CHK(s.jitter == std::array<f32, 2>{0.25f, -0.5f} && s.render == std::array<u32, 2>{1280, 720});
      CHK(g_transitions == std::vector<std::array<u32, 3>>{{4, 0x4, 0x40}, {4, 0x40, 0x4}});
      CHK(g_zones == std::vector<std::string>{"layer: upscaler (FSR)", "layer: DittoSR upscaling",
                                               fsr::kAfterUpscaler});
      CHECK(g_holds == 1 && g_held == ctx.runtime);
      REQUIRE(g_told.has_value());
      CHECK(g_told->depth == &g_named[1] && g_told->vectors == &g_named[2]);
      CHK(g_told->upscale == std::array<u32, 2>{2560, 1440} && g_told->reset && g_told->fov == 1.2f);
      CHECK(g_told->depth_inverted && g_told->vectors_jittered && !g_told->vectors_at_output);

      // Sharpening off; the runtime fails: said, counted, nothing told.
      g_strength = 0;
      g_seen.dispatch_result = 3;
      g_told.reset();
      const u64 failed = fsr::detail::counts().failed;
      CHECK(fsr::dispatch(ctx, 0, desc, &g_title_list) == fx::kError);
      CHECK(g_seen.dispatch.sharpen == 0 && g_seen.dispatch.sharpness == 0.0f);
      CHECK(fsr::detail::counts().failed == failed + 1 && !g_told);
      CHECK(g_zones.back() == fsr::kAfterUpscaler);
      g_seen.dispatch_result = fx::kOk;
    }
    for (ID3D12Resource* x : textures)
      if (x != nullptr) x->Release();
    g_host = {};
    real->Release();
  }

  // The context is destroyed once its last share goes: the title's and the
  // lists'.
  const int destroyed = g_seen.destroyed;
  ctx.runtime.reset();
  CHECK(g_seen.destroyed == destroyed + (g_held != nullptr ? 0 : 1));
  g_held.reset();
  CHECK(g_seen.destroyed == destroyed + 1);
  CHECK(fsr::detail::counts().destroyed >= before.destroyed + 1);

  fx::detail::set_api(lib, nullptr);
  fsr::set_fsr_hooks({});
  gpu::present::set_present_hooks(saved);
}
