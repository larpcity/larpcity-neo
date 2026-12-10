// host.rs's checks of the host device at its making (host.rs 2664-2694, 2835-2843, 2885-2910) and its adapter's
// answers (17535-17699). The calls to DXGI are `AdapterCalls` (host_adapter_win.cpp), the device's features
// `DeviceCalls::check_feature`.
#include "larp/gpu/host_adapter.h"

#include <atomic>
#include <cstdlib>
#include <format>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host_pure.h"

namespace larp::gpu::host {

namespace {

std::atomic<const AdapterCalls*> g_calls{nullptr};

void say(Level level, std::string_view text) {
  if (auto log = device_calls().log) {
    log(level, text);
  } else {
    log_text(level, "larp_gpu::host", text);
  }
}

// A call's HRESULT as the windows crate's Result: a failure takes the thread's error info.
bool ok(i32 hr) {
  if (hr < 0) {
    (void)error_from_thread(hr);
    return false;
  }
  return true;
}

std::optional<AdapterInfo> desc_of(void* adapter) {
  if (adapter == nullptr) return std::nullopt;
  AdapterInfo d;
  if (!ok(adapter_calls().desc(adapter, &d))) return std::nullopt;
  return d;
}

// The last look's own budget, own use and shared use (video_memory's LAST).
std::array<std::atomic<u64>, 3> g_last{};

}  // namespace

const AdapterCalls& adapter_calls() noexcept {
  static const AdapterCalls real = real_adapter_calls();
  const AdapterCalls* set = g_calls.load(std::memory_order_acquire);
  return set != nullptr ? *set : real;
}

void set_adapter_calls(const AdapterCalls& calls) noexcept {
  // Leaked on purpose: a caller may still hold the table it read before.
  auto* merged = new AdapterCalls(real_adapter_calls());
  if (calls.memory) merged->memory = calls.memory;
  if (calls.desc) merged->desc = calls.desc;
  if (calls.umd_version) merged->umd_version = calls.umd_version;
  if (calls.exit) merged->exit = calls.exit;
  if (calls.frame) merged->frame = calls.frame;
  g_calls.store(merged, std::memory_order_release);
}

// ---- the device's required capabilities ----

std::optional<i32> raytracing_tier(ID3D12Device* device) {
  Features options;
  const i32 asked = device_calls().check_feature(device, Feature::Options5, &options);
  if (!ok(asked)) return std::nullopt;
  return options.raytracing_tier;
}

namespace {
void stop(i32 code) {
  if (auto f = adapter_calls().exit) {
    f(code);
  } else {
    std::exit(code);
  }
}
}  // namespace

void require_shader_caps(ID3D12Device* device, bool wine) {
  const std::optional<bool> barycentrics = barycentrics_supported(device);
  const std::optional<bool> mesh_shaders = mesh_shaders_supported(device);
  const RequiredShaderCaps caps = required_shader_caps(barycentrics, mesh_shaders);
  switch (caps.kind) {
    case RequiredShaderCaps::Supported: break;
    case RequiredShaderCaps::Unknown:
      say(Level::Warn, std::format("host device: {} support could not be read; continuing without startup refusal",
                                   shader_cap_names(caps.barycentrics, caps.mesh_shaders)));
      break;
    case RequiredShaderCaps::Refused:
      // The log is the process' stderr, so this one line reaches both.
      say(Level::Error, shader_caps_refusal(caps.barycentrics, caps.mesh_shaders, wine));
      stop(EXIT_UNSUPPORTED_GPU);
      break;
  }
}

void require_ray_queries(ID3D12Device* device, bool wine, bool allow_without) {
  const std::optional<i32> tier = raytracing_tier(device);
  switch (ray_queries(tier, allow_without)) {
    case RayQueries::Supported: break;
    case RayQueries::Partial: say(Level::Warn, ray_queries_partial(wine)); break;
    case RayQueries::Unknown:
      say(Level::Warn, "host device: the ray-tracing tier could not be read; host ray tracing stays off");
      break;
    case RayQueries::AllowedWithout:
      say(Level::Warn, "host device: no DXR, run anyway (LARP_ALLOW_NO_RT): host ray tracing is off and its work is "
                       "dropped; expect stalls or a crash in 3D scenes tier=" +
                           tier_text(tier.value_or(0)));
      break;
    case RayQueries::Refused:
      say(Level::Error, ray_queries_refusal(tier.value_or(0), wine));
      stop(EXIT_UNSUPPORTED_GPU);
      break;
  }
}

// ---- the adapter's answers ----

std::optional<std::array<MemoryInfo, 2>> video_memory_groups(void* adapter) {
  if (adapter == nullptr) return std::nullopt;
  std::array<MemoryInfo, 2> both{};
  if (!ok(adapter_calls().memory(adapter, kSegmentLocal, &both[0]))) return std::nullopt;
  if (!ok(adapter_calls().memory(adapter, kSegmentNonLocal, &both[1]))) return std::nullopt;
  return both;
}

std::optional<std::array<u64, 4>> video_memory(void* adapter) {
  const std::optional<std::array<MemoryInfo, 2>> both = video_memory_groups(adapter);
  if (!both) return std::nullopt;
  const MemoryInfo& own = (*both)[0];
  const MemoryInfo& shared = (*both)[1];
  // The card's budget moved by 256 MB or more since the last look: said at once, with what was in use at the last
  // look, so the log has the moment.
  const std::array<u64, 3> now = {own[0], own[1], shared[1]};
  std::array<u64, 3> last{};
  for (usize i = 0; i < 3; ++i) last[i] = g_last[i].exchange(now[i], std::memory_order_relaxed);
  const u64 moved = last[0] > own[0] ? last[0] - own[0] : own[0] - last[0];
  if (last[0] != 0 && moved >= (u64{256} << 20)) {
    const u64 frame = adapter_calls().frame ? adapter_calls().frame() : frame::current();
    say(Level::Debug,
        std::format("card memory: the system changed its budget from {} MB to {} MB (frame {}); at the last look {} "
                    "MB of the card's and {} MB of the PC's shared memory were in use",
                    last[0] >> 20, own[0] >> 20, frame, last[1] >> 20, last[2] >> 20));
    log_video_memory(adapter, "right after that change");
  }
  return std::array<u64, 4>{own[0], own[1], shared[0], shared[1]};
}

void log_video_memory(void* adapter, std::string_view when) {
  const std::optional<std::array<MemoryInfo, 2>> both = video_memory_groups(adapter);
  if (!both) return;
  const MemoryInfo& own = (*both)[0];
  const MemoryInfo& shared = (*both)[1];
  say(Level::Debug,
      std::format("video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could "
                  "still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB "
                  "could still be reserved, {} MB reserved",
                  when, own[0] >> 20, own[1] >> 20, own[2] >> 20, own[3] >> 20, shared[0] >> 20, shared[1] >> 20,
                  shared[2] >> 20, shared[3] >> 20));
}

u64 adapter_memory(void* adapter) {
  const std::optional<AdapterInfo> d = desc_of(adapter);
  return d ? d->dedicated : 0;
}

bool is_amd(void* adapter) {
  const std::optional<AdapterInfo> d = desc_of(adapter);
  return d && d->vendor == 0x1002;
}

bool is_discrete_nvidia(void* adapter) {
  const std::optional<AdapterInfo> d = desc_of(adapter);
  return d && d->vendor == 0x10de && d->dedicated > 0;
}

bool is_nvidia_blackwell_of(void* adapter, bool wine) {
  if (wine || adapter == nullptr) return false;
  const std::optional<AdapterInfo> d = desc_of(adapter);
  if (!d || d->vendor != 0x10de) return false;
  usize len = 0;
  while (len < d->description.size() && d->description[len] != 0) ++len;
  return is_nvidia_blackwell_description(utf16_lossy(std::span<const u16>(d->description).first(len)));
}

std::optional<u32> nvidia_driver_version_of(void* adapter, bool wine) {
  if (wine || adapter == nullptr) return std::nullopt;
  const std::optional<AdapterInfo> d = desc_of(adapter);
  if (!d || d->vendor != 0x10de) return std::nullopt;
  i64 umd = 0;
  if (!ok(adapter_calls().umd_version(adapter, &umd))) return std::nullopt;
  return nvidia_driver_version_from_umd(static_cast<u64>(umd));
}

}  // namespace larp::gpu::host
