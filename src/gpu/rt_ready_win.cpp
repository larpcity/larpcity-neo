// larp-gpu rt.rs: what the host side needs, made once (see rt_ready.h).
#include "larp/gpu/rt_ready.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/host_pure.h"

namespace larp::gpu::rt {
namespace {

constexpr std::string_view kModule = "larp_gpu::rt";
constexpr i32 kTier11 = D3D12_RAYTRACING_TIER_1_1;

ReadyHooks g_hooks;
std::mutex g_lock;
bool g_tried = false;
std::unique_ptr<Ready> g_ready;
std::atomic<const Ready*> g_made{nullptr};
std::atomic<i32> g_tier{0};

void release(OwnedBuffer& b) {
  if (b.resource != nullptr) b.resource->Release();
  b = {};
}

std::unique_ptr<Ready> make_ready() {
  ID3D12Device* host = g_hooks.device != nullptr ? g_hooks.device() : nullptr;
  if (host == nullptr) return nullptr;
  const i32 t = device_tier(host).value_or(0);
  g_tier = t;
  log_text(Level::Info, kModule,
           std::format("host ray tracing: the device's ray-tracing tier tier={}", host::tier_text(t)));
  if (t < kTier11) {
    log_text(Level::Warn, kModule,
             "host ray tracing: needs tier 1.1 (inline ray queries, the tier-1.1 vertex formats)");
    return nullptr;
  }
  auto r = std::make_unique<Ready>();
  if (FAILED(host->QueryInterface(__uuidof(ID3D12Device5), reinterpret_cast<void**>(&r->device)))) return nullptr;
  const auto made_pass = [&](Pass& into, std::string_view what, std::string_view source, const RootShape& shape) {
    auto p = pass(host, what, source, shape);
    if (!p) return false;
    into = std::move(*p);
    return true;
  };
  if (!made_pass(r->decode, "packed indices", kDecode, kDecodeRoot) ||
      !made_pass(r->positions, "quantised positions", kPositions, kDecodeRoot)) {
    r->device->Release();
    return nullptr;
  }
  const u64 size = g_hooks.pool_bytes != nullptr ? g_hooks.pool_bytes() : u64{512} << 20;
  bool copies = made_pass(r->triangles, "triangle positions", kTriangles, kTrianglesRoot) &&
                made_pass(r->copy, "copies of positions", kCopy, kCopyRoot) &&
                made_pass(r->instances, "instances with their copies", kInstances, kInstancesRoot);
  if (copies) {
    const auto pool = g_hooks.pool != nullptr ? g_hooks.pool(size) : std::nullopt;
    copies = pool.has_value();
    if (pool) r->pool = *pool;
  }
  if (!copies) {
    log_text(Level::Warn, kModule,
             std::format("host ray tracing: the positions' pool or passes could not be made (its size: "
                         "LARP_RT_POSITIONS_MB) mb={}",
                         size >> 20));
    r->device->Release();
    return nullptr;
  }
  log_text(Level::Info, kModule,
           std::format("host ray tracing: on, the triangles' positions are copied into a pool mb={}", size >> 20));
  u8* data = nullptr;
  const auto counts = g_hooks.shared_buffer != nullptr ? g_hooks.shared_buffer(u64{kCountsDwords} * 4, &data)
                                                       : std::nullopt;
  if (!counts || data == nullptr) {
    release(r->pool);
    r->device->Release();
    return nullptr;
  }
  r->counts = *counts;
  r->counts_data = data;
  std::memset(data, 0, usize{kCountsDwords} * 4);
  const auto empty = make_empty(r->device);
  if (!empty) {
    release(r->counts);
    release(r->pool);
    r->device->Release();
    return nullptr;
  }
  r->empty = *empty;
  return r;
}

}  // namespace

void set_ready_hooks(const ReadyHooks& hooks) noexcept { g_hooks = hooks; }

std::optional<i32> device_tier(ID3D12Device* device) {
  D3D12_FEATURE_DATA_D3D12_OPTIONS5 o{};
  if (device == nullptr || FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o, sizeof o)))
    return std::nullopt;
  return static_cast<i32>(o.RaytracingTier);
}

std::optional<OwnedBuffer> make_empty(ID3D12Device5* device) {
  if (g_hooks.buffer == nullptr || g_hooks.run == nullptr) return std::nullopt;
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs{};
  inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
  inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
  D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
  device->GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &info);
  auto structure = g_hooks.buffer(info.ResultDataMaxSizeInBytes,
                                  D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, "ray tracing structure");
  if (!structure) return std::nullopt;
  auto scratch = g_hooks.buffer(std::max<u64>(info.ScratchDataSizeInBytes, 256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                "ray tracing scratch");
  if (!scratch) {
    release(*structure);
    return std::nullopt;
  }
  const bool ran = g_hooks.run([&](ID3D12GraphicsCommandList4* l) {
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc{};
    desc.DestAccelerationStructureData = structure->gpu;
    desc.Inputs = inputs;
    desc.ScratchAccelerationStructureData = scratch->gpu;
    l->BuildRaytracingAccelerationStructure(&desc, 0, nullptr);
  });
  // (the list ran: its scratch goes)
  release(*scratch);
  if (!ran) {
    release(*structure);
    return std::nullopt;
  }
  return structure;
}

const Ready* ready() {
  if (g_hooks.hooked == nullptr || !g_hooks.hooked()) return nullptr;
  const std::lock_guard held(g_lock);
  if (!g_tried) {
    g_tried = true;
    g_ready = make_ready();
    if (!g_ready)
      log_text(Level::Warn, kModule,
               "host ray tracing: off, the title's build, rehydrate and copy calls make no structures, and the "
               "dispatches of the programs translated with host queries are dropped");
    g_made = g_ready.get();
  }
  return g_ready.get();
}

const Ready* made() { return g_made.load(); }

i32 tier() { return g_tier.load(); }

void detail::reset_ready_for_test() {
  const std::lock_guard held(g_lock);
  if (g_ready) {
    release(g_ready->empty);
    release(g_ready->counts);
    release(g_ready->pool);
    if (g_ready->device != nullptr) g_ready->device->Release();
  }
  g_ready.reset();
  g_made = nullptr;
  g_tried = false;
  g_tier = 0;
  g_hooks = {};
}

}  // namespace larp::gpu::rt
