// Host ray tracing's set-up (rt.rs): off without the builder's hooks, a host
// or tier 1.1; on a device that has it (where this machine has one), the
// passes, the pool, the counters' buffer (zeroed) and the empty top level,
// built and run, made once.
#include <windows.h>

#include <cstdio>
#include <vector>

#include "check.h"
#include "larp/gpu/rt_ready.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

ID3D12Device* g_device = nullptr;
bool g_hooked = true;
int g_runs = 0;
int g_pools = 0;

ID3D12Device* make_device() {
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return nullptr;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  ID3D12Device* d = nullptr;
  if (create == nullptr ||
      FAILED(create(nullptr, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&d))))
    return nullptr;
  return d;
}

std::optional<rt::OwnedBuffer> committed(u64 size, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state, bool uav) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = type;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = (std::max<u64>(size, 256) + 255) / 256 * 256;
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  d.Flags = uav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
  ID3D12Resource* r = nullptr;
  if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, __uuidof(ID3D12Resource),
                                               reinterpret_cast<void**>(&r))))
    return std::nullopt;
  return rt::OwnedBuffer{r, r->GetGPUVirtualAddress()};
}

bool run(const std::function<void(ID3D12GraphicsCommandList4*)>& record) {
  ++g_runs;
  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ID3D12CommandQueue* queue = nullptr;
  ID3D12CommandAllocator* alloc = nullptr;
  ID3D12GraphicsCommandList4* list = nullptr;
  ID3D12Fence* fence = nullptr;
  bool ok = SUCCEEDED(g_device->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&queue))) &&
            SUCCEEDED(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator),
                                                       reinterpret_cast<void**>(&alloc))) &&
            SUCCEEDED(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr,
                                                  __uuidof(ID3D12GraphicsCommandList4), reinterpret_cast<void**>(&list))) &&
            SUCCEEDED(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&fence)));
  if (ok) {
    record(list);
    ok = SUCCEEDED(list->Close());
  }
  if (ok) {
    ID3D12CommandList* lists[] = {list};
    queue->ExecuteCommandLists(1, lists);
    queue->Signal(fence, 1);
    const HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    fence->SetEventOnCompletion(1, e);
    WaitForSingleObject(e, 10000);
    CloseHandle(e);
    ok = fence->GetCompletedValue() == 1 && SUCCEEDED(g_device->GetDeviceRemovedReason());
  }
  for (IUnknown* p : {static_cast<IUnknown*>(fence), static_cast<IUnknown*>(list), static_cast<IUnknown*>(alloc),
                      static_cast<IUnknown*>(queue)})
    if (p != nullptr) p->Release();
  return ok;
}

void install() {
  rt::detail::reset_ready_for_test();
  g_hooked = true;
  g_runs = 0;
  g_pools = 0;
  rt::ReadyHooks h;
  h.hooked = [] { return g_hooked; };
  h.device = [] { return g_device; };
  h.buffer = [](u64 size, D3D12_RESOURCE_STATES state, std::string_view) {
    return committed(size, D3D12_HEAP_TYPE_DEFAULT, state, true);
  };
  h.shared_buffer = [](u64 size, u8** data) -> std::optional<rt::OwnedBuffer> {
    auto b = committed(size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
    if (b && FAILED(b->resource->Map(0, nullptr, reinterpret_cast<void**>(data)))) return std::nullopt;
    if (b) std::memset(*data, 0xAB, size);  // made zero by the set-up
    return b;
  };
  h.pool = [](u64 size) {
    ++g_pools;
    return committed(size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
  };
  h.pool_bytes = [] { return u64{1} << 20; };
  h.run = run;
  rt::set_ready_hooks(h);
}

}  // namespace

TEST(gpu_rt_host_ray_tracing_is_off_without_hooks_or_a_host) {
  rt::detail::reset_ready_for_test();
  CHK(rt::ready() == nullptr && rt::made() == nullptr);
  rt::ReadyHooks h;
  h.hooked = [] { return true; };
  h.device = []() -> ID3D12Device* { return nullptr; };
  rt::set_ready_hooks(h);
  CHK(rt::ready() == nullptr && rt::made() == nullptr && rt::tier() == 0);
  CHK(!rt::device_tier(nullptr));
  CHK(rt::kCountDwords <= rt::kPositionCountsAt && rt::kCountsDwords == 8500 + 16);
  rt::detail::reset_ready_for_test();
}

TEST(gpu_rt_host_ray_tracing_is_made_once_on_a_tier_1_1_device) {
  if (g_device == nullptr) g_device = make_device();
  if (g_device == nullptr) {
    std::printf("  (no D3D12 device: the set-up not made)\n");
    return;
  }
  install();
  // Not hooked: not made, not tried.
  g_hooked = false;
  CHK(rt::ready() == nullptr && g_pools == 0);
  g_hooked = true;
  const auto t = rt::device_tier(g_device);
  CHK(t.has_value());
  const rt::Ready* r = rt::ready();
  CHK(rt::tier() == t.value_or(-1));
  if (t.value_or(0) < D3D12_RAYTRACING_TIER_1_1) {
    std::printf("  (tier below 1.1: host ray tracing off, as it should be)\n");
    CHK(r == nullptr && g_pools == 0);
    rt::detail::reset_ready_for_test();
    return;
  }
  REQUIRE(r != nullptr);
  CHK(rt::made() == r && rt::ready() == r && g_runs == 1 && g_pools == 1);
  CHK(r->device != nullptr && r->decode.pso != nullptr && r->instances.pso != nullptr && r->copy.root != nullptr);
  CHK(r->empty.resource != nullptr && r->empty.gpu % 256 == 0 && r->pool.gpu != 0 && r->counts.gpu != 0);
  bool zeroed = true;
  for (u32 i = 0; i < rt::kCountsDwords * 4; ++i) zeroed = zeroed && r->counts_data[i] == 0;
  CHK(zeroed);
  rt::detail::reset_ready_for_test();
}
