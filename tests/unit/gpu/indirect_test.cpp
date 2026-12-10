// Indirect execution's arguments bounded on the GPU (indirect.rs): the
// tables by program, the layouts the clamp takes, its source as the Rust's
// tests ask it, and the Rust's hardware test of the clamp, on the host's
// device; then bound_split through the host-list hooks.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/indirect.h"

using namespace larp;
namespace ind = larp::gpu::indirect;
using ind::Bound;

namespace {

ID3D12Device* g_device = nullptr;

bool device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(create(nullptr, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
}

// A mapped shared UAV buffer (CPU write-back, GPU read and write), zeroed.
struct Shared {
  ID3D12Resource* buffer = nullptr;
  u32* p = nullptr;
};
Shared make_shared(u64 bytes) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_CUSTOM;
  heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
  heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = bytes;
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  Shared s;
  if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&s.buffer))))
    return {};
  void* p = nullptr;
  if (FAILED(s.buffer->Map(0, nullptr, &p))) return {};
  std::memset(p, 0, bytes);
  s.p = static_cast<u32*>(p);
  return s;
}

struct Run {
  ID3D12CommandQueue* queue = nullptr;
  ID3D12CommandAllocator* allocator = nullptr;
  ID3D12GraphicsCommandList* list = nullptr;
  bool open() {
    D3D12_COMMAND_QUEUE_DESC q{};
    q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    return SUCCEEDED(g_device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))) &&
           SUCCEEDED(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) &&
           SUCCEEDED(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, nullptr,
                                                 IID_PPV_ARGS(&list)));
  }
  bool run() {
    if (FAILED(list->Close())) return false;
    ID3D12CommandList* lists[1] = {list};
    queue->ExecuteCommandLists(1, lists);
    ID3D12Fence* fence = nullptr;
    if (FAILED(g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return false;
    queue->Signal(fence, 1);
    while (fence->GetCompletedValue() < 1) Sleep(1);
    fence->Release();
    return true;
  }
};

std::pair<u32, u32> two(const u32* p, usize at) { return {p[at], p[at + 1]}; }
std::array<u32, 3> three(const u32* p, usize at) { return {p[at], p[at + 1], p[at + 2]}; }

}  // namespace

TEST(gpu_indirect_bounded_by_program) {
  // Programs executed in parts: none.
  CHECK(!ind::bounded("2dc364df5d3278b8"));  // FinalGather_0_1_1_0
  CHECK(!ind::bounded("0ea6fac38d096770"));
  CHECK(!ind::bounded("e4a9f58e3acfcf7b"));
  // Bounds read.
  CHECK(ind::bounded("3b471c122be79b3e") == Bound::Cpu);     // BatchCullMeshlets
  CHECK(ind::bounded("0184869d6e47e5fa") == Bound::Writer);  // the first
  CHECK(ind::bounded("ff6fdf23ce0b9048") == Bound::Screen);  // the last
  CHECK(ind::bounded("7cd148448c6f5f5e") == Bound::Screen);
  // Any other program: unread.
  CHECK(ind::bounded("0000000000000000") == Bound::Unread);
  CHECK(ind::bounded("") == Bound::Unread);
  CHECK(ind::bounded("ffffffffffffffff") == Bound::Unread);
}

TEST(gpu_indirect_layouts_the_clamp_takes) {
  namespace d = ind::detail;
  CHECK(d::min_stride(0) == 16u);
  CHECK(d::min_stride(1) == 20u);
  CHECK(d::min_stride(2) == 12u);
  CHECK(d::min_stride(10) == 12u);
  CHECK(!d::min_stride(3));
  CHECK(d::validate_layout({0, 16, 70}, 0, std::nullopt) == 1120u);
  CHECK(d::validate_layout({2, 12, 1}, 4, 8) == 12u);
  CHECK(d::validate_layout({0, 32, 0}, 0, std::nullopt) == 0u);
  CHECK(!d::validate_layout({0, 12, 1}, 0, std::nullopt));  // below the kind's stride
  CHECK(!d::validate_layout({0, 18, 1}, 0, std::nullopt));  // not words
  CHECK(!d::validate_layout({0, 16, 1}, 2, std::nullopt));
  CHECK(!d::validate_layout({0, 16, 1}, 0, 6));
  CHECK(!d::validate_layout({7, 16, 1}, 0, std::nullopt));
  // Past u32::MAX bytes.
  CHECK(d::validate_layout({0, 16, 0x0fff'ffff}, 0, std::nullopt) == u64{0xffff'fff0});
  CHECK(!d::validate_layout({0, 16, 0x1000'0000}, 0, std::nullopt));
}

TEST(gpu_indirect_clamp_shader_uses_group_aggregated_atomics) {
  const std::string_view source = ind::detail::source();
  CHECK(source.starts_with("\ncbuffer Record : register(b0) {"));
  CHECK(source.ends_with("}\n"));
  CHECK(source.find("InterlockedAdd(budget[6], n, was)") != std::string_view::npos);
  CHECK(source.find("InterlockedAdd(budget[5], changed_count, was)") != std::string_view::npos);
  CHECK(source.find("InterlockedAdd(budget[6], 1u") == std::string_view::npos);
  CHECK(source.find("InterlockedAdd(budget[5], 1u") == std::string_view::npos);
  CHECK(source.find("if (c > BUDGET - total_cost) {\n                total_cost = BUDGET + 1u;\n                break;\n"
                    "            }") != std::string_view::npos);
}

TEST(gpu_indirect_clamp_shader_executes_bit_exact_on_hardware) {
  if (!device()) {
    std::printf("(no D3D12 device at feature level 12_0: the clamp not run)\n");
    return;
  }
  const auto clamp = ind::detail::make_for(g_device);
  CHECK(clamp.has_value());
  if (!clamp) return;
  const auto& c = *clamp;

  // 1. Multi-group draw clamping fast path (70 records across 2 groups: 69
  // valid + 1 sentinel).
  auto src = make_shared(4096), dst = make_shared(4096), budget = make_shared(256);
  // 1b. Single-group budget saturation slow path (deterministic lane order).
  auto ov_src = make_shared(256), ov_dst = make_shared(256), ov_budget = make_shared(256);
  // 2. The compute split (kInParts) of 115,200 groups in x.
  auto split_src = make_shared(256), split_dst = make_shared(256), split_budget = make_shared(256);
  // 3. Mesh indirect (kind 10), 3 records: 2 valid (10, 50) + 1 invalid.
  auto mesh_src = make_shared(256), mesh_dst = make_shared(256), mesh_budget = make_shared(256);
  // 4. Upper-bound saturation: 64 draw records each at the most per-record
  // cost (1 vertex, 2^26 instances): only the first 2 (2 * 2^26 = BUDGET)
  // pass.
  auto wrap_src = make_shared(4096), wrap_dst = make_shared(4096), wrap_budget = make_shared(256);
  for (const auto* s : {&src, &dst, &budget, &ov_src, &ov_dst, &ov_budget, &split_src, &split_dst, &split_budget,
                        &mesh_src, &mesh_dst, &mesh_budget, &wrap_src, &wrap_dst, &wrap_budget})
    CHECK(s->p != nullptr);
  if (src.p == nullptr || wrap_budget.p == nullptr) return;

  for (u32 i = 0; i < 70; ++i) {
    const usize base = usize{i} * 4;
    if (i == 5) {
      // An unfilled sentinel slot (>= 2^23): clamped to (0, 0), changed.
      src.p[base] = 1u << 24;
      src.p[base + 1] = 1;
    } else {
      src.p[base] = 100;
      src.p[base + 1] = 3;
    }
    src.p[base + 2] = 7;
    src.p[base + 3] = 11;
  }
  for (u32 i = 0; i < 4; ++i) {
    const usize base = usize{i} * 4;
    ov_src.p[base] = i == 3 ? 0 : 500;
    ov_src.p[base + 1] = i == 3 ? 0 : 2;  // cost 1,000 each
    ov_src.p[base + 2] = i;
    ov_src.p[base + 3] = i + 10;
  }
  // Room for 2,500: records 0 and 1 fit (2,000), record 2 overflows (1,000 >
  // 500), record 3 costs 0 and still passes unchanged.
  ov_budget.p[0] = (1u << 27) - 2'500;
  split_src.p[0] = 115'200;
  split_src.p[1] = 1;
  split_src.p[2] = 1;
  const u32 mesh[9] = {10, 1, 1, 50, 1, 1, UINT32_MAX, 1, 1};
  std::memcpy(mesh_src.p, mesh, sizeof mesh);
  for (u32 i = 0; i < 64; ++i) {
    const usize base = usize{i} * 4;
    wrap_src.p[base] = 1;
    wrap_src.p[base + 1] = 1u << 26;
    wrap_src.p[base + 2] = i;
    wrap_src.p[base + 3] = i + 1;
  }

  Run run;
  CHECK(run.open());
  namespace d = ind::detail;
  const auto gpu = [](const Shared& s) { return s.buffer->GetGPUVirtualAddress(); };
  CHECK(d::record_clamp_at(c, run.list, dst.buffer, 0, gpu(budget), src.buffer, 0, std::nullopt, {0, 16, 70}, 0));
  CHECK(d::record_clamp_at(c, run.list, ov_dst.buffer, 0, gpu(ov_budget), ov_src.buffer, 0, std::nullopt, {0, 16, 4},
                           0));
  CHECK(d::record_clamp_at(c, run.list, split_dst.buffer, 0, gpu(split_budget), split_src.buffer, 0, std::nullopt,
                           {2, 12, 1}, d::kInParts));
  CHECK(d::record_clamp_at(c, run.list, mesh_dst.buffer, 0, gpu(mesh_budget), mesh_src.buffer, 0, std::nullopt,
                           {10, 12, 3}, 0));
  CHECK(d::record_clamp_at(c, run.list, wrap_dst.buffer, 0, gpu(wrap_budget), wrap_src.buffer, 0, std::nullopt,
                           {0, 16, 64}, 0));
  // Layouts and addresses the clamp does not take: nothing recorded.
  CHECK(!d::record_clamp_at(c, run.list, dst.buffer, 0, gpu(budget), src.buffer, 0, std::nullopt, {0, 12, 1}, 0));
  CHECK(!d::record_clamp_at(c, run.list, dst.buffer, 2, gpu(budget), src.buffer, 0, std::nullopt, {0, 16, 1}, 0));
  CHECK(!d::record_clamp_at(c, run.list, dst.buffer, 0, gpu(budget) + 2, src.buffer, 0, std::nullopt, {0, 16, 1}, 0));
  CHECK(run.run());

  // Case 1: record 5 the sentinel, 0; all 69 valid kept.
  CHECK(three(dst.p, 0) == (std::array<u32, 3>{100, 3, 7}) && dst.p[3] == 11);
  CHECK(two(dst.p, 5 * 4) == std::make_pair(0u, 0u));
  CHECK(two(dst.p, 69 * 4) == std::make_pair(100u, 3u));
  CHECK(budget.p[0] == 69 * 300);
  CHECK(budget.p[1] == 0);  // a non-mesh dispatch does not touch largest_asked
  CHECK(budget.p[2] == 0);  // nor all_asked
  CHECK(budget.p[5] == 1);  // only the sentinel changed
  CHECK(budget.p[6] == 70);
  // Case 1b: the budget saturates.
  CHECK(two(ov_dst.p, 0) == std::make_pair(500u, 2u));
  CHECK(two(ov_dst.p, 4) == std::make_pair(500u, 2u));
  CHECK(two(ov_dst.p, 8) == std::make_pair(0u, 0u));
  CHECK(two(ov_dst.p, 12) == std::make_pair(0u, 0u));
  CHECK(ov_budget.p[0] == 1u << 27);
  CHECK(ov_budget.p[5] == 1);
  CHECK(ov_budget.p[6] == 4);
  // Case 2: 65,535 + 49,665 = 115,200.
  CHECK(three(split_dst.p, 0) == (std::array<u32, 3>{65'535, 1, 1}));
  CHECK(three(split_dst.p, 3) == (std::array<u32, 3>{49'665, 1, 1}));
  CHECK(split_budget.p[0] == 115'200 * 64);
  CHECK(split_budget.p[5] == 0);
  CHECK(split_budget.p[6] == 1);
  // Case 3: mesh 10 + 50 kept, u32::MAX clamped to 0.
  CHECK(three(mesh_dst.p, 0) == (std::array<u32, 3>{10, 1, 1}));
  CHECK(three(mesh_dst.p, 3) == (std::array<u32, 3>{50, 1, 1}));
  CHECK(three(mesh_dst.p, 6) == (std::array<u32, 3>{0, 0, 0}));
  CHECK(mesh_budget.p[0] == 60 * 128);
  CHECK(mesh_budget.p[1] == 50);  // largest_asked
  CHECK(mesh_budget.p[2] == 60);  // all_asked
  CHECK(mesh_budget.p[5] == 1);
  CHECK(mesh_budget.p[6] == 3);
  // Case 4: only records 0 and 1 fit.
  bool all = true;
  for (usize i = 0; i < 64; ++i) {
    const auto want = i < 2 ? std::make_pair(1u, 1u << 26) : std::make_pair(0u, 0u);
    if (two(wrap_dst.p, i * 4) != want) {
      std::printf("record %zu mismatch in the 64 x 2^26 saturation test\n", i);
      all = false;
    }
  }
  CHECK(all);
  CHECK(wrap_budget.p[0] == 1u << 27);
  CHECK(wrap_budget.p[5] == 62);
  CHECK(wrap_budget.p[6] == 64);
}

namespace {
Shared g_scratch;
Shared g_budget;
ID3D12GraphicsCommandList* g_list = nullptr;
u64 g_used = 0;
int g_barriers = 0;
}  // namespace

TEST(gpu_indirect_bound_split_records_the_parts_into_the_lists_scratch) {
  if (!device()) {
    std::printf("(no D3D12 device at feature level 12_0: bound_split not run)\n");
    return;
  }
  const auto* list = reinterpret_cast<const gpu::list::HostList*>(&g_used);
  auto src = make_shared(256);
  g_scratch = make_shared(256);
  g_budget = make_shared(256);
  CHECK(src.p != nullptr && g_scratch.p != nullptr && g_budget.p != nullptr);
  if (src.p == nullptr || g_scratch.p == nullptr || g_budget.p == nullptr) return;
  // A one-dimensional record (only those are split) at byte 12, after
  // another.
  const u32 records[6] = {9, 9, 9, 70'000, 1, 1};
  std::memcpy(src.p, records, sizeof records);
  Run run;
  CHECK(run.open());
  g_list = run.list;
  g_used = 24;  // the first 24 bytes taken by an earlier clamp

  // (The clamp is made once for the run, as the Rust's OnceLock: with the
  // host device given before the first use.)
  ind::IndirectHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.host_list_budget = [](const gpu::list::HostList*) -> std::optional<u64> {
    return g_budget.buffer->GetGPUVirtualAddress();
  };
  hooks.host_list_indirect_slot = [](const gpu::list::HostList*,
                                     u64 size) -> std::optional<std::pair<ID3D12Resource*, u64>> {
    const u64 at = g_used;
    g_used += size;
    return std::make_pair(g_scratch.buffer, at);
  };
  hooks.host_list_commands = [](const gpu::list::HostList*) { return g_list; };
  ind::set_indirect_hooks(hooks);
  const auto saved = gpu::barriers::barriers_hooks();
  auto counted = saved;
  counted.host_list_noted_barrier = [](const gpu::list::HostList*) { ++g_barriers; };
  counted.host_list7 = nullptr;
  gpu::barriers::set_barriers_hooks(counted);

  CHECK(ind::own_pipeline() != nullptr);
  // A record the clamp does not take: nothing, no slot taken.
  CHECK(!ind::bound_split(list, src.buffer, 2));
  CHECK(g_used == 24 && g_barriers == 0);
  const auto slot = ind::bound_split(list, src.buffer, 12);
  CHECK(slot.has_value());
  CHECK(slot && slot->first == g_scratch.buffer && slot->second == 24);
  CHECK(g_used == 24 + ind::kSplit * ind::kPartBytes);
  CHECK(g_barriers == 1);  // the global barrier after the clamp
  CHECK(run.run());
  CHECK(three(g_scratch.p, 6) == (std::array<u32, 3>{65'535, 1, 1}));
  CHECK(three(g_scratch.p, 9) == (std::array<u32, 3>{4'465, 1, 1}));
  CHECK(g_scratch.p[0] == 0 && g_scratch.p[5] == 0);  // the earlier clamp's place untouched
  CHECK(g_budget.p[0] == 70'000u * 64);
  CHECK(g_budget.p[6] == 1);

  gpu::barriers::set_barriers_hooks(saved);
  ind::set_indirect_hooks({});
}
