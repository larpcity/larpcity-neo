// Host ray tracing's passes (rt.rs): every source compiles as cs_5_1, every
// root shape serialises, every pass is made on a device where there is one,
// and the quantised positions on the CPU.
#include <windows.h>

#include <bit>
#include <cstdio>

#include "check.h"
#include "larp/gpu/rt_passes.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

struct Named {
  const char* what;
  std::string_view source;
  rt::RootShape shape;
};
const Named kAll[] = {
    {"packed indices", rt::kDecode, rt::kDecodeRoot},
    {"quantised positions", rt::kPositions, rt::kPositionsRoot},
    {"instances with their copies", rt::kInstances, rt::kInstancesRoot},
    {"triangle positions", rt::kTriangles, rt::kTrianglesRoot},
    {"copies of positions", rt::kCopy, rt::kCopyRoot},
};

ID3D12Device* device() {
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return nullptr;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  ID3D12Device* d = nullptr;
  if (create == nullptr ||
      FAILED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&d))))
    return nullptr;
  return d;
}

}  // namespace

TEST(gpu_rt_every_pass_compiles_and_has_its_root) {
  for (const auto& p : kAll) {
    const auto code = rt::compile(p.source);
    if (!code) std::printf("  %s: %s\n", p.what, code.error().c_str());
    CHK(code.has_value() && code->size() > 64 && code->starts_with("DXBC"));
    CHK(rt::root_blob(p.shape).has_value());
  }
  CHK(!rt::compile("[numthreads(1,1,1)] void main() { undeclared = 1; }").has_value());
  CHK(rt::kTrianglesRoot.constants == 16 && rt::kInstancesRoot.uavs == 3 && rt::kCopyRoot.srvs == 0);
}

TEST(gpu_rt_every_pass_is_made_on_a_device) {
  ID3D12Device* d = device();
  if (d == nullptr) {
    std::printf("  (no D3D12 device: the passes not made)\n");
    return;
  }
  for (const auto& p : kAll) {
    auto made = rt::pass(d, p.what, p.source, p.shape);
    CHK(made.has_value() && made->root != nullptr && made->pso != nullptr);
    if (made) {
      rt::Pass moved = std::move(*made);
      CHK(made->pso == nullptr && moved.pso != nullptr);
    }
  }
  // A source that does not compile has no pass.
  CHK(!rt::pass(d, "broken", "void main() {}", rt::kCopyRoot).has_value());
  d->Release();
}

TEST(gpu_rt_quantised_positions_on_the_cpu) {
  const auto f = [](float v) { return std::bit_cast<u32>(v); };
  // offset (1, 2, 3), scale (0.5, 0.25, 2).
  std::array<u32, 8> h{f(1), f(2), f(3), 2, f(0.5f), f(0.25f), f(2), 0};
  // a = d0 >> 8 = 4; b = (d1 & 0xFFFF) << 8 | d0 & 0xFF = 0x0108 = 264; c = d1 >> 16 = 5.
  const u32 d0 = (4u << 8) | 0x08, d1 = (5u << 16) | 0x01;
  CHK((rt::quantised(h, d0, d1) == std::array<float, 3>{3.0f, 68.0f, 13.0f}));
  h[3] = 0;
  CHK((rt::quantised(h, d0, d1) == std::array<float, 3>{13.0f, 68.0f, 3.0f}));
  h[3] = 1;
  CHK((rt::quantised(h, d0, d1) == std::array<float, 3>{68.0f, 13.0f, 3.0f}));
}
