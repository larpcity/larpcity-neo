// host.rs's device checks at its making and its adapter's answers (gpu/host_adapter.h). The Rust's tests of this
// section are of the pure verdicts (host_pure_test.cpp) and nvidia_driver_version_from_umd's (ported here); these add the checks'
// exits and lines on stand-ins, a budget change said, and the vendor answers.
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_pure.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

bool has(std::string_view s, std::string_view part) { return s.find(part) != std::string_view::npos; }

struct Dev {
  i32 bary_hr = 0, bary = 1, mesh = 1, model = 0x66, rt_hr = 0, rt = 11;
};
const Dev& dev(ID3D12Device* d) { return *reinterpret_cast<const Dev*>(d); }
std::vector<std::string> g_said;
std::vector<i32> g_exits;
ho::MemoryInfo g_own{}, g_shared{};
ho::AdapterInfo g_desc;
i64 g_umd = 0;

void stand_ins() {
  g_said.clear();
  g_exits.clear();
  ho::DeviceCalls c;
  c.check_feature = [](ID3D12Device* d, ho::Feature f, ho::Features* io) -> i32 {
    switch (f) {
      case ho::Feature::Options3: io->barycentrics = dev(d).bary != 0; return dev(d).bary_hr;
      case ho::Feature::Options7: io->mesh_tier = dev(d).mesh; return 0;
      case ho::Feature::ShaderModel: io->shader_model = dev(d).model; return 0;
      case ho::Feature::Options5: io->raytracing_tier = dev(d).rt; return dev(d).rt_hr;
      default: return -1;
    }
  };
  c.log = [](Level, std::string_view text) { g_said.emplace_back(text); };
  ho::set_device_calls(c);
  ho::AdapterCalls a;
  a.memory = [](void*, u32 group, ho::MemoryInfo* out) -> i32 {
    *out = group == ho::kSegmentLocal ? g_own : g_shared;
    return 0;
  };
  a.desc = [](void*, ho::AdapterInfo* out) -> i32 {
    *out = g_desc;
    return 0;
  };
  a.umd_version = [](void*, i64* out) -> i32 {
    *out = g_umd;
    return 0;
  };
  a.exit = [](i32 code) { g_exits.push_back(code); };
  a.frame = [] { return u64{77}; };
  ho::set_adapter_calls(a);
}

void restore() {
  ho::set_device_calls(ho::DeviceCalls{});
  ho::set_adapter_calls(ho::AdapterCalls{});
}

}  // namespace

TEST(gpu_host_adapter_nvidia_driver_version_from_umd) {
  // The Rust's: UMD 32.0.15.7628 is 576.28, 31.0.15.4617 is 546.17, 32.0.16.1664 is 616.64.
  CK(ho::nvidia_driver_version_from_umd(0x0020'0000'000f'1dccull) == 57'628);
  CK(ho::nvidia_driver_version_from_umd(0x001f'0000'000f'1209ull) == 54'617);
  CK(ho::nvidia_driver_version_from_umd(0x0020'0000'0010'0680ull) == 61'664);
}

TEST(gpu_host_adapter_shader_caps_refuse_and_exit) {
  stand_ins();
  Dev ok;
  ho::require_shader_caps(reinterpret_cast<ID3D12Device*>(&ok), false);
  CK(g_exits.empty());
  CK(g_said.empty());
  Dev no_bary;
  no_bary.bary = 0;
  ho::require_shader_caps(reinterpret_cast<ID3D12Device*>(&no_bary), false);
  CK(g_exits == std::vector<i32>{ho::EXIT_UNSUPPORTED_GPU});
  REQUIRE(g_said.size() == 1);
  CK(has(g_said[0], "SV_Barycentrics"));
  Dev unknown;
  unknown.bary_hr = -1;
  g_said.clear();
  ho::require_shader_caps(reinterpret_cast<ID3D12Device*>(&unknown), false);
  CK(g_exits.size() == 1);
  REQUIRE(g_said.size() == 1);
  CK(has(g_said[0], "support could not be read"));
  restore();
}

TEST(gpu_host_adapter_ray_queries_by_tier_and_switch) {
  stand_ins();
  Dev d;
  d.rt = 0;
  ho::require_ray_queries(reinterpret_cast<ID3D12Device*>(&d), false, true);
  CK(g_exits.empty());
  REQUIRE(g_said.size() == 1);
  CK(has(g_said[0], "run anyway (LARP_ALLOW_NO_RT)") && g_said[0].ends_with(" tier=0.0"));
  ho::require_ray_queries(reinterpret_cast<ID3D12Device*>(&d), false, false);
  CK(g_exits == std::vector<i32>{ho::EXIT_UNSUPPORTED_GPU});
  d.rt = 11;
  g_said.clear();
  ho::require_ray_queries(reinterpret_cast<ID3D12Device*>(&d), true, false);
  CK(g_said.empty());
  d.rt_hr = -1;
  CK(!ho::raytracing_tier(reinterpret_cast<ID3D12Device*>(&d)).has_value());
  restore();
}

TEST(gpu_host_adapter_a_budget_move_is_said_once) {
  stand_ins();
  int fake = 0;
  g_own = {u64{8000} << 20, u64{1000} << 20, 0, 0};
  g_shared = {u64{16000} << 20, u64{50} << 20, 0, 0};
  (void)ho::video_memory(&fake);
  g_said.clear();
  g_own[0] = u64{7900} << 20;  // 100 MB: not said
  const auto small = ho::video_memory(&fake);
  REQUIRE(small.has_value());
  CK((*small)[0] == (u64{7900} << 20) && (*small)[2] == (u64{16000} << 20));
  CK(g_said.empty());
  g_own[0] = u64{7000} << 20;  // 900 MB: said, with the groups
  (void)ho::video_memory(&fake);
  REQUIRE(g_said.size() == 2);
  CK(g_said[0] == "card memory: the system changed its budget from 7900 MB to 7000 MB (frame 77); at the last look "
                  "1000 MB of the card's and 50 MB of the PC's shared memory were in use");
  CK(has(g_said[1], "right after that change: the card's own: budget 7000 MB"));
  CK(!ho::video_memory(nullptr).has_value());
  restore();
}

TEST(gpu_host_adapter_vendor_answers) {
  stand_ins();
  int fake = 0;
  g_desc = ho::AdapterInfo{};
  const std::u16string_view name = u"NVIDIA GeForce RTX 5080";
  for (usize i = 0; i < name.size(); ++i) g_desc.description[i] = name[i];
  g_desc.vendor = 0x10de;
  g_desc.dedicated = u64{16} << 30;
  g_umd = static_cast<i64>((u64{32} << 48) | (u64{16} << 16) | 6164);
  CK(ho::adapter_memory(&fake) == (u64{16} << 30));
  CK(!ho::is_amd(&fake) && ho::is_discrete_nvidia(&fake));
  CK(ho::is_nvidia_blackwell_of(&fake, false) && !ho::is_nvidia_blackwell_of(&fake, true));
  CK(ho::nvidia_driver_version_of(&fake, false) == std::optional<u32>{66164});
  CK(!ho::nvidia_driver_version_of(&fake, true).has_value());
  g_desc.vendor = 0x1002;
  CK(ho::is_amd(&fake) && !ho::is_discrete_nvidia(&fake) && !ho::is_nvidia_blackwell_of(&fake, false));
  CK(ho::adapter_memory(nullptr) == 0 && !ho::is_amd(nullptr));
  restore();
}
