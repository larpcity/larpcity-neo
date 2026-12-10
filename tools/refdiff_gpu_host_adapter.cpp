// `refdiff gpu-host-adapter <n>` (the Rust side: host.rs's lines verbatim with the same driver on stand-ins): per case
// one of 4 groups: Host's video_memory (its said budget changes across cases), video_memory_groups and
// log_video_memory; the adapter's answers (adapter_memory, is_amd, is_discrete_nvidia, is_nvidia_blackwell,
// nvidia_driver_version and _from_umd); require_shader_caps; raytracing_tier and require_ray_queries. The stand-ins
// say each call. Never two draws of the Mix in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_device.h"

using namespace larp;

namespace {

namespace ho = larp::gpu::host;

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

constexpr std::array<u32, 6> CODES = {0x8000'4005, 0x887A'0004, 0x8007'000E, 0x887A'0005, 0x887A'0022, 0x8007'0057};
constexpr std::array<std::u16string_view, 14> NAMES = {
    u"NVIDIA GeForce RTX 5060 Laptop GPU", u"NVIDIA GeForce RTX 5070 Ti",
    u"NVIDIA RTX PRO 6000 Blackwell Workstation Edition", u"NVIDIA GeForce RTX 4070 Ti SUPER", u"Quadro RTX 5000",
    u"NVIDIA RTX 5000 Ada Generation", u"nvidia geforce rtx 5090", u"AMD Radeon RX 7900 XTX", u"", u"rtx 50-ada",
    u"RTX 500", u"blackwell", u"été RTX 50", u"Intel(R) Arc"};

std::string g_log;
void say(std::string_view text) {
  g_log += text;
  g_log += '\n';
}
std::string hex(i32 code) { return std::format("{:#x}", static_cast<u32>(code)); }

i32 code(Mix& m) {
  const u32 pick = m.below(7);
  if (pick < 6) return static_cast<i32>(CODES[pick]);
  const u32 r = static_cast<u32>(m.next());
  return static_cast<i32>(r | 0x8000'0000u);
}
// An HRESULT that is 0 (answered) `ok` times in `of`.
i32 answer(Mix& m, u32 ok, u32 of) {
  const u32 pick = m.below(of);
  return pick < ok ? 0 : code(m);
}
u64 big(Mix& m) {
  const u32 shift = m.below(64);
  const u64 v = m.next();
  return v >> shift;
}
std::string opt4(const std::optional<std::array<u64, 4>>& v) {
  return v ? std::format("Some {} {} {} {}", (*v)[0], (*v)[1], (*v)[2], (*v)[3]) : std::string("None");
}

// The stand-in device: its features' answers.
struct Script {
  u32 id = 0;
  i32 bary_hr = 0, bary = 0, tier_hr = 0, tier = 0, model_hr = 0, model = 0, rt_hr = 0, rt = 0;
};
const Script& of(ID3D12Device* device) { return *reinterpret_cast<const Script*>(device); }
ID3D12Device* as_device(Script& s) { return reinterpret_cast<ID3D12Device*>(&s); }

// The stand-in adapter.
struct AdapterSc {
  u32 id = 0;
  std::vector<i32> hrs;
  usize next = 0;
  std::array<ho::MemoryInfo, 2> groups{};
  i32 desc_hr = 0;
  ho::AdapterInfo desc;
  i32 umd_hr = 0;
  i64 umd = 0;
};

bool g_wine = false;
u64 g_frame = 0;
u64 g_prev = 0;

void install() {
  ho::DeviceCalls c;
  c.check_feature = [](ID3D12Device* device, ho::Feature f, ho::Features* io) -> i32 {
    const Script& s = of(device);
    say(std::format("q {} feature {}", s.id, static_cast<u32>(f)));
    switch (f) {
      case ho::Feature::Options3: io->barycentrics = s.bary != 0; return s.bary_hr;
      case ho::Feature::Options7: io->mesh_tier = s.tier; return s.tier_hr;
      case ho::Feature::ShaderModel:
        say(std::format("q {} asks model {:#x}", s.id, io->shader_model));
        io->shader_model = s.model;
        return s.model_hr;
      case ho::Feature::Options5: io->raytracing_tier = s.rt; return s.rt_hr;
      default: std::abort();
    }
  };
  c.release = [](void*) {};
  c.log = [](Level level, std::string_view text) {
    const char* name = level == Level::Error  ? "ERROR"
                       : level == Level::Warn ? "WARN"
                       : level == Level::Info ? "INFO"
                       : level == Level::Debug ? "DEBUG"
                                               : "TRACE";
    say(std::format("{} {}", name, text));
  };
  ho::set_device_calls(c);
  ho::AdapterCalls a;
  a.memory = [](void* adapter, u32 group, ho::MemoryInfo* out) -> i32 {
    AdapterSc& s = *static_cast<AdapterSc*>(adapter);
    const usize k = s.next++;
    const i32 hr = k < s.hrs.size() ? s.hrs[k] : 0;
    say(std::format("a {} memory 0 {} {}", s.id, group, hex(hr)));
    *out = s.groups[group];
    return hr;
  };
  a.desc = [](void* adapter, ho::AdapterInfo* out) -> i32 {
    const AdapterSc& s = *static_cast<AdapterSc*>(adapter);
    say(std::format("a {} desc {}", s.id, hex(s.desc_hr)));
    if (s.desc_hr >= 0) *out = s.desc;
    return s.desc_hr;
  };
  a.umd_version = [](void* adapter, i64* out) -> i32 {
    const AdapterSc& s = *static_cast<AdapterSc*>(adapter);
    say(std::format("a {} umd {}", s.id, hex(s.umd_hr)));
    if (s.umd_hr >= 0) *out = s.umd;
    return s.umd_hr;
  };
  a.exit = [](i32 code) { say(std::format("EXIT {}", code)); };
  a.frame = [] { return g_frame; };
  ho::set_adapter_calls(a);
}

std::unique_ptr<AdapterSc> adapter(Mix& m, u32 id) {
  if (m.below(10) == 0) return nullptr;
  auto a = std::make_unique<AdapterSc>();
  a->id = id;
  const u32 n = m.below(5);
  for (u32 i = 0; i < n; ++i) a->hrs.push_back(answer(m, 5, 6));
  const u64 prev = g_prev;
  const u64 delta = m.below(1u << 29);
  const u32 pick = m.below(5);
  u64 budget = 0;
  switch (pick) {
    case 0: budget = 0; break;
    case 1: budget = prev + delta; break;
    case 2: budget = prev - delta; break;
    case 3: budget = prev; break;
    default: budget = big(m); break;
  }
  g_prev = budget;
  a->groups[0][0] = budget;
  for (usize g = 0; g < 2; ++g) {
    for (usize f = 0; f < 4; ++f) {
      if (g == 0 && f == 0) continue;
      a->groups[g][f] = big(m);
    }
  }
  a->desc_hr = answer(m, 3, 4);
  const u32 vpick = m.below(5);
  switch (vpick) {
    case 0:
    case 1: a->desc.vendor = 0x10de; break;
    case 2: a->desc.vendor = 0x1002; break;
    case 3: a->desc.vendor = 0x8086; break;
    default: a->desc.vendor = static_cast<u32>(m.next()); break;
  }
  const u32 dpick = m.below(3);
  if (dpick == 0) {
    a->desc.dedicated = 0;
  } else {
    a->desc.dedicated = big(m);
  }
  const std::u16string_view name = NAMES[m.below(14)];
  for (usize k = 0; k < name.size(); ++k) a->desc.description[k] = static_cast<u16>(name[k]);
  const u32 fill = m.below(8);
  if (fill == 0) {
    // No NUL: the rest filled.
    for (usize k = name.size(); k < 128; ++k) a->desc.description[k] = static_cast<u16>(0x41 + k % 26);
  } else if (fill == 1) {
    a->desc.description[name.size()] = 0xD800;
  }
  a->umd_hr = answer(m, 3, 4);
  a->umd = static_cast<i64>(m.next());
  return a;
}

void memory(Mix& m, std::string& out) {
  g_frame = m.next() % 100'000;
  std::unique_ptr<AdapterSc> a = adapter(m, 1);
  out += std::format("vm {}\n", opt4(ho::video_memory(a.get())));
  const u32 more = m.below(3);
  if (more == 0) {
    const auto g = ho::video_memory_groups(a.get());
    if (g) {
      out += std::format("groups {} {}\n", opt4((*g)[0]), opt4((*g)[1]));
    } else {
      out += "groups None\n";
    }
  } else if (more == 1) {
    ho::log_video_memory(a.get(), "at a look");
  }
}

void vendor(Mix& m, std::string& out) {
  g_wine = m.below(4) == 0;
  std::unique_ptr<AdapterSc> a = adapter(m, 2);
  out += std::format("memory {}\n", ho::adapter_memory(a.get()));
  out += std::format("amd {}\n", ho::is_amd(a.get()));
  out += std::format("nvidia {}\n", ho::is_discrete_nvidia(a.get()));
  out += std::format("blackwell {}\n", ho::is_nvidia_blackwell_of(a.get(), g_wine));
  const std::optional<u32> v = ho::nvidia_driver_version_of(a.get(), g_wine);
  out += v ? std::format("version Some {}\n", *v) : std::string("version None\n");
  const u64 umd = m.next();
  out += std::format("umd {}\n", ho::nvidia_driver_version_from_umd(umd));
}

void shader_caps(Mix& m, std::string& out) {
  const bool wine = m.below(3) == 0;
  Script s;
  s.id = 5;
  s.bary_hr = answer(m, 3, 4);
  s.bary = static_cast<i32>(std::min(m.below(3), 1u));
  s.tier_hr = answer(m, 3, 4);
  const u32 tier_pick = m.below(3);
  s.tier = std::array<i32, 3>{0, 1, 81}[tier_pick];
  s.model_hr = answer(m, 3, 4);
  const u32 model_pick = m.below(4);
  s.model = std::array<i32, 4>{0x65, 0x66, 0x67, 0x60}[model_pick];
  ho::require_shader_caps(as_device(s), wine);
  out += "done\n";
}

void rays(Mix& m, std::string& out) {
  const bool wine = m.below(3) == 0;
  const bool allow = m.below(3) == 0;
  Script s;
  s.id = 6;
  s.rt_hr = answer(m, 4, 5);
  const u32 pick = m.below(5);
  switch (pick) {
    case 0: s.rt = 0; break;
    case 1: s.rt = 10; break;
    case 2: s.rt = 11; break;
    case 3: s.rt = 12; break;
    default: s.rt = static_cast<i32>(m.next()); break;
  }
  const std::optional<i32> tier = ho::raytracing_tier(as_device(s));
  out += tier ? std::format("tier Some({})\n", *tier) : std::string("tier None\n");
  ho::require_ray_queries(as_device(s), wine, allow);
  out += "done\n";
}

}  // namespace

int gpu_host_adapter_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-adapter") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  Mix m{0x4057'ada3};
  std::string all;
  for (u64 i = 0; i < n; ++i) {
    const u32 g = m.below(4);
    std::string out;
    switch (g) {
      case 0: memory(m, out); break;
      case 1: vendor(m, out); break;
      case 2: shader_caps(m, out); break;
      default: rays(m, out); break;
    }
    all += std::format("c{} g{}\n", i, g);
    all += g_log;
    g_log.clear();
    all += out;
    if (all.size() > (1u << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
