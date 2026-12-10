// `refdiff gpu-host-answers <n>` (the Rust side: host.rs's lines verbatim with the same driver on stand-ins): per case
// a stand-in device and adapter, the process's Host cell not made yet, made without a host or made with the case's
// Host, then one of 2 groups: Host's answers asked once (mesh_shaders, format_casting, device10, depth_bounds,
// is_nvidia_blackwell, nvidia_driver_version), each asked any number of times; or the hooks fill_host_hooks fills
// (host_report's, hostmem's, cardmem's, texheap's and draw's), asked as the Rust asks it where each is used. The
// stand-ins say each call. Never two draws of the Mix in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/gpu/cardmem.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/texheap.h"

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
  i32 tier_hr = 0, tier = 0, model_hr = 0, model = 0, o12_hr = 0, relaxed = 0, bounds_hr = 0, bounds = 0;
  i32 device10 = 0, removed = 0;
};
const Script& of(ID3D12Device* device) { return *reinterpret_cast<const Script*>(device); }
ID3D12Device* as_device(Script& s) { return reinterpret_cast<ID3D12Device*>(&s); }
// A device as ID3D12Device10: its id past this base.
constexpr uptr kDevice10 = 0x10000;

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
// The debug layer's queue: a token.
int g_messages = 0;

void install() {
  ho::DeviceCalls c;
  c.check_feature = [](ID3D12Device* device, ho::Feature f, ho::Features* io) -> i32 {
    const Script& s = of(device);
    say(std::format("q {} feature {}", s.id, static_cast<u32>(f)));
    switch (f) {
      case ho::Feature::Options7: io->mesh_tier = s.tier; return s.tier_hr;
      case ho::Feature::ShaderModel:
        say(std::format("q {} asks model {:#x}", s.id, io->shader_model));
        io->shader_model = s.model;
        return s.model_hr;
      case ho::Feature::Options12:
        io->enhanced_barriers = true;
        io->relaxed_casting = s.relaxed != 0;
        return s.o12_hr;
      case ho::Feature::Options2: io->depth_bounds = s.bounds != 0; return s.bounds_hr;
      default: std::abort();
    }
  };
  c.device10 = [](ID3D12Device* device, ID3D12Device10** out) -> i32 {
    const Script& s = of(device);
    say(std::format("q {} device10", s.id));
    if (s.device10 >= 0) *out = reinterpret_cast<ID3D12Device10*>(kDevice10 + s.id);
    return s.device10;
  };
  c.removed_reason = [](ID3D12Device* device) -> i32 {
    const Script& s = of(device);
    say(std::format("q {} removed {}", s.id, hex(s.removed)));
    return s.removed;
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
  ho::CreateCalls k;
  k.on_wine = [] { return g_wine; };
  ho::set_create_calls(k);
  ho::fill_host_hooks();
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

std::unique_ptr<Script> device(Mix& m) {
  auto s = std::make_unique<Script>();
  s->id = m.below(1000);
  s->tier_hr = answer(m, 4, 5);
  const u32 tier_pick = m.below(3);
  s->tier = std::array<i32, 3>{0, 1, 81}[tier_pick];
  s->model_hr = answer(m, 3, 4);
  const u32 model_pick = m.below(4);
  s->model = std::array<i32, 4>{0x65, 0x66, 0x67, 0x60}[model_pick];
  s->o12_hr = answer(m, 3, 4);
  s->relaxed = static_cast<i32>(m.below(2));
  s->bounds_hr = answer(m, 3, 4);
  s->bounds = static_cast<i32>(m.below(2));
  s->device10 = answer(m, 3, 4);
  s->removed = answer(m, 1, 2);
  return s;
}

std::string d10(const ID3D12Device10* d) {
  return d != nullptr ? std::format("Some({})", reinterpret_cast<uptr>(d) - kDevice10) : std::string("None");
}
std::string id_of(ID3D12Device* d) { return d != nullptr ? std::format("Some({})", of(d).id) : std::string("None"); }

// The calls' lines said so far, then `r`.
void put(std::string& out, const std::string& r) {
  out += g_log;
  g_log.clear();
  out += r;
  out += '\n';
}

// Host's answers, each asked any number of times in any order.
void answers(Mix& m, std::string& out) {
  ho::Host* const host = ho::host();
  const u32 n = 1 + m.below(12);
  for (u32 i = 0; i < n; ++i) {
    const u32 k = m.below(6);
    std::string r;
    switch (k) {
      case 0: r = std::format("mesh {}", host->mesh_shaders()); break;
      case 1: {
        const ho::Casting c = host->format_casting();
        r = std::format("casting {} {} {}", d10(c.device), c.relaxed, c.device10);
        break;
      }
      case 2: r = std::format("device10 {}", d10(host->device10())); break;
      case 3: r = std::format("bounds {}", host->depth_bounds()); break;
      case 4: r = std::format("blackwell {}", host->is_nvidia_blackwell()); break;
      default: {
        const std::optional<u32> v = host->nvidia_driver_version();
        r = v ? std::format("version Some {}", *v) : std::string("version None");
        break;
      }
    }
    put(out, r);
  }
}

// What the hooks filled answer. Where no host was asked for yet, only the ones that do not make one.
void hooks(Mix& m, u32 state, std::string& out) {
  const u32 n = 1 + m.below(8);
  for (u32 i = 0; i < n; ++i) {
    const u32 k = m.below(10);
    if (state == 0 && !(k >= 4 && k <= 6)) {
      put(out, std::format("skip {}", k));
      continue;
    }
    std::string r;
    switch (k) {
      case 0: r = std::format("report present {}", ho::report_hooks().host_present()); break;
      case 1: {
        const std::optional<std::string> removed = ho::report_hooks().removed_reason();
        r = removed ? std::format("report removed Some {}", *removed) : std::string("report removed None");
        break;
      }
      case 2: r = std::format("report messages {}", ho::report_hooks().has_messages()); break;
      case 3: r = std::format("hostmem device {}", id_of(gpu::hostmem::hostmem_hooks().host_device())); break;
      case 4: {
        gpu::hostmem::Groups g{};
        if (gpu::hostmem::hostmem_hooks().host_video_memory_groups(&g)) {
          r = std::format("hostmem groups {} {}", opt4(g[0]), opt4(g[1]));
        } else {
          r = "hostmem groups None";
        }
        break;
      }
      case 5: r = std::format("cardmem initialized {}", gpu::cardmem::cardmem_hooks().host_initialized()); break;
      case 6: {
        std::array<u64, 4> v{};
        const bool some = gpu::cardmem::cardmem_hooks().host_video_memory(&v);
        r = std::format("cardmem vm {}", opt4(some ? std::optional<std::array<u64, 4>>(v) : std::nullopt));
        break;
      }
      case 7: r = std::format("texheap device {}", id_of(gpu::texheap::texheap_hooks().host_device())); break;
      case 8: r = std::format("draw present {}", gpu::draw::draw_hooks().host_present()); break;
      default: r = std::format("draw bounds {}", gpu::draw::draw_hooks().host_depth_bounds()); break;
    }
    put(out, r);
  }
}

}  // namespace

int gpu_host_answers_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-answers") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  Mix m{0x4057'a45e};
  std::string all;
  for (u64 i = 0; i < n; ++i) {
    g_frame = m.next() % 100'000;
    g_wine = m.below(4) == 0;
    std::unique_ptr<Script> script = device(m);
    std::unique_ptr<AdapterSc> a = adapter(m, 1);
    const bool messages = m.below(2) == 0;
    const u32 g = m.below(2);
    const u32 pick = m.below(8);
    // The cell: 0 not made yet, 1 made without a host, else a host (always for Host's answers).
    const u32 state = g == 0 ? 2 : pick;
    auto made = std::make_unique<ho::Host>();
    made->device = as_device(*script);
    made->adapter = a.get();
    made->messages = messages ? &g_messages : nullptr;
    if (state >= 1) {
      ho::HostCell& cell = ho::host_cell();
      const std::lock_guard<std::mutex> hold(cell.lock);
      if (state >= 2) cell.host = std::move(made);
      cell.done.store(true, std::memory_order_release);
    }
    std::string out;
    if (g == 0) {
      answers(m, out);
    } else {
      hooks(m, state, out);
    }
    // The case's Host goes before its stand-ins (its releases do nothing).
    made.reset();
    (void)ho::detail::reset_host_cell();
    all += std::format("c{} g{} s{} w{}\n", i, g, state, g_wine);
    all += out;
    if (all.size() > (1u << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
