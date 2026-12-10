// `refdiff gpu-host-buffers <n>` (the Rust side: host.rs's lines verbatim with the same driver on stand-ins): per case
// the answers of LARP_NOTE_BUFFERS, dred_on and LARP_NAME_OBJECTS (each read once a case), a host or none for
// note_texture, then 1-4 steps of one of 4 groups: note_buffer/note_texture; name and Counted; Host::read_back_buffer;
// Host::upload_buffer (heaps' piece or none, its Map; the committed buffer made or not, its Map). The stand-ins say
// each call and each release. Never two draws of the Mix in one expression.
#include <d3d12.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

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
const std::array<std::optional<std::string>, 8> ENVS = {
    std::nullopt, std::string("1"), std::string("1"), std::string("0"), std::string(""), std::string("1 "),
    std::string("on"), std::string("11")};
constexpr std::array<const char*, 5> WHATS = {"read-back", "upload", "scratch", "structure", "shared"};
const std::array<std::string, 6> TEXTS = {std::string(""),
                                          std::string("upload chunk"),
                                          std::string("\xC3\xA9t\xC3\xA9 3"),
                                          std::string("a\0b", 3),
                                          std::string("\xF0\x9F\x98\x80 wide"),
                                          std::string("rt structure 12")};

std::string g_log;
void say(std::string_view text) {
  g_log += text;
  g_log += '\n';
}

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
// A size about 1 MiB, the notes' floor.
u64 size_of(Mix& m) {
  switch (m.below(6)) {
    case 0: return 0;
    case 1: return (u64{1} << 20) - 1;
    case 2: return u64{1} << 20;
    case 3: return m.below(1u << 20);
    case 4: {
      const u64 more = m.below(1u << 24);
      return (u64{1} << 20) + more;
    }
    default: return big(m);
  }
}
i32 small_or_any(Mix& m, u32 few) {
  if (m.below(2) == 0) return static_cast<i32>(m.below(few));
  return static_cast<i32>(static_cast<u32>(m.next()));
}
uptr pointer(Mix& m) { return static_cast<uptr>(m.next()) & ~uptr{0xf}; }

// The case's script.
struct Case {
  std::optional<std::string> notes;
  bool dred = false, name_objects = false, present = false;
  u64 alloc = 0;
  // heaps::buffer: (address, Map's HRESULT, pointer).
  std::optional<std::tuple<u64, i32, uptr>> heaps;
  // CreateCommittedResource: HRESULT, whether it puts a buffer out, address, Map's HRESULT, pointer.
  i32 create_hr = 0;
  bool makes = false;
  u64 create_addr = 0;
  i32 create_map = 0;
  uptr create_data = 0;
};
Case g_case;
u32 g_next = 0;
u32 next_id() { return ++g_next; }

// A stand-in object: 'r' a resource, 'o' its ID3D12Object, 'd' a device.
struct Thing {
  char kind = 'r';
  u32 id = 0;
  u64 addr = 0;
  D3D12_RESOURCE_DESC desc{};
  i32 map_hr = 0;
  uptr data = 0;
  bool object = false;
};
Thing& of(const void* p) { return *static_cast<Thing*>(const_cast<void*>(p)); }
ID3D12Resource* as_res(Thing* t) { return reinterpret_cast<ID3D12Resource*>(t); }
ID3D12Device* g_device = nullptr;

std::string desc_text(const D3D12_RESOURCE_DESC& d) {
  return std::format("dim={} align={} w={} h={} d={} mips={} fmt={} sc={},{} layout={} flags={}",
                     static_cast<i32>(d.Dimension), d.Alignment, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels,
                     static_cast<i32>(d.Format), d.SampleDesc.Count, d.SampleDesc.Quality, static_cast<i32>(d.Layout),
                     static_cast<i32>(d.Flags));
}

void release_thing(void* object) {
  Thing* t = static_cast<Thing*>(object);
  if (t->kind == 'd') return;
  say(std::format("drop {} {}", t->kind == 'r' ? "res" : "obj", t->id));
  delete t;
}

Thing* resource(Mix& m, bool object) {
  const u64 addr = big(m);
  auto* t = new Thing;
  t->id = next_id();
  t->addr = addr;
  t->object = object;
  return t;
}

void install() {
  ho::DeviceCalls d;
  d.release = release_thing;
  d.log = [](Level level, std::string_view text) {
    const char* name = level == Level::Error  ? "ERROR"
                       : level == Level::Warn ? "WARN"
                       : level == Level::Info ? "INFO"
                       : level == Level::Debug ? "DEBUG"
                                               : "TRACE";
    say(std::format("{} {}", name, text));
  };
  ho::set_device_calls(d);
  ho::CreateCalls cc;
  cc.dred_on = [] {
    say("DRED_ON");
    return g_case.dred;
  };
  ho::set_create_calls(cc);
  ho::gone_hooks().attach = [](ID3D12Resource* object, const char* what, std::string shape) {
    say(std::format("GONE res {} {} {}", of(object).id, what, shape));
  };
  ho::BufferCalls c;
  c.note_env = []() -> std::optional<std::string> {
    say("ENV LARP_NOTE_BUFFERS");
    return g_case.notes;
  };
  c.name_objects = [] {
    say("SWITCH LARP_NAME_OBJECTS");
    return g_case.name_objects;
  };
  c.host_device = []() -> ID3D12Device* {
    say("HOST");
    return g_case.present ? g_device : nullptr;
  };
  c.gpu_address = [](ID3D12Resource* buffer) -> u64 {
    say(std::format("addr res {}", of(buffer).id));
    return of(buffer).addr;
  };
  c.texture_desc = [](ID3D12Resource* texture, D3D12_RESOURCE_DESC* out) {
    say(std::format("GetDesc res {}", of(texture).id));
    *out = of(texture).desc;
  };
  c.allocation_size = [](ID3D12Device* device, const D3D12_RESOURCE_DESC& desc) -> u64 {
    say(std::format("alloc dev {} mask=0 n=1 {}", of(device).id, desc_text(desc)));
    return g_case.alloc;
  };
  c.as_object = [](void* object) -> void* {
    const Thing& r = of(object);
    say(std::format("cast res {} object {}", r.id, r.object));
    if (!r.object) return nullptr;
    auto* o = new Thing;
    o->kind = 'o';
    o->id = r.id;
    return o;
  };
  c.set_name = [](void* object, std::u16string_view name) {
    std::string units;
    for (const char16_t u : name) {
      if (!units.empty()) units += ' ';
      units += std::format("{:x}", static_cast<u32>(u));
    }
    say(std::format("SetName obj {} [{}]", of(object).id, units));
  };
  c.heaps_buffer = [](ID3D12Device* device, gpu::heaps::Kind kind, gpu::hostmem::Pool pool, u64 size, u32 state,
                      u32 flags, const std::source_location&) -> ID3D12Resource* {
    say(std::format("heaps::buffer dev {} kind={} pool={} size={} state={:#x} flags={}", of(device).id,
                    static_cast<usize>(kind), static_cast<usize>(pool), size, state, flags));
    if (!g_case.heaps) return nullptr;
    auto* t = new Thing;
    t->id = next_id();
    t->addr = std::get<0>(*g_case.heaps);
    t->map_hr = std::get<1>(*g_case.heaps);
    t->data = std::get<2>(*g_case.heaps);
    return as_res(t);
  };
  c.map = [](ID3D12Resource* resource, void** data) -> i32 {
    const Thing& r = of(resource);
    say(std::format("Map res {} sub=0 range=false", r.id));
    if (r.map_hr >= 0) *data = reinterpret_cast<void*>(r.data);
    return r.map_hr;
  };
  c.create_committed = [](ID3D12Device* device, const D3D12_HEAP_PROPERTIES& heap, i32 heap_flags,
                          const D3D12_RESOURCE_DESC& desc, u32 state, ID3D12Resource** out) -> i32 {
    say(std::format("create dev {} heap={} cpu={} pool={} cn={} vn={} hflags={} {} state={:#x} clear=false",
                    of(device).id, static_cast<i32>(heap.Type), static_cast<i32>(heap.CPUPageProperty),
                    static_cast<i32>(heap.MemoryPoolPreference), heap.CreationNodeMask, heap.VisibleNodeMask,
                    heap_flags, desc_text(desc), state));
    if (g_case.makes) {
      auto* t = new Thing;
      t->id = next_id();
      t->addr = g_case.create_addr;
      t->desc = desc;
      t->map_hr = g_case.create_map;
      t->data = g_case.create_data;
      *out = as_res(t);
    }
    return g_case.create_hr;
  };
  c.committed = [](gpu::hostmem::Pool pool, const D3D12_HEAP_PROPERTIES& heap, ID3D12Resource* resource) {
    say(std::format("hostmem::committed pool={} heap={} res {}", static_cast<usize>(pool),
                    static_cast<i32>(heap.Type), of(resource).id));
  };
  c.set_resource = [](ID3D12Device* device, ID3D12Resource* resource, gpu::residency::Priority priority) {
    const char* p = priority == gpu::residency::Priority::Low        ? "Low"
                    : priority == gpu::residency::Priority::Critical ? "Critical"
                                                                     : "Elevated";
    say(std::format("residency::set_resource dev {} res {} {}", of(device).id, of(resource).id, p));
  };
  c.made_at = [](const char* what, u64 bytes, const std::source_location&) {
    say(std::format("made::at {} {}", what, bytes));
  };
  ho::set_buffer_calls(c);
}

std::string counters() {
  const ho::ReportCounters& k = ho::report_counters();
  return std::format("made {} {} alive0 {} lists3 {}", k.made[0].load(), k.made[1].load(), k.alive[0].load(),
                     k.lists[3].load());
}

void notes(Mix& m) {
  const char* what = WHATS[m.below(5)];
  if (m.below(2) == 0) {
    Thing* r = resource(m, false);
    const u64 size = size_of(m);
    say(std::format("note_buffer {} res {} {}", what, r->id, size));
    ho::note_buffer(what, as_res(r), size);
    release_thing(r);
  } else {
    Thing* t = resource(m, false);
    t->desc.Dimension = static_cast<D3D12_RESOURCE_DIMENSION>(m.below(5));
    t->desc.Width = big(m);
    t->desc.Height = static_cast<u32>(m.next());
    t->desc.DepthOrArraySize = static_cast<u16>(m.next());
    t->desc.MipLevels = static_cast<u16>(m.next());
    t->desc.Format = static_cast<DXGI_FORMAT>(small_or_any(m, 192));
    t->desc.Flags = static_cast<D3D12_RESOURCE_FLAGS>(small_or_any(m, 0x400));
    g_case.alloc = size_of(m);
    say(std::format("note_texture {} res {}", what, t->id));
    ho::note_texture(what, as_res(t));
    release_thing(t);
  }
}

void names(Mix& m, std::vector<std::unique_ptr<ho::Counted>>& counted) {
  if (m.below(4) < 2) {
    const bool object = m.below(4) != 0;
    Thing* r = resource(m, object);
    const u32 t = m.below(7);
    const u64 n = m.next() % 1000;
    say(std::format("name res {} text {}", r->id, t));
    ho::name(r, [&]() -> std::string {
      say("text asked");
      return t < 6 ? TEXTS[t] : std::format("buffer {} of {}", n, r->id);
    });
    release_thing(r);
    return;
  }
  const u32 pick = m.below(4);
  const u32 len = static_cast<u32>(counted.size());
  const u32 at = m.below(len > 1 ? len : 1);
  if (pick < 2 || len == 0) {
    counted.push_back(std::make_unique<ho::Counted>());
    say(std::format("counted new {}", counted.size()));
  } else if (pick == 2) {
    counted[at]->used();
    say(std::format("counted used {}", at));
  } else {
    counted.erase(counted.begin() + at);
    say(std::format("counted drop {}", at));
  }
  say(counters());
}

void creating(Mix& m, bool upload) {
  const i32 hr = answer(m, 2, 3);
  const u32 pick = m.below(upload ? 5 : 4);
  const u64 addr = big(m);
  const i32 map_hr = upload && pick == 2 ? (hr == 0 ? static_cast<i32>(CODES[1]) : hr) : 0;
  const uptr data = pointer(m);
  g_case.create_hr = pick == 0 ? (hr == 0 ? static_cast<i32>(CODES[0]) : hr) : 0;
  g_case.makes = pick >= 2;
  g_case.create_addr = addr;
  g_case.create_map = map_hr;
  g_case.create_data = data;
  g_case.heaps.reset();
  if (m.below(3) == 0) {
    const u64 a = big(m);
    const i32 h = answer(m, 3, 4);
    const uptr p = pointer(m);
    g_case.heaps = std::tuple<u64, i32, uptr>(a, upload ? h : 0, p);
  }
}

void read_back(Mix& m, ho::Host& host) {
  const u32 pool = m.below(13);
  const u64 size = size_of(m);
  creating(m, false);
  say(std::format("read_back_buffer pool {} size {}", pool, size));
  if (ID3D12Resource* b = host.read_back_buffer(static_cast<gpu::hostmem::Pool>(pool), size)) {
    say(std::format("got res {}", of(b).id));
    release_thing(b);
  } else {
    say("got none");
  }
}

void upload(Mix& m, ho::Host& host) {
  const u32 pool = m.below(13);
  const u64 size = size_of(m);
  creating(m, true);
  say(std::format("upload_buffer pool {} size {}", pool, size));
  if (const std::optional<ho::UploadBuffer> b = host.upload_buffer(static_cast<gpu::hostmem::Pool>(pool), size)) {
    say(std::format("got res {} data {:#x}", of(b->buffer).id, reinterpret_cast<uptr>(b->data)));
    release_thing(b->buffer);
  } else {
    say("got none");
  }
  say(counters());
}

std::string debug_env(const std::optional<std::string>& v) {
  return v ? std::format("Some(\"{}\")", *v) : std::string("None");
}

}  // namespace

int gpu_host_buffers_run(int argc, char** argv) {
  if (argc < 2 || std::string_view(argv[1]) != "gpu-host-buffers") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30'000;
  install();
  Mix m{0x4057'b0fa};
  std::string all;
  Thing device;
  device.kind = 'd';
  for (u64 i = 0; i < n; ++i) {
    ho::detail::reset_buffer_switches();
    g_next = 0;
    const std::optional<std::string>& notes_env = ENVS[m.below(8)];
    const bool dred = m.below(4) == 0;
    const bool name_objects = m.below(3) == 0;
    const bool present = m.below(5) != 0;
    const u32 dev = m.below(1000);
    g_case = Case{};
    g_case.notes = notes_env;
    g_case.dred = dred;
    g_case.name_objects = name_objects;
    g_case.present = present;
    device.id = dev;
    g_device = reinterpret_cast<ID3D12Device*>(&device);
    {
      ho::Host made;
      made.device = g_device;
      const u32 g = m.below(4);
      const u32 ops = 1 + m.below(4);
      std::vector<std::unique_ptr<ho::Counted>> counted;
      for (u32 k = 0; k < ops; ++k) {
        switch (g) {
          case 0: notes(m); break;
          case 1: names(m, counted); break;
          case 2: read_back(m, made); break;
          default: upload(m, made); break;
        }
      }
      counted.clear();
      say(counters());
      all += std::format("c{} g{} n{} d{} o{} h{}\n", i, g, debug_env(notes_env), dred, name_objects, present);
      all += g_log;
      g_log.clear();
    }
    if (all.size() > (1u << 20)) {
      std::fwrite(all.data(), 1, all.size(), stdout);
      all.clear();
    }
  }
  std::fwrite(all.data(), 1, all.size(), stdout);
  return 0;
}
