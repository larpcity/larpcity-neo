// `refdiff gpu-draw-prep <n>` (refdiff-rs gpu_draw_prep.rs: draw.rs's asks
// before a draw is recorded, as they stand, with stand-ins for the views at
// table entries, memory.rs, the host textures, the list's uses and the
// commands): each case makes 1-4 host copies of title memory and one list's
// state, then runs up to 14 asks: root arguments set, host_word of every
// kind, structure_view_address, memory_ready, targets_name, targets_used,
// the epochs moved, upload blocks, vertex and index views set, and
// input_buffers. Each prints its answer and what the stand-ins were asked.
// Never two draws of the stream in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace sh = larp::gpu::shadow;
namespace dh = larp::gpu::descriptor::host;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u64 below(u64 n) { return next() % n; }
};

constexpr std::array<u32, 13> kKinds = {0x104, 0x109, 0x100, 0x103, 0x105, 0x106, 0x107,
                                         0x108, 0x101, 0x102, 0x10a, 0x0,   0x101};

std::string g_said;
std::vector<sh::ShadowRef> g_copies;
u64 g_uses = 0;
u64 g_refresh = 0;

dr::HostRef buffer(u64 t) { return std::make_shared<u64>(t); }

sh::ShadowRef found(u64 a, u64 l) {
  g_said += std::format(" f{:x}+{:x}", a, l);
  for (const auto& c : g_copies)
    if (c->start <= a && a + l <= c->start + c->len) return c;
  return nullptr;
}

// The views at table entries: none at a handle of 5 mod 7; else a buffer
// range (its start 0 at 0 mod 11) unless at 0 mod 3, else a structure at
// even handles.
bool has_view(u64 h) { return h % 7 != 5; }
std::optional<u64> range_of(u64 h) {
  g_said += std::format(" br{:x}", h);
  if (h % 3 == 0) return std::nullopt;
  if (h % 11 == 0) return u64{0};
  return 0x3'0000'0000ull * (h % 5) + h * 16;
}
std::optional<u64> structure_of(u64 h) {
  g_said += std::format(" bs{:x}", h);
  if (h % 2 != 0) return std::nullopt;
  return 0xab'0000'0000ull | h;
}

void install() {
  dr::DrawHooks h;
  h.shadow_find = [](u64 a, u64 l) -> dr::ShadowRef { return found(a, l); };
  h.host_list_refresh_key = [](const dr::HostList*) { return std::pair<u64, u64>{1, g_refresh}; };
  h.view_address = [](u64 handle) -> std::optional<u64> {
    if (!has_view(handle)) return std::nullopt;
    if (const auto r = range_of(handle)) return r;
    return structure_of(handle);
  };
  h.structure_view = [](u64 handle) -> std::optional<u64> {
    if (!has_view(handle)) return std::nullopt;
    return structure_of(handle);
  };
  h.memory_ready = [](const dr::HostList*, usize heap, std::span<const u64> a, std::span<const u32> c,
                      bool writes) -> std::optional<dr::MemoryReady> {
    if ((heap >> 4) % 3 == 0) return std::nullopt;
    g_said += std::format(" mr{:x}w{}:", heap, writes ? 1 : 0);
    for (const u64 x : a) g_said += std::format("{:x},", x);
    g_said += "/";
    for (const u32 x : c) g_said += std::format("{:x},", x);
    if (a.size() % 3 == 2) return std::nullopt;
    return dr::MemoryReady{heap, a.size(), static_cast<u32>(a.size() * 7 + c.size())};
  };
  h.texture_size = [](usize t) -> std::optional<std::pair<u64, u32>> {
    if ((t >> 4) % 5 == 0) return std::nullopt;
    return std::pair<u64, u32>{(t >> 4) * 3, static_cast<u32>((t >> 4) + 7)};
  };
  h.host_list_uses_key = [](const dr::HostList*) { return std::pair<u64, u64>{1, g_uses}; };
  h.list_uses = [](const dr::HostList*, usize t, u32 state) { g_said += std::format(" u{:x}:{:x}", t, state); };
  h.vertex_buffers = [](const dr::HostList*, std::span<const dr::VertexView> v) {
    g_said += std::format(" V{}", v.size());
    for (const auto& x : v) g_said += std::format(",{:x}/{:x}/{}", x.address, x.size, x.stride);
  };
  h.index_buffer = [](const dr::HostList*, const dr::IndexView& v) {
    g_said += std::format(" X{:x}/{:x}/{}", v.address, v.size, v.format);
  };
  dr::set_draw_hooks(h);
  dh::HostHooks d = dh::host_hooks();
  d.shadow_find = [](u64 a, u64 l) -> dh::Shadow { return found(a, l); };
  dh::set_host_hooks(d);
  sh::CopyHooks c;
  c.hold_copy = [](void*, const sh::ShadowRef& s) {
    g_said += std::format(" h{}", s->id);
    return false;
  };
  c.defer_refresh = [](void*, const sh::ShadowRef& s, usize a, usize len, u32) {
    g_said += std::format(" r{}:{:x}+{:x}", s->id, a, len);
  };
  sh::set_copy_hooks(c);
}

std::string took() { return std::exchange(g_said, std::string()); }

u64 pick_address(Mix& m) {
  const u64 k = m.below(6);
  if (k == 0) return 0;
  if (k <= 3) {
    const u64 j = m.below(g_copies.size());
    const u64 off = m.below(g_copies[j]->len + 32);
    return g_copies[j]->start + off;
  }
  return 0x80'0000 + m.below(0x800);
}

void one_case(Mix& m, std::string& out) {
  g_copies.clear();
  g_uses = 0;
  g_refresh = 0;
  const u64 n = 1 + m.below(4);
  for (u64 j = 0; j < n; ++j) {
    const u64 s0 = m.below(256);
    const u64 s1 = m.below(4);
    const u64 len = 16 + m.below(0x3000);
    const u64 g0 = m.below(0x10'0000);
    const u64 gpu = 0x7'0000'0000ull + g0 * 16;
    const bool owned = m.below(4) == 0;
    sh::ShadowRef c = sh::Shadow::make(buffer(gpu), nullptr, gpu, 0x10000 + s0 * 0x1000 + s1 * 64, len);
    c->id = j + 1;
    c->owned_memory = owned;
    g_copies.push_back(std::move(c));
  }
  dr::State s;
  const dr::HostList* list = reinterpret_cast<const dr::HostList*>(&s);
  const u64 ops = 1 + m.below(14);
  for (u64 o = 0; o < ops; ++o) {
    const u64 op = m.below(10);
    out += std::format(" |{}", op);
    switch (op) {
      case 0: {
        const bool cs = m.below(2) == 1;
        const u64 count = m.below(6);
        std::vector<dr::Root> roots;
        for (u64 i = 0; i < count; ++i) {
          const u64 kind = m.below(4);
          if (kind == 1) {
            const u64 t = m.below(64);
            roots.emplace_back(dr::RootTable{0x8000 + t * 32});
          } else if (kind == 2) {
            const u64 k = m.below(4);
            std::vector<u32> words;
            for (u64 w = 0; w < k; ++w) words.push_back(static_cast<u32>(m.next()));
            roots.emplace_back(dr::RootConstants{std::move(words)});
          } else if (kind == 3) {
            const u64 a = pick_address(m);
            const u64 size = m.below(0x100);
            roots.emplace_back(dr::RootView{a, size});
          } else {
            roots.emplace_back(std::monostate{});
          }
        }
        out += std::format(" R{}{}", cs ? 'c' : 'g', roots.size());
        s.roots(cs) = std::move(roots);
        break;
      }
      case 1: {
        const bool cs = m.below(2) == 1;
        const u64 k = m.below(kKinds.size());
        const u8 slot = static_cast<u8>(m.below(6));
        const u32 dword = static_cast<u32>(m.below(8));
        const u64 has = m.below(3);
        std::optional<dr::MemoryReady> ready;
        if (has != 0) {
          const u64 base = m.below(0x1000);
          ready = dr::MemoryReady{0, 0, static_cast<u32>(base)};
        }
        const u32 w = s.host_word(cs, kKinds[k], slot, dword, ready ? &*ready : nullptr);
        out += took();
        out += std::format(" W{:x}", w);
        break;
      }
      case 2: {
        const bool cs = m.below(2) == 1;
        const u8 slot = static_cast<u8>(m.below(6));
        const u32 dword = static_cast<u32>(m.below(8));
        const std::optional<u64> a = s.structure_view_address(cs, slot, dword);
        out += took();
        out += a ? std::format(" S{:x}", *a) : std::string(" S-");
        break;
      }
      case 3: {
        const u64 hk = m.below(3);
        if (hk == 0) {
          s.heaps[0] = 0;
        } else {
          const u64 j = m.below(8);
          s.heaps[0] = 0x40 + j * 16;
        }
        const bool cs = m.below(2) == 1;
        const bool writes = m.below(2) == 1;
        const std::optional<dr::MemoryReady> r = s.memory_ready(list, cs, writes);
        out += took();
        out += r ? std::format(" M{:x}/{}/{}", r->directory, r->faults, r->base) : std::string(" M-");
        break;
      }
      case 4: {
        const u64 nt = m.below(4);
        s.targets.clear();
        for (u64 i = 0; i < nt; ++i) {
          const u64 t = m.below(16);
          s.targets.push_back(0x6000 + t * 16);
        }
        const u64 dk = m.below(2);
        if (dk == 0) {
          s.depth = 0;
        } else {
          const u64 t = m.below(16);
          s.depth = 0x7000 + t * 16;
        }
        out += " N" + s.targets_name();
        break;
      }
      case 5: {
        const u64 ds = m.below(4);
        s.depth_state = static_cast<u32>(ds == 0 ? 0x10 : ds == 1 ? 0x20 : ds == 2 ? 0x30 : 0x2);
        s.targets_used(list);
        out += took();
        if (s.targets_noted) {
          out += std::format(" T{}/{}/{:x}", s.targets_noted->first.first, s.targets_noted->first.second,
                             s.targets_noted->second);
        }
        break;
      }
      case 6: {
        const u64 k = m.below(3);
        if (k == 0) {
          ++g_uses;
        } else if (k == 1) {
          ++g_refresh;
        } else {
          const u64 q = m.below(0x10000);
          s.quad_bits = static_cast<u32>(q);
        }
        out += std::format(" E{}", k);
        break;
      }
      case 7: {
        const u64 a = pick_address(m);
        const u64 len = m.below(0x200);
        s.upload_block(a, len);
        out += std::format(" B{:x}+{:x}", a, len);
        break;
      }
      case 8: {
        const u64 which = m.below(3);
        const u64 a = pick_address(m);
        const u64 sk = m.below(5);
        const u32 size = sk == 0 ? 0 : static_cast<u32>(m.below(0x180));
        if (which == 0) {
          const u64 f = m.below(2);
          s.index = dr::IndexView{a, size, f == 0 ? 42u : 57u};
          out += " Ix";
        } else {
          const u64 slot = m.below(6);
          const u64 stride = m.below(64);
          s.vertex[slot] = dr::VertexView{a, size, static_cast<u32>(stride)};
          out += std::format(" Iv{}", slot);
        }
        break;
      }
      default: {
        const u64 sk = m.below(4);
        u32 slots = 0;
        if (sk == 0) {
          slots = static_cast<u32>(m.next());
        } else {
          slots = static_cast<u32>(m.below(64));
        }
        const bool indexed = m.below(2) == 1;
        const bool ok = s.input_buffers(list, slots, indexed);
        out += took();
        out += std::format(" I{} c", ok ? 1 : 0);
        for (const auto& c : s.input_copies)
          out += std::format("{}{}:{:x}+{:x},", c.index ? 'i' : 'v', c.copy->id, c.address, c.len);
        out += std::format(" k{}{}", s.input_vertex ? 1 : 0, s.input_index ? 1 : 0);
        break;
      }
    }
  }
  out += took();
}

}  // namespace

int gpu_draw_prep_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-prep") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  install();
  Mix m{0x5e1f'd4a5};
  for (u64 c = 0; c < n; ++c) {
    std::string out;
    one_case(m, out);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), out.c_str());
  }
  g_copies.clear();
  return 0;
}
