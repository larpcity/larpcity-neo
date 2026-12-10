// `refdiff gpu-draw-copies <n>` (refdiff-rs gpu_draw_copies.rs: draw.rs's
// host copies by address, constant views and upload blocks, as they stand,
// with stand-ins for shadow's lookup and copies, the host list, host, pieces,
// regions and heapfeed): each case makes a few host copies over title
// memory, then runs up to 12 asks on one list's state: the memo's finds, a
// change told, root constant views, a table's constant views, a root view's
// bias, upload blocks and their views, root SRVs refreshed and bound, the
// memo emptied. Each prints its answer and what the stand-ins were asked.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace sh = larp::gpu::shadow;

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

std::string g_said;
std::vector<sh::ShadowRef> g_copies;
std::optional<u64> g_zeros;
bool g_late = false;
std::vector<u8> g_scratch(usize{2} << 20);
u64 g_scratch_at = 0;

u64 tag(const dr::HostRef& b) { return b ? *std::static_pointer_cast<u64>(b) : 0; }
dr::HostRef buffer(u64 t) { return std::make_shared<u64>(t); }
u64 off_of(const u8* to) { return static_cast<u64>(to - g_scratch.data()); }

void install() {
  dr::DrawHooks h;
  h.root_argument = [](const dr::HostList*, bool compute, u32 param, dr::Arg kind, u64 value) {
    g_said += std::format(" a{}{}:{}={:x}", compute ? 'c' : 'g', param, static_cast<u32>(kind), value);
  };
  h.tablefill_add = [](u32 n, u64) { g_said += std::format(" n{}", n); };
  h.shadow_find = [](u64 a, u64 l) -> dr::ShadowRef {
    g_said += std::format(" f{:x}+{:x}", a, l);
    for (const auto& c : g_copies)
      if (c->start <= a && a + l <= c->start + c->len) return c;
    return nullptr;
  };
  h.shadow_zeros = [] { return g_zeros; };
  h.buffer_gpu = [](const dr::HostRef& b) { return tag(b); };
  h.host_list_scratch_view = [](const dr::HostList*, u64 len) -> std::optional<dr::ScratchView> {
    g_said += std::format(" sv{:x}", len);
    if (len > 0x2000) return std::nullopt;
    const u64 at = g_scratch_at;
    g_scratch_at += (len + 255) / 256 * 256;
    return dr::ScratchView{buffer(0x900), at, 0x9'0000'0000ull + at, g_scratch.data() + at};
  };
  h.host_list_scratch = [](const dr::HostList*, u64 len) -> std::optional<std::pair<u64, u8*>> {
    g_said += std::format(" s{:x}", len);
    if (len > 0xC000) return std::nullopt;
    const u64 at = g_scratch_at;
    g_scratch_at += (len + 255) / 256 * 256;
    return std::pair<u64, u8*>{0xA'0000'0000ull + at, g_scratch.data() + at};
  };
  h.host_list_defer_fill = [](const dr::HostList*, u8* to, u64 from, usize len, dr::StepFrom step) {
    g_said += std::format(" df{:x}:{:x}+{:x}/{}", off_of(to), from, len, static_cast<u32>(step));
  };
  h.host_list_card_constants = [](const dr::HostList*, const dr::ShadowRef& c, u64 a, u64 len) -> std::optional<u64> {
    g_said += std::format(" cc{}:{:x}+{:x}", c->id, a, len);
    if (a % 5 == 0) return std::nullopt;
    return 0xC'0000'0000ull + a;
  };
  h.host_list_card_constants_at = [](const dr::HostList*, const dr::ShadowRef& c, u64 a,
                                     u64 len) -> std::optional<std::pair<dr::HostRef, u64>> {
    g_said += std::format(" ca{}:{:x}+{:x}", c->id, a, len);
    if (a % 3 == 0) return std::nullopt;
    return std::pair<dr::HostRef, u64>{buffer(0x800 + c->id), a & 0xFF00};
  };
  h.host_read_title = [](u64 from, std::span<u8> into) {
    g_said += std::format(" rt{:x}+{:x}", from, into.size());
    return from % 7 != 0;
  };
  h.host_late = [] { return g_late; };
  h.host_flights_write = [](usize s, usize e) {
    g_said += std::format(" fw{:x}-{:x}", s, e);
    return (s >> 8) % 3 == 0;
  };
  h.host_flights_write_only = [](const dr::ShadowRef& c, usize, usize) {
    g_said += std::format(" fo{}", c->id);
    return c->id % 2 == 1;
  };
  h.host_card_constants = [](u32 i) { g_said += std::format(" C{}", i); };
  h.host_constants_in_place = [] { g_said += " P"; };
  h.pieces_readable_unwritten = [](u64 a, u64 l) -> std::optional<u64> {
    g_said += std::format(" pr{:x}+{:x}", a, l);
    if ((a >> 4) % 3 == 0) return std::nullopt;
    return a ^ 0x10'0000;
  };
  h.pieces_holds = [](u64 a, u64) { return (a >> 4) % 4 == 0; };
  dr::set_draw_hooks(h);
  sh::CopyHooks c;
  c.hold_copy = [](void*, const sh::ShadowRef& s) {
    g_said += std::format(" h{}", s->id);
    return false;
  };
  c.defer_refresh = [](void*, const sh::ShadowRef& s, usize a, usize len, u32) {
    g_said += std::format(" r{}:{:x}+{:x}", s->id, a, len);
  };
  c.defer_exact = [](void*, const sh::ShadowRef& s, usize a, usize len, u32) {
    g_said += std::format(" x{}:{:x}+{:x}", s->id, a, len);
  };
  sh::set_copy_hooks(c);
}

std::string took() { return std::exchange(g_said, std::string()); }

u64 pick_address(Mix& m) {
  const u64 k = m.below(8);
  if (k == 0) return m.below(0x10000);
  if (k <= 5) {
    const u64 j = m.below(g_copies.size());
    const u64 off = m.below(g_copies[j]->len + 32);
    return g_copies[j]->start + off;
  }
  if (k == 6) return 0x40'0000 + m.below(0x1000) * 16;
  return 0x80'0000 + m.below(0x800);
}

void one_case(Mix& m, std::string& out) {
  g_copies.clear();
  g_scratch_at = 0;
  const u64 n = 1 + m.below(4);
  for (u64 j = 0; j < n; ++j) {
    const u64 s0 = m.below(256);
    const u64 s1 = m.below(4);
    const u64 len = 16 + m.below(0x3000);
    const u64 g0 = m.below(0x10'0000);
    const u64 g1 = m.below(16);
    const u64 gpu = 0x7'0000'0000ull + g0 * 16 + g1;
    const u64 back = m.below(8) * 4;
    const bool owned = m.below(3) == 0;
    const bool pieces = m.below(3) == 0;
    sh::ShadowRef c = sh::Shadow::make(buffer(gpu - back), nullptr, gpu, 0x10000 + s0 * 0x1000 + s1 * 64, len);
    c->id = j + 1;
    c->owned_memory = owned;
    c->pieces = pieces;
    g_copies.push_back(std::move(c));
  }
  g_zeros = m.below(2) == 0 ? std::optional<u64>(0x5000'0000) : std::nullopt;
  g_late = m.below(2) == 0;
  dr::State s;
  const dr::HostList* list = reinterpret_cast<const dr::HostList*>(&s);
  const u64 ops = 1 + m.below(12);
  for (u64 o = 0; o < ops; ++o) {
    const u64 op = m.below(11);
    out += std::format(" |{}", op);
    switch (op) {
      case 0: {
        const u64 a = pick_address(m);
        const u64 l = 1 + m.below(0x200);
        const dr::ShadowRef f = s.memo.find(a, l, dr::Asker::Vertex);
        out += f ? std::format(" F{}", f->id) : std::string(" F-");
        out += std::format(" m{}", s.memo.filled);
        break;
      }
      case 1: {
        const u64 a = m.below(0x100'0000);
        gpu::descriptor::stage::changed(a, a + 1);
        break;
      }
      case 2: {
        const u64 a = pick_address(m);
        const u64 size = m.below(2) == 0 ? 0 : m.below(0x400) * 4;
        const std::optional<u64> r = dr::root_view(list, s.memo, a, size);
        out += r ? std::format(" R{:x}", *r) : std::string(" R-");
        break;
      }
      case 3: {
        const u64 a = pick_address(m);
        const u32 size = static_cast<u32>(16 * (1 + m.below(64)));
        const std::optional<dr::Constants> r = dr::table_constants(list, nullptr, s.memo, a, size);
        if (!r) {
          out += " T-";
        } else if (r->kind == dr::Constants::Kind::InHeap) {
          out += std::format(" Th{}", r->units);
        } else {
          out += std::format(" Ta{:x}@{:x}", tag(r->buffer), r->offset);
        }
        break;
      }
      case 4: {
        std::vector<dr::Root> roots;
        const u64 k = m.below(5);
        for (u64 i = 0; i < k; ++i) {
          if (m.below(3) == 0) {
            roots.emplace_back();
          } else {
            const u64 a = pick_address(m);
            roots.emplace_back(dr::RootView{a, 0});
          }
        }
        const u8 slot = static_cast<u8>(m.below(5));
        const u32 b = dr::view_bias(roots, s.upload_blocks, slot,
                                    [&](u64 a) { return s.memo.find(a, 1, dr::Asker::ViewBias); });
        out += std::format(" B{}", b);
        break;
      }
      case 5: {
        const u64 a = 0x80'0000 + m.below(0x800);
        const u64 len = m.below(0x800);
        s.upload_block(a, len);
        out += std::format(" K{}", s.upload_blocks.size());
        break;
      }
      case 6: {
        const u64 a = pick_address(m);
        const auto r = s.upload_view(list, a);
        if (r) {
          out += std::format(" U{:x}@{:x},{:x},{:x}", tag(std::get<0>(*r)), std::get<1>(*r), std::get<2>(*r),
                             std::get<3>(*r));
        } else {
          out += " U-";
        }
        break;
      }
      case 7: {
        const u64 a = pick_address(m);
        out += std::format(" I{}", s.in_upload_block(a) ? 1 : 0);
        break;
      }
      case 8: {
        s.memo.clear();
        out += std::format(" C{}", s.memo.filled);
        break;
      }
      case 9: {
        const u64 a = pick_address(m);
        const u64 size = m.below(2) == 0 ? 0 : m.below(0x400) * 4;
        const u64 len = 1 + m.below(0x1000);
        const dr::ShadowRef f = s.memo.find(a, 1, dr::Asker::RootSrv);
        if (f) dr::refresh_root_srv(list, f, a, size, len);
        out += std::format(" S{}", f ? 1 : 0);
        break;
      }
      default: {
        const u64 g = m.below(2) == 0 ? 0 : 0x6000'0000 + m.below(0x1000) * 256;
        const u32 param = static_cast<u32>(m.below(8));
        const bool compute = m.below(2) == 0;
        const bool r = dr::root_srv_at(s.sent, list, g != 0 ? std::optional<u64>(g) : std::nullopt, param, compute);
        out += std::format(" Z{}", r ? 1 : 0);
        break;
      }
    }
    out += took();
  }
  g_copies.clear();
}

int gpu_draw_copies_cases(u64 n) {
  install();
  Mix m{0x3c0f'1e5d};
  for (u64 c = 0; c < n; ++c) {
    std::string out;
    one_case(m, out);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), out.c_str());
  }
  return 0;
}

}  // namespace

int gpu_draw_copies_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-draw-copies") == 0)
    return gpu_draw_copies_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
