// `refdiff gpu-draw-set <n>` (refdiff-rs gpu_draw_set.rs: draw.rs's setters,
// quad class, targets, replay and helpers, as they stand, with stand-ins for
// the pipelines, tablefill, cardzones, the host's views and the commands):
// each case makes 1-4 host pipelines (sample counts and masks, stages that
// store or not, thread-group sizes, user data) with quad mask variants, and
// six render target and depth records of no resource, then runs up to 12
// asks on one list's state: a pipeline set, the quad sample mask, its class,
// masked_out, the quad pipeline, tables, views and constants set, vertex and
// index buffers, targets, replay and after_foreign, the fixed-function state,
// user_value, groups_of, group_base, entry_kind, walked, Built::owe/owes,
// lasts_of and depth_state. Each prints its answer and what the stand-ins
// were asked. Never two draws of the stream in one expression.
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_shader.h"
#include "larp/gpu/pipeline.h"
#include "larp/shader/native.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace pl = larp::gpu::pipeline;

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

constexpr std::array<u32, 5> kSamples = {1, 2, 4, 8, 16};
constexpr std::array<u32, 12> kFormats = {0, 2, 10, 20, 24, 28, 40, 45, 55, 118, 119, 120};
constexpr std::array<u32, 8> kDepthFormats = {0, 40, 55, 45, 20, 10, 28, 24};
constexpr usize kSlots = 6;

std::string g_said;
bool g_noted = false;
alignas(16) u8 g_slot_memory[kSlots][128];

u32 bits(f32 x) {
  u32 b = 0;
  std::memcpy(&b, &x, 4);
  return b;
}

void said_view(char c, bool texture, const std::array<u32, 6>* w) {
  g_said += std::format(" {}{}", c, texture ? 't' : 'n');
  if (w == nullptr) {
    g_said += "-";
  } else {
    g_said += std::format("{:x},{:x},{:x},{:x},{:x},{:x}", (*w)[0], (*w)[1], (*w)[2], (*w)[3], (*w)[4], (*w)[5]);
  }
}

void install() {
  dr::DrawHooks h;
  h.host_depth_bounds = [] { return true; };
  h.root_argument = [](const dr::HostList*, bool compute, u32 param, dr::Arg kind, u64 value) {
    g_said += std::format(" a{}{}:{}={:x}", compute ? 'c' : 'g', param, static_cast<u32>(kind), value);
  };
  h.root_constants = [](const dr::HostList*, bool compute, u32 param, std::span<const u32> words, u32 offset) {
    g_said += std::format(" k{}{}@{}:", compute ? 'c' : 'g', param, offset);
    for (const u32 w : words) g_said += std::format("{:x},", w);
  };
  h.viewports = [](const dr::HostList*, std::span<const dr::Viewport> v) {
    g_said += std::format(" v{}", v.size());
    for (const auto& x : v)
      for (const f32 f : {x.x, x.y, x.width, x.height, x.min_depth, x.max_depth}) g_said += std::format(",{:x}", bits(f));
  };
  h.scissors = [](const dr::HostList*, std::span<const dr::Rect> r) {
    g_said += std::format(" s{}", r.size());
    for (const auto& x : r) g_said += std::format(",{}/{}/{}/{}", x.left, x.top, x.right, x.bottom);
  };
  h.blend_factor = [](const dr::HostList*, const std::array<f32, 4>* f) {
    if (f == nullptr) {
      g_said += " b-";
    } else {
      g_said += std::format(" b{:x},{:x},{:x},{:x}", bits((*f)[0]), bits((*f)[1]), bits((*f)[2]), bits((*f)[3]));
    }
  };
  h.stencil_ref = [](const dr::HostList*, u32 r) { g_said += std::format(" r{:x}", r); };
  h.depth_bounds = [](const dr::HostList*, f32 a, f32 b) { g_said += std::format(" d{:x},{:x}", bits(a), bits(b)); };
  h.topology = [](const dr::HostList*, u32 t) { g_said += std::format(" t{}", t); };
  h.tablefill_add = [](u32 n, u64) { g_said += std::format(" n{}", n); };
  h.host_present = [] { return true; };
  h.host_rtv = [](u32 slot, ID3D12Resource* texture, const std::array<u32, 6>* desc) -> usize {
    said_view(static_cast<char>('0' + slot), texture != nullptr, desc);
    return usize{0x1000} | usize{slot} << 8 | (desc != nullptr ? ((*desc)[0] & 0xff) : 0xff);
  };
  h.host_dsv = [](ID3D12Resource* texture, const std::array<u32, 6>* desc) -> usize {
    said_view('D', texture != nullptr, desc);
    return 0x2000;
  };
  h.texture_format = [](ID3D12Resource* texture) -> u32 {
    const usize t = reinterpret_cast<usize>(texture);
    return kDepthFormats[(t - 0x5000) / 16 % 8];
  };
  h.tablefill_noted = [](u64 table) -> std::optional<u64> {
    g_said += std::format(" tn{:x}", table);
    if (!g_noted) return std::nullopt;
    return (table >> 5) ^ 0x77;
  };
  h.tablefill_unfilled = [](u64 table) -> dr::Described {
    g_said += std::format(" tu{:x}", table);
    switch ((table >> 5) % 3) {
      case 0: return dr::Described{};
      case 1: return dr::Described{dr::Described::Kind::Transient, table >> 5};
      default: return dr::Described{dr::Described::Kind::Persistent, (table >> 5) & 0xff};
    }
  };
  h.cardzones_own_start = [](const dr::HostList*) { g_said += " z"; };
  h.targets = [](const dr::HostList*, std::span<const usize> rtvs, const usize* dsv) {
    g_said += std::format(" o{}", rtvs.size());
    for (const usize r : rtvs) g_said += std::format(",{:x}", r);
    g_said += dsv != nullptr ? std::format(" d{:x}", *dsv) : std::string(" d-");
  };
  dr::set_draw_hooks(h);
}

std::string took() { return std::exchange(g_said, std::string()); }

std::unique_ptr<pl::HostPipeline> make_pipeline(Mix& m, u64 j) {
  auto p = std::make_unique<pl::HostPipeline>();
  const u64 pick = m.below(5);
  p->samples = kSamples[pick];
  const u64 mk = m.below(3);
  p->sample_mask = mk == 0 ? ~u32{0} : static_cast<u32>(m.below(0x10000));
  p->rects = m.below(4) == 0;
  p->mesh = m.below(4) == 0;
  p->compute = m.below(3) == 0;
  const u64 ns = m.below(3);
  for (u64 i = 0; i < ns; ++i) {
    pl::Translated t;
    t.stores = m.below(3) == 0;
    t.stores_images = m.below(4) == 0;
    const u64 tk = m.below(4);
    if (tk != 0) {
      const u32 x = 1 + static_cast<u32>(m.below(64));
      const u32 y = tk == 1 ? 0 : 1 + static_cast<u32>(m.below(8));
      const u32 z = 1 + static_cast<u32>(m.below(4));
      t.threads = std::array<u32, 3>{x, y, z};
    }
    pl::Stage stage;
    const u64 ud = m.below(3);
    if (ud != 0) {
      const u32 param = static_cast<u32>(m.below(8));
      const u32 size = static_cast<u32>(m.below(16));
      stage.user_data = std::pair<u32, u32>{param, size};
    }
    const u64 nu = m.below(4);
    for (u64 k = 0; k < nu; ++k) {
      const u64 rk = m.below(4);
      gpu::UserData u;
      u.index = static_cast<u32>(m.below(32));
      switch (rk) {
        case 0: u.root = static_cast<shader::RootType>(0x104); break;
        case 1: u.root = shader::RootType::Constants; break;
        case 2: u.root = shader::RootType::Table; break;
        default: u.root = static_cast<shader::RootType>(0x101); break;
      }
      t.host.user_data.push_back(u);
    }
    stage.shader = std::make_shared<pl::Shader>("vertex", "0", std::vector<u8>{});
    stage.shader->set_translated(std::move(t));
    p->stages.push_back(std::move(stage));
  }
  p->name = std::format("p{}", j);
  return p;
}

std::string roots_said(const dr::State& s, bool cs) {
  std::string o = " [";
  for (const dr::Root& r : s.roots_ref(cs)) {
    if (const auto* t = std::get_if<dr::RootTable>(&r)) {
      o += std::format(" T{:x}", t->handle);
    } else if (const auto* c = std::get_if<dr::RootConstants>(&r)) {
      o += " C";
      for (const u32 w : c->words) o += std::format("{:x},", w);
    } else if (const auto* v = std::get_if<dr::RootView>(&r)) {
      o += std::format(" V{:x}/{:x}", v->address, v->size);
    } else {
      o += " -";
    }
  }
  o += " ]";
  return o;
}

u64 vertex_fold(const dr::State& s) {
  u64 h = 0;
  for (const auto& v : s.vertex) h = std::rotl(h, 7) ^ v.address ^ (u64{v.size} << 20) ^ (u64{v.stride} << 40);
  return h;
}

void one_case(Mix& m, std::string& out) {
  const u64 np = 1 + m.below(4);
  std::vector<std::unique_ptr<pl::HostPipeline>> pipes;
  std::vector<std::unique_ptr<pl::HostPipeline>> variants;
  for (u64 j = 0; j < np; ++j) {
    pipes.push_back(make_pipeline(m, j));
    const u64 v = m.below(3);
    if (v == 0) {
      variants.push_back(nullptr);
    } else {
      auto q = std::make_unique<pl::HostPipeline>();
      q->rects = m.below(4) == 0;
      q->mesh = m.below(4) == 0;
      q->name = "q";
      variants.push_back(std::move(q));
    }
  }
  std::array<u64, kSlots> slots{};
  for (usize i = 0; i < kSlots; ++i) {
    slots[i] = reinterpret_cast<u64>(&g_slot_memory[i][0]);
    const u64 kind = m.below(6);
    if (kind == 0) {
      std::memset(g_slot_memory[i], 0, sizeof g_slot_memory[i]);
      continue;
    }
    const bool described = kind == 1 || kind == 2 || kind == 4;
    std::array<u32, 6> words{};
    if (described) {
      words[0] = kFormats[m.below(12)];
      words[1] = static_cast<u32>(m.below(5));
      words[2] = static_cast<u32>(m.below(4));
      words[3] = static_cast<u32>(m.below(16));
    }
    if (kind >= 4) {
      gpu::descriptor::create_dsv(nullptr, nullptr, described ? &words : nullptr, slots[i]);
    } else {
      gpu::descriptor::create_rtv(nullptr, nullptr, described ? &words : nullptr, slots[i]);
    }
  }
  auto bound = [&](const dr::State& s) -> const pl::HostPipeline* {
    return s.pipeline == 0 ? nullptr : pipes[s.pipeline - 1].get();
  };
  auto variant = [&](const dr::State& s) -> const pl::HostPipeline* {
    return s.pipeline == 0 ? nullptr : variants[s.pipeline - 1].get();
  };
  dr::State s;
  s.input_vertex = dr::InputKey{{1, 2}, 3, 4, 5};
  s.input_index = dr::InputKey{{1, 2}, 3, 4, 0};
  const dr::HostList* list = reinterpret_cast<const dr::HostList*>(&s);
  const u64 k0 = m.below(np + 1);
  s.set_pipeline(k0);
  out += std::format(" P{}", k0);
  const u64 ops = 1 + m.below(12);
  for (u64 o = 0; o < ops; ++o) {
    const u64 op = m.below(22);
    out += std::format(" |{}", op);
    switch (op) {
      case 0: {
        const u64 k = m.below(np + 1);
        s.set_pipeline(k);
        out += std::format(" P{}", k);
        break;
      }
      case 1: {
        const u64 kk = m.below(4);
        u64 mask = 0;
        if (kk == 0) {
          mask = ~u64{0};
        } else if (kk == 1) {
          mask = m.next();
        } else if (kk == 3) {
          mask = 0;
        } else {
          for (u64 i = 0; i < 4; ++i) {
            const u64 f = m.below(4);
            u64 v = 0;
            if (f == 1) {
              v = 0xffff;
            } else if (f == 2) {
              v = 1;
            } else if (f == 3) {
              v = m.below(0x10000);
            }
            mask |= v << (16 * i);
          }
        }
        s.set_quad_mask(mask);
        out += std::format(" M{:x}", mask);
        break;
      }
      case 2: {
        const u64 j = m.below(np);
        const dr::Quad c = s.quad_class(*pipes[j]);
        out += c.whole ? std::string(" Q-") : std::format(" Q{},{}", c.pixels, c.partial ? 1 : 0);
        break;
      }
      case 3: {
        const bool r = s.masked_out_of(bound(s));
        out += std::format(" O{}", r ? 1 : 0);
        break;
      }
      case 4: {
        const u64 j = m.below(np);
        const pl::HostPipeline& r = s.quad_pipeline_by(*pipes[j], [&] { return variant(s); });
        out += std::format(" V{}{}", &r == pipes[j].get() ? 'p' : 'v', s.quad_bits);
        break;
      }
      case 5: {
        g_noted = m.below(3) == 0;
        const bool cs = m.below(2) == 0;
        const u32 slot = static_cast<u32>(m.below(6));
        const u64 handle = 0x10'0000 + m.below(8) * 0x20;
        s.set_table(cs, slot, handle);
        const dr::SlotTable& at = s.table_slots[cs ? 1 : 0][slot];
        out += std::format(" T{:x},{}:{:x},{},{}", at.table, static_cast<u32>(at.described.kind), at.described.value,
                           at.built->made ? 1 : 0, at.built->prior ? 1 : 0);
        out += roots_said(s, cs);
        break;
      }
      case 6: {
        const bool cs = m.below(2) == 0;
        const u32 slot = static_cast<u32>(m.below(6));
        const u64 address = m.below(0x10000) * 16;
        const u64 size = m.below(4) * 0x100;
        s.set_view(cs, slot, address, size);
        out += roots_said(s, cs);
        break;
      }
      case 7: {
        const bool cs = m.below(2) == 0;
        const u32 slot = static_cast<u32>(m.below(6));
        const u64 n = m.below(5);
        const u32 offset = static_cast<u32>(m.below(6));
        std::vector<u32> values;
        for (u64 i = 0; i < n; ++i) values.push_back(static_cast<u32>(m.next()));
        s.set_constants(cs, slot, values, offset);
        out += roots_said(s, cs);
        break;
      }
      case 8: {
        const u32 start = static_cast<u32>(m.below(34));
        const u64 n = m.below(4);
        std::vector<dr::VertexView> views;
        for (u64 i = 0; i < n; ++i) {
          const u64 address = m.next();
          const u32 size = static_cast<u32>(m.below(0x10000));
          const u32 stride = static_cast<u32>(m.below(64));
          views.push_back(dr::VertexView{address, size, stride});
        }
        s.set_vertex_buffers(start, views);
        out += std::format(" f{:x},{}", vertex_fold(s), s.input_vertex ? 1 : 0);
        break;
      }
      case 9: {
        const u32 start = static_cast<u32>(m.below(34));
        const u32 count = static_cast<u32>(m.below(40));
        s.clear_vertex_buffers(start, count);
        out += std::format(" f{:x},{}", vertex_fold(s), s.input_vertex ? 1 : 0);
        break;
      }
      case 10: {
        const bool some = m.below(3) != 0;
        std::optional<dr::IndexView> view;
        if (some) {
          const u64 address = m.next();
          const u32 size = static_cast<u32>(m.below(0x10000));
          const u32 format = static_cast<u32>(m.below(64));
          view = dr::IndexView{address, size, format};
        }
        s.set_index_buffer(view ? &*view : nullptr);
        out += std::format(" x{:x},{},{},{}", s.index.address, s.index.size, s.index.format, s.input_index ? 1 : 0);
        break;
      }
      case 11: {
        const u64 n = m.below(5);
        std::vector<u64> handles;
        for (u64 i = 0; i < n; ++i) {
          const u64 hk = m.below(7);
          handles.push_back(hk == 0 ? 0 : slots[hk - 1]);
        }
        const u64 dk = m.below(7);
        const u64 depth = dk == 0 ? 0 : slots[dk - 1];
        s.set_targets(list, handles, depth);
        out += std::format(" k{:x},{:x},{},{},{}", s.targets_key, s.depth_state, s.target_views.size(),
                           s.depth_view ? 1 : 0, s.targets_set ? 1 : 0);
        break;
      }
      case 12: {
        const u64 r = m.below(2);
        s.host_pipeline = 7;
        s.host_roots = {1, 2};
        s.host_heaps = {3, 4};
        if (r == 0) {
          s.replay(list);
        } else {
          s.after_foreign(list);
        }
        out += std::format(" p{},{},{},{},{},{}", s.part, s.host_pipeline, s.host_roots[1], s.host_heaps[0],
                           s.input_vertex ? 1 : 0, s.input_index ? 1 : 0);
        break;
      }
      case 13: {
        const u64 sub = m.below(6);
        if (sub == 0) {
          const u32 t = static_cast<u32>(m.below(22));
          s.set_topology(list, t);
        } else if (sub == 1) {
          const f32 x = static_cast<f32>(m.below(2000));
          const f32 y = static_cast<f32>(m.below(2000));
          const f32 w = static_cast<f32>(m.below(2000));
          const f32 hh = static_cast<f32>(m.below(2000));
          const f32 lo = static_cast<f32>(m.below(2));
          const f32 hi = static_cast<f32>(m.below(2));
          const std::array<dr::Viewport, 1> v{dr::Viewport{x, y, w, hh, lo, hi}};
          s.set_viewports(list, v);
        } else if (sub == 2) {
          const i32 left = static_cast<i32>(m.below(4000));
          const i32 top = static_cast<i32>(m.below(4000));
          const i32 right = static_cast<i32>(m.below(4000));
          const i32 bottom = static_cast<i32>(m.below(4000));
          const std::array<dr::Rect, 1> r{dr::Rect{left, top, right, bottom}};
          s.set_scissors(list, r);
        } else if (sub == 3) {
          const bool some = m.below(3) != 0;
          if (some) {
            const f32 r = static_cast<f32>(m.below(256));
            const f32 g = static_cast<f32>(m.below(256));
            const f32 bl = static_cast<f32>(m.below(256));
            const f32 a = static_cast<f32>(m.below(256));
            const std::array<f32, 4> f{r, g, bl, a};
            s.set_blend_factor(list, &f);
          } else {
            s.set_blend_factor(list, nullptr);
          }
        } else if (sub == 4) {
          const u32 r = static_cast<u32>(m.below(256));
          s.set_stencil_ref(list, r);
        } else {
          const f32 lo = static_cast<f32>(m.below(100));
          const f32 hi = static_cast<f32>(m.below(100));
          s.set_depth_bounds(list, lo, hi);
        }
        break;
      }
      case 14: {
        const bool cs = m.below(2) == 0;
        const u8 slot = static_cast<u8>(m.below(8));
        const u64 rk = m.below(5);
        const u32 dword = static_cast<u32>(m.below(6));
        shader::RootType root = shader::RootType::ImmediateSampler;
        if (rk == 0) {
          root = shader::RootType::Constants;
        } else if (rk == 1) {
          root = shader::RootType::Descriptor;
        } else if (rk == 2) {
          root = shader::RootType::Table;
        } else if (rk == 3) {
          root = static_cast<shader::RootType>(0x104);
        }
        out += std::format(" u{:x}", s.user_value(cs, slot, root, dword));
        break;
      }
      case 15: {
        const u64 j = m.below(np);
        const u32 x = static_cast<u32>(m.below(1000));
        const u32 y = static_cast<u32>(m.below(1000));
        const u32 z = static_cast<u32>(m.below(10));
        const std::array<u32, 3> g = dr::groups_of(*pipes[j], {x, y, z});
        out += std::format(" g{},{},{}", g[0], g[1], g[2]);
        break;
      }
      case 16: {
        const u64 j = m.below(np);
        const auto r = dr::group_base(*pipes[j]);
        out += r ? std::format(" B{},{}", r->first, r->second) : std::string(" B-");
        break;
      }
      case 17: {
        const u32 e = static_cast<u32>(m.next());
        u32 k = 3;
        switch (dr::entry_kind(e)) {
          case dr::ViewKind::Srv: k = 0; break;
          case dr::ViewKind::Uav: k = 1; break;
          case dr::ViewKind::Cbv: k = 2; break;
          default: break;
        }
        out += std::format(" e{}", k);
        break;
      }
      case 18: {
        const u32 e = static_cast<u32>(m.next());
        const u64 own = m.below(4);
        const bool owed = m.below(2) == 0;
        const u64 lasts = m.below(3);
        const u32 word = static_cast<u32>(m.next());
        dr::Entry found;
        found.word = word;
        found.owed = owed;
        found.lasts = lasts == 0 ? dr::Lasts::Counts : lasts == 1 ? dr::Lasts::Opening : dr::Lasts::List;
        found.own = static_cast<dr::Own>(own);
        out += std::format(" w{:x}", dr::walked(e, found));
        break;
      }
      case 19: {
        const u64 len = m.below(200);
        const u64 ne = m.below(10);
        dr::Built built;
        built.words.assign(len, 0);
        for (u64 i = 0; i < ne; ++i) {
          if (len == 0) break;
          const u32 k = static_cast<u32>(m.below(len));
          const bool owing = m.below(2) == 0;
          const u32 c = static_cast<u32>(m.below(4));
          built.entries.push_back(k | (owing ? dr::kOwed : 0) | c << 16);
        }
        built.owe();
        out += std::format(" o{}:", built.owed);
        for (const u64 w : built.owing) out += std::format("{:x},", w);
        const u32 q = static_cast<u32>(m.below(len + 70));
        out += std::format(" {}", built.owes(q) ? 1 : 0);
        break;
      }
      case 20: {
        const u64 sk = m.below(6);
        std::optional<dr::Steady> steady;
        if (sk == 1) steady = dr::Steady{dr::Steady::Kind::Read, false};
        if (sk == 2) steady = dr::Steady{dr::Steady::Kind::Any, false};
        if (sk == 3) steady = dr::Steady{dr::Steady::Kind::Held, false};
        if (sk == 4) steady = dr::Steady{dr::Steady::Kind::Object, false};
        if (sk == 5) steady = dr::Steady{dr::Steady::Kind::Texture, false};
        out += std::format(" l{}", static_cast<u32>(dr::lasts_of(steady)));
        break;
      }
      default: {
        const u64 t = m.below(8);
        auto* const texture = reinterpret_cast<ID3D12Resource*>(static_cast<usize>(0x5000 + t * 16));
        const bool has = m.below(4) != 0;
        std::array<u32, 6> desc{};
        if (has) {
          desc[0] = kDepthFormats[m.below(8)];
          desc[1] = 3;
          desc[2] = static_cast<u32>(m.below(4));
        }
        out += std::format(" D{:x}", dr::depth_state(texture, has ? &desc : nullptr));
        break;
      }
    }
    out += took();
  }
}

int gpu_draw_set_cases(u64 n) {
  install();
  Mix m{0x3c0f'1e5e};
  for (u64 c = 0; c < n; ++c) {
    std::string out;
    one_case(m, out);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), out.c_str());
  }
  return 0;
}

}  // namespace

int gpu_draw_set_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-draw-set") == 0)
    return gpu_draw_set_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
