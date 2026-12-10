// `refdiff gpu-draw-ready <n>` (refdiff-rs gpu_draw_ready.rs: draw.rs's
// views made ready before a draw, as they stand, with stand-ins for what they
// ask: the views at table entries, staged records, the host heap's view, the
// fed heap's copies, the host side of textures, halves and texture.rs): each
// case makes 1-4 host copies of title memory, a heap and 1-3 pipelines, then
// runs up to 10 asks: readable of every kind with or without a staged view
// (its texture's resolution, its buffer's copy), half_twins, bytes_word,
// prepare_with (the Rust's prepare_for), the input views, the epochs, the
// targets, and stores()/cast_use() moved. Each prints its answer and what the
// stand-ins were asked. Never two draws of the stream in one expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_ready.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/shader/emit/shader.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace sh = larp::gpu::shadow;
namespace dh = larp::gpu::descriptor::host;
namespace dg = larp::gpu::descriptor;
namespace pipeline = larp::gpu::pipeline;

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
u64 g_uses = 0;
u64 g_refresh = 0;
bool g_bind = true;
u64 g_heap = 0;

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
  h.bind = [](dr::State&, const dr::HostList*, const pipeline::HostPipeline& p, bool compute) {
    g_said += std::format(" bd{}{}", p.name, compute ? 1 : 0);
    return g_bind;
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

std::string vf(const dg::View& v) {
  if (const auto* c = std::get_if<dg::Constant>(&v)) return std::format("C{:x}.{:x}", c->address, c->size);
  if (const auto* s = std::get_if<dg::Shader>(&v)) {
    return s->desc ? std::format("S{:x}d{:x}", s->resource, (*s->desc)[0]) : std::format("S{:x}", s->resource);
  }
  if (const auto* u = std::get_if<dg::Unordered>(&v)) {
    return u->desc ? std::format("U{:x}.{:x}d{:x}", u->resource, u->counter, (*u->desc)[0])
                   : std::format("U{:x}.{:x}", u->resource, u->counter);
  }
  return "?";
}

// What the stand-ins' rules go by: the resource, or the address.
u64 key(const dg::View& v) {
  if (const auto* c = std::get_if<dg::Constant>(&v)) return c->address;
  if (const auto* s = std::get_if<dg::Shader>(&v)) return s->resource;
  if (const auto* u = std::get_if<dg::Unordered>(&v)) return u->resource;
  return 0;
}

std::array<u32, 10> filled() {
  std::array<u32, 10> d;
  d.fill(0x77);
  return d;
}

// A texture view's host side as the cases make it (descriptor::host::TextureSide's fields).
struct FSide {
  bool cast = false;
  std::optional<u64> copy;
  std::optional<u64> twin;
  std::optional<usize> alias;
};
struct FKept {
  std::optional<dg::View> placed;
  FSide side;
};

// What the walks ask (readable_by's, half_twins_by's and bytes_word_by's `A`).
struct A {
  void* list_ptr(const dr::HostList* list) const { return const_cast<void*>(static_cast<const void*>(list)); }
  // half_twins
  bool in_heap(u64 h) const {
    g_said += std::format(" ix{:x}", h);
    return h >= g_heap && (h - g_heap) / 32 < 40;
  }
  std::optional<dg::View> staged_view(u64 h) const {
    g_said += std::format(" sr{:x}", h);
    const u64 e = h >> 5;
    if (e % 4 == 0) return std::nullopt;
    g_said += std::format(" fd{:x}", h);
    if (e % 3 != 1) return std::nullopt;
    return dg::View{dg::Unordered{0x200 + e % 13, 1, std::nullopt}};
  }
  std::optional<dg::View> view(u64 h) const {
    g_said += std::format(" vw{:x}", h);
    const u64 e = h >> 5;
    if (e % 7 == 5) return std::nullopt;
    return dg::View{dg::Shader{0x300 + e % 11, std::nullopt}};
  }
  std::optional<dg::View> looked(const dg::View* v) const {
    if (v == nullptr) {
      g_said += " lk-";
      return dg::View{dg::Constant{1, 1}};
    }
    g_said += " lk" + vf(*v);
    const u64 k = key(*v);
    if (k % 3 == 0) return std::nullopt;
    return dg::View{dg::Constant{0x9000 + k, 8}};
  }
  // bytes_word
  std::optional<std::pair<u64, u32>> carried_bytes(u64 h) const {
    g_said += std::format(" sr{:x}", h);
    const u64 e = h >> 5;
    if (e % 4 == 0) return std::nullopt;
    g_said += std::format(" cb{:x}", h);
    if (e % 5 == 0) return std::nullopt;
    const sh::ShadowRef& c = g_copies[e % g_copies.size()];
    return std::pair<u64, u32>{c->start + (e * 16) % c->len, static_cast<u32>((e % 9) * 16 + 4)};
  }
  std::optional<u32> heap_view(u64 at, u32 len) const {
    g_said += std::format(" hv{:x}+{:x}", at, len);
    if ((at >> 6) % 4 == 1) return std::nullopt;
    return static_cast<u32>((at >> 4) & 0xffff);
  }
  sh::ShadowRef copy_holding(u64 at, u64 len) const {
    g_said += std::format(" ch{:x}+{:x}", at, len);
    if ((at >> 6) % 3 == 2) return nullptr;
    for (const auto& c : g_copies)
      if (c->start <= at && at < c->start + c->len) return c;
    return nullptr;
  }
  // readable
  std::optional<dg::View> placed_texture(const dg::View& v) const {
    g_said += " pt" + vf(v);
    if (const auto* s = std::get_if<dg::Shader>(&v); s != nullptr && s->resource % 5 == 1) {
      return dg::View{dg::Shader{s->resource + 0x40, filled()}};
    }
    if (const auto* u = std::get_if<dg::Unordered>(&v); u != nullptr && u->resource % 5 == 1) {
      return dg::View{dg::Unordered{u->resource + 0x40, 0, filled()}};
    }
    return std::nullopt;
  }
  std::optional<std::tuple<sh::ShadowRef, u64, u64>> buffer_copy(const dg::View& v) const {
    g_said += " bc" + vf(v);
    const u64 k = key(v);
    if (k % 3 == 0) return std::nullopt;
    const sh::ShadowRef& c = g_copies[k % g_copies.size()];
    return std::tuple<sh::ShadowRef, u64, u64>{c, c->start + (k * 16) % c->len, (k % 0x40) * 4 + 4};
  }
  void used_again(const sh::ShadowRef& c) const { g_said += std::format(" ua{}", c->id); }
  bool writes_stay(const sh::ShadowRef& c) const {
    g_said += std::format(" ws{}", c->id);
    return c->id % 3 == 0;
  }
  bool only_held(const sh::ShadowRef& c) const {
    g_said += std::format(" oh{}", c->id);
    return c->id % 2 == 0;
  }
  bool uploaded(const sh::ShadowRef& c) const {
    g_said += std::format(" up{}", c->id);
    return (c->id / 2) % 2 == 0;
  }
  bool owned_use(const sh::ShadowRef& c, const dr::HostList*, u64 a, u64 l) const {
    g_said += std::format(" ou{}:{:x}+{:x}", c->id, a, l);
    return c->id % 5 == 0;
  }
  // The copy's refresh is the layer's (as gpu-draw-prep's cases have it).
  void refresh(const sh::ShadowRef& c, const dr::HostList* list, u64 a, u64 l) const {
    sh::Shadow::refresh(c, list_ptr(list), a, l, 0);
  }
  void gpu_writes(const sh::ShadowRef& c, const dr::HostList*, u64 a, u64 l) const {
    g_said += std::format(" gw{}:{:x}+{:x}", c->id, a, l);
  }
  FSide side(const dg::View& v, bool placed) const {
    g_said += std::format(" sd{}{}", vf(v), placed ? 1 : 0);
    const u64 r = key(v);
    FSide s;
    s.cast = (r / 3) % 2 == 1;
    if (r % 4 != 3) s.copy = r ^ 0x50;
    if (r % 6 == 2) s.twin = r + 0x70;
    if (r % 7 == 4) s.alias = static_cast<usize>(r + 0x90);
    return s;
  }
  u32 flags(const std::optional<u64>& t) const {
    g_said += std::format(" fl{:x}", *t);
    return static_cast<u32>(*t % 4);
  }
  bool alias(const dr::HostList*, usize texture, usize source) const {
    g_said += std::format(" al{:x}<{:x}", texture, source);
    return source % 2 == 0;
  }
  void uses(const dr::HostList*, usize resource, const std::optional<u64>& copy, u32 state) const {
    g_said += std::format(" us{:x}/{:x}:{:x}", resource, *copy, state);
  }
  void holds_twin(const dr::HostList*, const std::optional<u64>& twin) const {
    g_said += std::format(" ht{:x}", *twin);
  }
};

dg::View make_view(Mix& m) {
  const u64 vk = m.below(3);
  const u64 r = m.below(16);
  if (vk == 0) return dg::View{dg::Shader{r, std::nullopt}};
  if (vk == 1) {
    const u64 c = m.below(3);
    return dg::View{dg::Unordered{r, c, std::nullopt}};
  }
  const u64 s = m.below(0x100);
  return dg::View{dg::Constant{0x4000'0000 + r * 16, static_cast<u32>(s)}};
}

std::string steady_text(const std::optional<dr::Steady>& s) {
  if (!s) return "-";
  switch (s->kind) {
    case dr::Steady::Kind::Any: return "a";
    case dr::Steady::Kind::Read: return "r";
    case dr::Steady::Kind::Held: return std::format("h{}", s->writes ? 1 : 0);
    case dr::Steady::Kind::Object: return "o";
    case dr::Steady::Kind::Texture: return "t";
  }
  return "?";
}

struct Pipe {
  std::unique_ptr<pipeline::HostPipeline> p;
  std::unique_ptr<pipeline::HostPipeline> q;
};

void one_case(Mix& m, std::string& out) {
  g_copies.clear();
  g_uses = 0;
  g_refresh = 0;
  dr::cast_use().clear();
  dr::stores() = true;
  const u64 n = 1 + m.below(4);
  for (u64 j = 0; j < n; ++j) {
    const u64 id = 1 + m.below(12);
    const u64 s0 = m.below(256);
    const u64 s1 = m.below(4);
    const u64 len = 16 + m.below(0x3000);
    const u64 g0 = m.below(0x10'0000);
    const u64 gpu = 0x7'0000'0000ull + g0 * 16;
    const bool owned = m.below(4) == 0;
    sh::ShadowRef c = sh::Shadow::make(buffer(gpu), nullptr, gpu, 0x10000 + s0 * 0x1000 + s1 * 64, len);
    c->id = id;
    c->owned_memory = owned;
    g_copies.push_back(std::move(c));
  }
  const u64 hk = m.below(4);
  g_heap = 0x10'0000 * (1 + hk);
  const u64 np = 1 + m.below(3);
  std::vector<Pipe> pipes;
  for (u64 j = 0; j < np; ++j) {
    const u64 kind = m.below(8);
    const bool compute = kind == 0;
    const bool mesh = kind == 1 || kind == 2;
    const bool rects = m.below(3) == 0;
    const u64 sk = m.below(4);
    const u32 samples = std::array<u32, 4>{1, 2, 4, 8}[sk];
    const u32 sample_mask = static_cast<u32>(m.below(0x10000));
    const u32 slots = static_cast<u32>(m.below(64));
    Pipe e;
    e.p = std::make_unique<pipeline::HostPipeline>();
    e.p->compute = compute;
    e.p->mesh = mesh;
    e.p->rects = rects;
    e.p->name = std::format("p{}", j);
    e.p->samples = samples;
    e.p->sample_mask = sample_mask;
    e.p->slots = slots;
    const bool has = m.below(2) == 1;
    if (has) {
      const u64 vk = m.below(4);
      const u32 vslots = static_cast<u32>(m.below(64));
      e.q = std::make_unique<pipeline::HostPipeline>();
      e.q->compute = compute;
      e.q->mesh = vk == 1 ? !mesh : mesh;
      e.q->rects = vk == 0 ? !rects : rects;
      e.q->name = std::format("q{}", j);
      e.q->samples = samples;
      e.q->sample_mask = sample_mask;
      e.q->slots = vslots;
    }
    pipes.push_back(std::move(e));
  }
  dr::State s;
  const dr::HostList* list = reinterpret_cast<const dr::HostList*>(&s);
  A a;
  const u64 ops = 1 + m.below(10);
  for (u64 o = 0; o < ops; ++o) {
    const u64 op = m.below(12);
    out += std::format(" |{}", op);
    if (op <= 4) {
      const u64 kk = m.below(3);
      const dr::ViewKind kind = kk == 0 ? dr::ViewKind::Srv : kk == 1 ? dr::ViewKind::Uav : dr::ViewKind::Cbv;
      const dg::View view = make_view(m);
      const u64 st = m.below(4);
      std::optional<FKept> texture;
      std::optional<std::tuple<sh::ShadowRef, u64, u64>> answer;
      if (st != 0) {
        const u64 tex = m.below(3);
        if (tex != 0) {
          FKept k;
          const u64 pk = m.below(2);
          if (pk != 0) k.placed = make_view(m);
          k.side.cast = m.below(2) == 1;
          const u64 ck = m.below(4);
          if (ck != 0) k.side.copy = m.below(32);
          const u64 tk = m.below(3);
          if (tk == 0) {
            const u64 t = m.below(16);
            k.side.twin = 0x700 + t;
          }
          const u64 ak = m.below(4);
          if (ak == 0) {
            const u64 t = m.below(16);
            k.side.alias = static_cast<usize>(0x800 + t);
          }
          texture = std::move(k);
        }
        const u64 ak = m.below(3);
        if (ak != 0) {
          const u64 j = m.below(n);
          const u64 off = m.below(g_copies[j]->len);
          const u64 l = m.below(0x100);
          answer.emplace(g_copies[j], g_copies[j]->start + off, l);
        }
        out += std::format(" s{}{}", tex, ak);
      }
      const FKept* kept = texture ? &*texture : nullptr;
      const std::optional<dr::Steady> r = dr::readable_by(a, list, kind, view, kept, std::move(answer));
      out += std::format(" R{}{}", kk, vf(view));
      out += took();
      out += " =" + steady_text(r);
    } else if (op == 5) {
      const u64 t = m.below(48);
      const u64 table = g_heap + t * 32;
      const u64 nh = m.below(6);
      std::vector<u32> halves;
      for (u64 i = 0; i < nh; ++i) halves.push_back(static_cast<u32>(m.below(64)));
      const std::vector<dr::HalfTwin> twins = dr::half_twins_by(a, table, halves);
      out += std::format(" H{:x}", table);
      out += took();
      out += " =";
      for (const auto& w : twins) out += std::format("{}:{}/{},", w.entry, vf(w.view), vf(w.twin));
    } else if (op == 6) {
      const u64 t = m.below(48);
      const u64 handle = g_heap + t * 32;
      const std::optional<u32> w = dr::bytes_word_by(a, list, handle, larp::shader::emit::shader::kBytesInHeap);
      out += std::format(" Y{:x}", handle);
      out += took();
      out += w ? std::format(" ={:x}", *w) : std::string(" =-");
    } else if (op == 7) {
      const u64 pk = m.below(np + 1);
      s.pipeline = static_cast<usize>(pk);
      const u64 tk = m.below(3);
      s.topology = tk == 0 ? 17 : 4;
      const bool indexed = m.below(2) == 1;
      const bool mesh = m.below(4) == 0;
      const u64 bk = m.below(5);
      g_bind = bk != 0;
      // prepare_for: pipeline::is_skipped, host_pipeline and quad_pipeline by the case's table.
      g_said += std::format(" sk{}", pk);
      bool ok = false;
      if (pk % 4 != 3) {
        const pipeline::HostPipeline* p = pk == 0 ? nullptr : pipes[pk - 1].p.get();
        ok = s.prepare_with(list, p, indexed, mesh,
                            [&]() -> const pipeline::HostPipeline* { return pk == 0 ? nullptr : pipes[pk - 1].q.get(); });
      }
      out += std::format(" P{}{}{}{}", pk, indexed ? 1 : 0, mesh ? 1 : 0, s.topology);
      out += took();
      out += std::format(" ={} q{:x} c", ok ? 1 : 0, s.quad_bits);
      for (const auto& c : s.input_copies)
        out += std::format("{}{}:{:x}+{:x},", c.index ? 'i' : 'v', c.copy->id, c.address, c.len);
      out += std::format(" k{}{}", s.input_vertex ? 1 : 0, s.input_index ? 1 : 0);
      if (s.targets_noted) {
        out += std::format(" T{}/{}/{:x}", s.targets_noted->first.first, s.targets_noted->first.second,
                           s.targets_noted->second);
      }
    } else if (op == 8) {
      const u64 which = m.below(3);
      const u64 j = m.below(n);
      const u64 off = m.below(g_copies[j]->len + 32);
      const u64 addr = g_copies[j]->start + off;
      const u64 sk = m.below(5);
      const u32 size = sk == 0 ? 0 : static_cast<u32>(m.below(0x180));
      if (which == 0) {
        const u64 f = m.below(2);
        s.index = dr::IndexView{addr, size, f == 0 ? 42u : 57u};
        out += " Ix";
      } else {
        const u64 slot = m.below(6);
        const u64 stride = m.below(64);
        s.vertex[slot] = dr::VertexView{addr, size, static_cast<u32>(stride)};
        out += std::format(" Iv{}", slot);
      }
    } else if (op == 9) {
      const u64 k = m.below(3);
      if (k == 0) {
        ++g_uses;
      } else if (k == 1) {
        ++g_refresh;
      } else {
        const u64 q = m.below(3);
        if (q == 0) {
          s.quad_mask = std::nullopt;
        } else {
          const u64 mask = m.next();
          s.quad_mask = mask;
        }
      }
      out += std::format(" E{}", k);
    } else if (op == 10) {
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
      const u64 ds = m.below(4);
      s.depth_state = static_cast<u32>(ds == 0 ? 0x10 : ds == 1 ? 0x20 : ds == 2 ? 0x30 : 0x2);
      out += std::format(" N{}{}{}", nt, dk, ds);
    } else {
      const bool v = m.below(2) == 1;
      dr::stores() = v;
      const u64 c = m.below(4);
      if (c == 0) dr::cast_use().clear();
      out += std::format(" Z{}{}", v ? 1 : 0, c);
    }
  }
  out += took();
  out += " W";
  for (const usize t : dr::cast_use().written) out += std::format("{:x},", t);
}

}  // namespace

int gpu_draw_ready_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-ready") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  install();
  Mix m{0x5b4e'a2d7};
  for (u64 c = 0; c < n; ++c) {
    std::string out;
    one_case(m, out);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), out.c_str());
  }
  g_copies.clear();
  return 0;
}
