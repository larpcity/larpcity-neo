// refdiff gpu-draw-bind <n>: draw.rs's State::bind (gpu/draw_bind.h,
// gpu-draw-8b) against the Rust's lines (refdiff-rs src/gpu_draw_bind.rs:
// State::bind and State::bind_root_if_changed verbatim, rt.rs's
// instances_view and is_positions_slot verbatim). Both sides run the same
// stand-ins, each saying what it is asked and drawing its answer from the
// case's stream at the ask: the memo's switch " cm" and scope " ms"/" me",
// pass_state_left " pl", set_again " ag", draws_by_pipeline " dp", the mark
// " mk" (its name "<…>" where asked), cardzones::pipeline " cp",
// targets_name " tn", CAST_USE's clear " cu", the heap's host " hp", keep
// " kp", the commands " SH[…]", " RS", " PS", used_pipeline " up", rt's
// walks_bound " wb", heap_structures " hs", walks_unbuilt " wu", structure
// " rt", pool " po", counters " ct", STORES " ss", table_lists " tl",
// sampler_tables " sm", memory_ready " mr", view_bias " vb", host_word
// " hw", user_value " uv", the root arguments " S"/" K" and Sent's begin
// " sb", structure_view_address " sv", heap_buffers " hb", view_shifts
// " vs", roots_ref " rf", root_srv_at " ra", root_srv " rv", upload_view
// " ul", root_view " ro", root_uav " ru", and the once lines " once<…>".
// A case: 1-3 pipelines of 1-2 stages (their root views, user data and plan
// drawn), a state, then 1-3 binds of one of them (the bound heaps drawn
// again at some). After each its answer and what the state keeps: the host
// heaps, roots and pipeline and the scratch's made and values. No hash map:
// nothing is printed in an unspecified order. Never two draws in one
// expression.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_bind.h"

using namespace larp;
namespace dr = larp::gpu::draw;
using larp::shader::RootType;

namespace {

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

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}
unsigned b(bool v) { return v ? 1u : 0u; }
std::string opt(std::optional<u64> v) { return v ? std::format("{:x}", *v) : std::string("-"); }

// ---- The pipeline (pipeline::HostPipeline's fields bind reads).
struct ShaderSI {
  std::string hash;
};
struct HostSI {
  std::vector<gpu::UserData> user_data;
};
struct TranslatedSI {
  HostSI host;
  bool stores = false;
  bool stores_by_address = false;
};
struct PlanSI {
  bool lists = false;
  bool memory = false;
  bool structures = false;
  std::array<u64, 4> biased{};
  std::array<std::optional<std::pair<u8, u32>>, 4> structure_user{};
  std::vector<u32> table_used;
  [[nodiscard]] bool is_biased(u8 slot) const noexcept { return (biased[slot / 64] >> (slot % 64) & 1) != 0; }
};
struct StageSI {
  std::shared_ptr<ShaderSI> shader;
  std::optional<std::pair<u32, u32>> user_data;
  std::vector<std::pair<u8, u32>> root_cbvs, root_srvs, root_uavs;
  bool walks_listed = false;
  bool heap_structures = false;
  PlanSI plan;
  TranslatedSI t;
  [[nodiscard]] const TranslatedSI& translated() const { return t; }
};
struct PSI {
  usize pso = 0;
  usize root = 0;
  std::string name;
  std::vector<StageSI> stages;
};

// ---- The state (its fields bind reads and writes, its methods as stand-ins).
struct SentSI {
  void set(const dr::HostList*, bool compute, u32 param, dr::Arg kind, u64 value) {
    say(" S{}.{}.{}.{:x}", b(compute), param, static_cast<unsigned>(kind), value);
  }
  void constants(const dr::HostList*, bool compute, u32 param, std::span<const u32> values) {
    say(" K{}.{}[", b(compute), param);
    for (const u32 v : values) say("{:x},", v);
    say("]");
  }
  void begin(bool compute) { say(" sb{}", b(compute)); }
};
struct ScratchSI {
  std::vector<std::pair<u8, u32>> made;
  std::vector<u32> values;
};

struct StateSI {
  std::array<usize, 2> heaps{};
  std::array<usize, 2> host_heaps{};
  std::array<usize, 2> host_roots{};
  usize host_pipeline = 0;
  u64 targets_key = 0;
  std::vector<dr::Root> graphics;
  std::vector<dr::Root> compute;
  SentSI sent;
  ScratchSI scratch;

  template <class F>
  void bind_root_if_changed(bool cs, usize root, F&& set) {
    if (host_roots[cs ? 1 : 0] != root) {
      set();
      host_roots[cs ? 1 : 0] = root;
      sent.begin(cs);
    }
  }
  void set_again(const dr::HostList*) { say(" ag"); }
  std::string targets_name() const {
    say(" tn");
    return "targets";
  }
  const std::vector<dr::Root>& roots_ref(bool cs) const {
    say(" rf{}", b(cs));
    return cs ? compute : graphics;
  }
  std::optional<dr::MemoryReady> memory_ready(const dr::HostList*, bool cs, bool writes) {
    say(" mr{}.{}", b(cs), b(writes));
    if (r(4) == 0) return std::nullopt;
    const u32 d = r(0x100);
    const u32 f = r(0x100);
    dr::MemoryReady m;
    m.directory = 0xd000'0000 + u64{d} * 16;
    m.faults = 0xf000'0000 + u64{f} * 16;
    return m;
  }
  u32 host_word(bool cs, u32 kind, u8 slot, u32 dword, const dr::MemoryReady* memory) const {
    say(" hw{}.{:x}.{}.{}.{}", b(cs), kind, unsigned{slot}, dword, b(memory != nullptr));
    return r(0x10000);
  }
  u32 user_value(bool cs, u8 slot, RootType root, u32 dword) const {
    say(" uv{}.{}.{:x}.{}", b(cs), unsigned{slot}, static_cast<u32>(root), dword);
    return r(0x10000);
  }
  std::optional<u64> structure_view_address(bool cs, u8 slot, u32 dword) const {
    say(" sv{}.{}.{}", b(cs), unsigned{slot}, dword);
    if (r(3) == 0) return std::nullopt;
    const u32 g = r(0x100);
    return 0x7000'0000 + u64{g} * 0x100;
  }
  std::optional<std::tuple<dr::HostRef, u64, u64, u64>> upload_view(const dr::HostList*, u64 address) {
    say(" ul{:x}", address);
    if (r(3) != 0) return std::nullopt;
    const u32 gc = r(3);
    const u64 step = gc == 0 ? 64 : 256;
    const u32 g = r(0x100);
    return std::tuple<dr::HostRef, u64, u64, u64>{dr::HostRef{}, 0, 0x6000'0000 + u64{g} * step, 0};
  }
};

// The memo's scope: says its end where it was made.
struct ScopeSI {
  bool on = false;
  explicit ScopeSI(bool o) : on(o) {}
  ScopeSI(const ScopeSI&) = delete;
  ScopeSI& operator=(const ScopeSI&) = delete;
  ~ScopeSI() {
    if (on) say(" me");
  }
};

// ---- What bind asks.
struct AskSI {
  using Heap = usize;

  static ScopeSI memo_scope(const dr::HostList*) {
    say(" cm");
    const bool on = r(4) == 0;
    if (on) say(" ms");
    return ScopeSI(on);
  }
  static bool pass_state_left(const dr::HostList*) {
    say(" pl");
    return r(3) == 0;
  }
  static bool draws_by_pipeline() {
    say(" dp");
    return r(3) == 0;
  }
  template <class F>
  static void mark(const dr::HostList*, u64 what, F&& name) {
    say(" mk{:x}", what);
    if (r(2) == 1) {
      const std::string n = name();
      say("<{}>", n);
    }
  }
  static std::string pipeline_name(const PSI& p) {
    say(" cp");
    return p.name;
  }
  static usize id(usize object) { return object; }
  static void cast_use_clear() { say(" cu"); }
  static std::optional<Heap> heap_host(usize h) {
    say(" hp{}", h);
    if (r(4) == 0) return std::nullopt;
    return 0x100 + h;
  }
  static void keep(const dr::HostList*, usize object) { say(" kp{:x}", object); }
  static void descriptor_heaps(const dr::HostList*, std::span<const Heap> heaps) {
    say(" SH[");
    for (const usize h : heaps) say("{:x},", h);
    say("]");
  }
  static void root_signature(const dr::HostList*, bool cs, usize root) { say(" RS{}.{:x}", b(cs), root); }
  static void pipeline_state(const dr::HostList*, usize pso) { say(" PS{:x}", pso); }
  static void used_pipeline(const dr::HostList*, const std::string& name) { say(" up{}", name); }
  static void walks_bound(const std::string& hash) { say(" wb{}", hash); }
  static bool heap_structures(const dr::HostList*, const std::string& hash) {
    say(" hs{}", hash);
    return r(4) != 0;
  }
  static void walks_unbuilt(const std::string& hash) { say(" wu{}", hash); }
  static void set_stores(bool v) { say(" ss{}", b(v)); }
  static std::optional<u64> table_lists(StateSI&, const dr::HostList*, const TranslatedSI&, const PlanSI&, bool cs,
                                        std::vector<std::pair<u8, u32>>& made) {
    say(" tl{}.{}", b(cs), made.size());
    const u32 n = r(4);
    for (u32 i = 0; i < n; ++i) {
      const u8 slot = static_cast<u8>(r(10));
      const u32 oc = r(6);
      u32 offset = ~u32{0};
      if (oc != 0) offset = r(0x1000) * 8;
      made.emplace_back(slot, offset);
    }
    if (r(4) == 0) return std::nullopt;
    const u32 h = r(0x100);
    return 0x5000'0000 + u64{h} * 32;
  }
  static void sampler_tables(StateSI&, const dr::HostList*, const std::vector<u32>& used, bool cs) {
    say(" sm{}.{}", b(cs), used.size());
  }
  static u32 view_bias(StateSI& st, bool cs, u8 slot) {
    const auto& roots = cs ? st.compute : st.graphics;
    say(" vb{}.{}", unsigned{slot}, roots.size());
    return r(16);
  }
  static std::optional<std::pair<u64, u64>> rt_structure(const dr::HostList*, std::optional<u64> title,
                                                         const std::string& hash, u32 view) {
    say(" rt{}.{}.{}", opt(title), hash, view);
    if (r(5) == 0) return std::nullopt;
    const u32 g = r(0x100);
    const u32 a = r(0x100);
    return std::pair<u64, u64>{0x8000'0000 + u64{g} * 0x100, 0x9000'0000 + u64{a} * 0x100};
  }
  static std::optional<u64> heap_buffers(StateSI&, const dr::HostList*) {
    say(" hb");
    if (r(4) == 0) return std::nullopt;
    const u32 g = r(0x100);
    return 0xa000'0000 + u64{g} * 8;
  }
  static std::optional<u64> view_shifts(StateSI&, const dr::HostList*) {
    say(" vs");
    if (r(4) == 0) return std::nullopt;
    const u32 g = r(0x100);
    return 0xb000'0000 + u64{g} * 8;
  }
  static bool root_srv_at(StateSI&, const dr::HostList*, std::optional<u64> gpu, u32 param, bool cs) {
    say(" ra{}.{}.{}", opt(gpu), param, b(cs));
    return r(6) != 0;
  }
  static std::optional<u64> root_srv(StateSI&, const dr::HostList*, u64 address, u64 size, bool biased) {
    say(" rv{:x}.{:x}.{}", address, size, b(biased));
    if (r(4) == 0) return std::nullopt;
    const u32 g = r(0x1000);
    return 0xc000'0000 + u64{g} * 4;
  }
  static std::optional<u64> root_view(StateSI&, const dr::HostList*, u64 address, u64 size) {
    say(" ro{:x}.{:x}", address, size);
    if (r(4) == 0) return std::nullopt;
    const u32 g = r(0x1000);
    return 0xe000'0000 + u64{g} * 256;
  }
  static std::optional<u64> rt_pool() {
    say(" po");
    if (r(3) == 0) return std::nullopt;
    const u32 g = r(0x100);
    return 0x4000'0000 + u64{g} * 0x100;
  }
  static std::optional<u64> rt_counters() {
    say(" ct");
    if (r(3) == 0) return std::nullopt;
    const u32 g = r(0x100);
    return 0x4100'0000 + u64{g} * 0x100;
  }
  static bool root_uav(StateSI&, const dr::HostList*, std::optional<u64> address, u32 param, bool cs, bool writes) {
    say(" ru{}.{}.{}.{}", opt(address), param, b(cs), b(writes));
    return r(8) != 0;
  }
  static void once_lists() {
    say(" once<draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory or "
        "no free slot)>");
  }
  static void once_memory() {
    say(" once<draw: dropped, its shader reads title memory by address and no view heap holds its views>");
  }
  static void once_strides() { say(" once<view heap: a shader picks buffers from one that is not set>"); }
  static void once_shifts() { say(" once<view heap: a shader reads buffers through one that is not set>"); }
  static void once_unset_read(u8 slot) {
    say(" once<root view: a shader reads one the title did not set|{}>", unsigned{slot});
  }
  static void once_positions(u8 slot) {
    say(" once<dispatch: dropped, its shader reads positions the host side does not have (or its structure view is "
        "not bound)|{}>",
        unsigned{slot});
  }
  static void once_unset_write(u8 slot) {
    say(" once<root view: a shader writes through one the title did not set|{}>", unsigned{slot});
  }
};

// ---- The driver (refdiff-rs's driver.rs, draw for draw).

u8 srv_slot() {
  const u32 c = r(12);
  switch (c) {
    case 6: return 254;
    case 7: {
      const u32 k = r(4);
      return static_cast<u8>(248 + k);
    }
    case 8: return 252;
    case 9: return 255;
    case 10: return 253;
    default: return static_cast<u8>(r(10));
  }
}

u8 uav_slot() {
  const u32 c = r(10);
  switch (c) {
    case 5: return 254;
    case 6: {
      const u32 k = r(4);
      return static_cast<u8>(248 + k);
    }
    case 7: return 252;
    case 8: return 253;
    default: return static_cast<u8>(r(10));
  }
}

void views(u32 n, bool srv, std::vector<std::pair<u8, u32>>& out, std::string& text) {
  for (u32 i = 0; i < n; ++i) {
    const u8 slot = srv ? srv_slot() : static_cast<u8>(r(10));
    const u32 param = r(16);
    out.emplace_back(slot, param);
    text += std::format("{}/{},", unsigned{slot}, param);
  }
}

void uavs(u32 n, std::vector<std::pair<u8, u32>>& out, std::string& text) {
  for (u32 i = 0; i < n; ++i) {
    const u8 slot = uav_slot();
    const u32 param = r(16);
    out.emplace_back(slot, param);
    text += std::format("{}/{},", unsigned{slot}, param);
  }
}

RootType root_kind() {
  const u32 c = r(7);
  switch (c) {
    case 0: return RootType::Constants;
    case 1: return RootType::Table;
    case 2: return static_cast<RootType>(0x103);
    case 3: return static_cast<RootType>(0x100);
    case 4: return static_cast<RootType>(0x105);
    case 5: return RootType::Descriptor;
    default: return RootType::Table;
  }
}

StageSI stage() {
  StageSI s;
  const u32 h = r(4);
  const std::string hash = std::format("h{}", h);
  s.walks_listed = r(4) == 0;
  s.heap_structures = r(5) == 0;
  const u32 uc = r(3);
  if (uc != 0) {
    const u32 param = r(16);
    const u32 dwords = 1 + r(8);
    s.user_data = std::pair<u32, u32>{param, dwords};
  }
  std::string text = std::format(" s{}.{}.{}.{}", hash, b(s.walks_listed), b(s.heap_structures),
                                 s.user_data ? std::format("{}/{}", s.user_data->first, s.user_data->second)
                                             : std::string("-"));
  if (s.user_data) {
    const u32 dwords = s.user_data->second;
    const u32 n = r(dwords + 1);
    text += "[";
    for (u32 i = 0; i < n; ++i) {
      gpu::UserData u;
      u.index = r(dwords);
      u.slot = static_cast<u8>(r(10));
      u.root = root_kind();
      u.dword = r(4);
      text += std::format("{}/{}/{:x}/{},", u.index, unsigned{u.slot}, static_cast<u32>(u.root), u.dword);
      s.t.host.user_data.push_back(u);
    }
    text += "]";
  }
  const u32 nc = r(3);
  const u32 ns = r(5);
  const u32 nu = r(4);
  text += " c";
  views(nc, false, s.root_cbvs, text);
  text += " t";
  views(ns, true, s.root_srvs, text);
  text += " u";
  uavs(nu, s.root_uavs, text);
  s.plan.lists = r(2) == 1;
  s.plan.memory = r(3) == 0;
  s.plan.structures = r(3) == 0;
  const u32 bits = r(0x400);
  s.plan.biased[0] = bits;
  for (auto& su : s.plan.structure_user) {
    const u32 c = r(3);
    if (c != 0) {
      const u8 slot = static_cast<u8>(r(10));
      const u32 dword = r(4);
      su = std::pair<u8, u32>{slot, dword};
    }
  }
  const u32 nt = r(3);
  s.t.stores = r(2) == 1;
  s.t.stores_by_address = r(2) == 1;
  s.plan.table_used.assign(nt, 0);
  text += std::format(" p{}{}{}.{:x}.{}.{}{}", b(s.plan.lists), b(s.plan.memory), b(s.plan.structures), bits, nt,
                      b(s.t.stores), b(s.t.stores_by_address));
  for (const auto& su : s.plan.structure_user)
    text += su ? std::format(".{}/{}", unsigned{su->first}, su->second) : std::string(".-");
  say("{}", text);
  s.shader = std::make_shared<ShaderSI>(ShaderSI{hash});
  return s;
}

PSI pipeline(u32 i) {
  PSI p;
  const bool compute = r(2) == 1;
  const u32 pso = r(3);
  const u32 root = r(3);
  u32 ns = 1;
  if (!compute) ns = 1 + r(2);
  say(" P{}.{}.{}.{}.{}", i, b(compute), pso, root, ns);
  for (u32 k = 0; k < ns; ++k) p.stages.push_back(stage());
  p.pso = 0x200 + pso;
  p.root = 0x300 + root;
  p.name = std::format("n{}.{}", i, compute ? "true" : "false");
  return p;
}

std::vector<dr::Root> roots(std::string& text) {
  const u32 n = r(10);
  std::vector<dr::Root> v;
  for (u32 i = 0; i < n; ++i) {
    const u32 c = r(5);
    if (c == 0) {
      v.emplace_back(std::monostate{});
      text += "n,";
    } else if (c == 1) {
      const u32 h = r(0x100);
      v.emplace_back(dr::RootTable{0x3000 + u64{h} * 4});
      text += "t,";
    } else if (c == 2) {
      v.emplace_back(dr::RootConstants{{1, 2}});
      text += "k,";
    } else {
      const u32 a = r(0x1000);
      const u32 sc = r(3);
      u64 size = 0;
      if (sc != 0) size = r(0x400);
      const u64 address = 0x1000'0000 + u64{a} * 16;
      v.emplace_back(dr::RootView{address, size});
      text += std::format("v{:x}/{:x},", address, size);
    }
  }
  return v;
}

std::string pairs(const std::vector<std::pair<u8, u32>>& v) {
  std::string s;
  for (const auto& [a, c] : v) s += std::format("{}/{:x},", unsigned{a}, c);
  return s;
}

void one_case() {
  const u32 np = 1 + r(3);
  std::vector<PSI> ps;
  for (u32 i = 0; i < np; ++i) ps.push_back(pipeline(i));
  const u32 h0 = r(3);
  const u32 h1 = r(3);
  const u32 g0 = r(3);
  const u32 g1 = r(3);
  const u32 r0 = r(4);
  const u32 r1 = r(4);
  const u32 hp = r(4);
  const u32 tk = r(0x10000);
  std::string text = " G[";
  StateSI st;
  st.graphics = roots(text);
  text += "] C[";
  st.compute = roots(text);
  text += "]";
  say(" S{}.{}.{}.{}.{}.{}.{}.{:x}{}", h0, h1, g0, g1, r0, r1, hp, tk, text);
  st.heaps = {usize{h0}, usize{h1}};
  st.host_heaps = {usize{g0}, usize{g1}};
  st.host_roots = {usize{0x300} + r0, usize{0x300} + r1};
  st.host_pipeline = usize{0x200} + hp;
  st.targets_key = u64{tk} << 4;
  const dr::HostList* list = nullptr;
  const u32 calls = 1 + r(3);
  for (u32 c = 0; c < calls; ++c) {
    const u32 pi = r(np);
    const u32 hc = r(3);
    if (hc == 0) {
      const u32 a = r(3);
      const u32 bb = r(3);
      st.heaps = {usize{a}, usize{bb}};
    }
    const PSI& p = ps[pi];
    const bool cs = p.name.ends_with("true");
    say(" |B{}.{}.{}.{}", pi, b(cs), st.heaps[0], st.heaps[1]);
    AskSI a;
    const bool ok = dr::bind_by(a, st, list, p, cs);
    say("={} H{}.{} R{:x}.{:x} P{:x} m[{}] v[", b(ok), st.host_heaps[0], st.host_heaps[1], st.host_roots[0],
        st.host_roots[1], st.host_pipeline, pairs(st.scratch.made));
    for (const u32 v : st.scratch.values) say("{:x},", v);
    say("]");
  }
}

}  // namespace

int gpu_draw_bind_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-bind") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x8b61'd2e5};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
