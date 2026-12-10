// refdiff gpu-draw-roots <n>: draw.rs's root views made at a bind and its
// host command signatures (gpu/draw_roots.h, gpu-draw-8a) against the Rust's
// lines (refdiff-rs src/gpu_draw_roots.rs: State::root_uav, State::root_srv,
// host_signature, host_signature_made verbatim; the signatures' caches MINE
// and MADE at the module so each case starts afresh). Both sides run the
// same stand-ins, each saying what it is asked: the heap " hp", its host
// " ho", dynamic " dy", find_in_list " fl", the copy's host_shape " hs", its
// buffer's GPU address " va", raw_uav_at " ru", null_raw_uav_at " nu", the
// copy's refresh " rf" and gpu_writes " gw", gpu_handle " gh", the list's
// root argument " S", in_null_page " np", in_upload_block " ib",
// upload_view " uv", the memo " mf", refresh_root_srv " rr", host::host()
// " hh", CreateCommandSignature " cs", and the once lines " once<…>". Their
// answers are the case's world, drawn before each call.
// A case: 1-4 copies of title memory, three addresses, then 1-8 calls of
// root_uav, root_srv or host_signature (some "on another thread": its own
// signatures emptied first) on one state. After each its answer; after the
// case the dynamic slots taken, the root UAV slots (sorted), the signatures
// made and the thread's own. Never two draws in one expression.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/gpu/draw.h"
#include "larp/gpu/draw_roots.h"

using namespace larp;
namespace dr = larp::gpu::draw;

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

std::string g_said;
template <class... T>
void say(std::format_string<T...> f, T&&... args) {
  g_said += std::format(f, std::forward<T>(args)...);
}

// A title buffer's host copy: its number, the title range it copies, its
// host addresses (the copy's start, its buffer's), its buffer's flags.
struct Copy {
  u64 n = 0;
  u64 start = 0;
  u64 len = 0;
  u64 gpu_base = 0;
  i32 flags = 0;
  u64 va = 0;
};
using CopyRef = std::shared_ptr<Copy>;

struct World {
  std::vector<CopyRef> copies;
  std::optional<usize> find;
  std::optional<usize> memo;
  bool has_host = false;
  std::optional<u32> dynamic;
  bool np = false;
  bool ib = false;
  std::optional<std::pair<u64, u64>> uv;
  bool host = false;
  u32 cs = 0;
  u64 next_sig = 0;
} g_w;

struct HeapS {
  usize n = 0;
};
struct HostS {
  usize n = 0;
};
const std::array<HeapS, 4> g_heaps{HeapS{0}, HeapS{1}, HeapS{2}, HeapS{3}};
const std::array<HostS, 4> g_hosts{HostS{0}, HostS{1}, HostS{2}, HostS{3}};

struct Asks {
  using Copy = CopyRef;
  const void* list = nullptr;

  static CopyRef find_in_list(u64 a) {
    say(" fl{:x}.1", a);
    return g_w.find ? g_w.copies[*g_w.find] : CopyRef{};
  }
  static u32 host_flags(const CopyRef& s) {
    say(" hs{}", s->n);
    return static_cast<u32>(s->flags);
  }
  static void warn_unwritable() { say(" once<root UAV: of a buffer whose host copy shaders cannot write>"); }
  static void warn_no_heap() { say(" once<draw: dropped, a root UAV without a bound view heap>"); }
  static void warn_not_16(u64 address) { say(" once<root SRV: not on 16 bytes, it reads zeros|{:#x}>", address); }
  static const HeapS* heap(usize h) {
    say(" hp{}", h);
    return &g_heaps[h];
  }
  static const HostS* host(const HeapS* h) {
    say(" ho{}", h->n);
    return g_w.has_host ? &g_hosts[h->n] : nullptr;
  }
  static usize heap_key(const HeapS* h) { return reinterpret_cast<usize>(h); }
  static std::optional<u32> dynamic(const HostS& h, u32 n) {
    say(" dy{}.{}", h.n, n);
    return g_w.dynamic;
  }
  static u64 left(const CopyRef& s, u64 a) { return s->start + s->len > a ? s->start + s->len - a : 0; }
  static u64 gpu(const CopyRef& s, u64 a) { return s->gpu_base + (a - s->start); }
  static u64 buffer_gpu(const CopyRef& s) {
    say(" va{}", s->n);
    return s->va;
  }
  static void raw_uav_at(const HostS& h, u32 index, const CopyRef& s, u64 offset, u64 len) {
    say(" ru{}.{}.{}.{:x}.{:x}", h.n, index, s->n, offset, len);
  }
  static void null_raw_uav_at(const HostS& h, u32 index) { say(" nu{}.{}", h.n, index); }
  static void refresh(const CopyRef& s, u64 a, u64 len) { say(" rf{}.{:x}.{:x}", s->n, a, len); }
  static void gpu_writes(const CopyRef& s, u64 a, u64 len) { say(" gw{}.{:x}.{:x}", s->n, a, len); }
  static u64 gpu_handle(const HostS& h, u32 index) {
    say(" gh{}.{}", h.n, index);
    return 0x5000'0000 + u64{h.n} * 0x10'0000 + u64{index} * 32;
  }
  static bool in_null_page(u64 a) {
    say(" np{:x}", a);
    return g_w.np;
  }
  static void refresh_root_srv(const CopyRef& s, u64 a, u64 size, u64 len) {
    say(" rr{}.{:x}.{:x}.{:x}", s->n, a, size, len);
  }
  static bool host_present() {
    say(" hh");
    return g_w.host;
  }
  static dr::SignatureMade<u64> create_signature(u32 kind, u32 stride) {
    say(" cs{}.{}.1.0", kind, stride);
    dr::SignatureMade<u64> out;
    if (g_w.cs == 0) {
      out.error = std::format("E{:08X}", 0x8007'0057u);
    } else if (g_w.cs != 1) {
      g_w.next_sig += 1;
      out.sig = g_w.next_sig;
    }
    return out;
  }
  static void warn_refused(const std::string& e, u32 kind, u32 stride) {
    say(" once<host command signature: refused|{}|{}|{}>", e, kind, stride);
  }
};

struct SentS {
  void set(const void*, bool compute, u32 param, dr::Arg kind, u64 value) {
    say(" S{}.{}.{}.{:x}", compute ? 1 : 0, param, static_cast<u32>(kind), value);
  }
};
struct MemoS {
  CopyRef find(u64 a, u64 len, dr::Asker) {
    say(" mf{:x}.{}", a, len);
    return g_w.memo ? g_w.copies[*g_w.memo] : CopyRef{};
  }
};
struct St {
  std::array<usize, 2> heaps{};
  std::unordered_map<dr::RootUavKey, std::pair<u32, CopyRef>, dr::RootUavHash> root_uav_slots;
  std::vector<std::tuple<usize, u32, u32>> dynamic;
  SentS sent;
  MemoS memo;
  bool in_upload_block(u64 a) const {
    say(" ib{:x}", a);
    return g_w.ib;
  }
  std::optional<std::tuple<int, u64, u64, u64>> upload_view(const void*, u64 a) {
    say(" uv{:x}", a);
    if (!g_w.uv) return std::nullopt;
    return std::tuple<int, u64, u64, u64>{0, g_w.uv->first, g_w.uv->second, 64};
  }
};

dr::SignatureList<u64> g_mine;
dr::SignaturesMade<u64> g_made;

std::string opt(std::optional<u64> v) { return v ? std::format("{:x}", *v) : std::string("-"); }
usize heap_n(usize key) {
  for (usize n = 0; n < 4; ++n)
    if (reinterpret_cast<usize>(&g_heaps[n]) == key) return n;
  return 9;
}
std::string sigs(const dr::SignatureList<u64>& v) {
  std::string s;
  for (const auto& [k, g] : v) s += std::format("{}.{}={},", k.first, k.second, g);
  return s;
}

void one_case(Mix& m) {
  g_mine.clear();
  g_made.made.clear();
  const u32 ncopies = 1 + m.below(4);
  std::vector<CopyRef> copies;
  for (u32 i = 0; i < ncopies; ++i) {
    const u32 back = m.below(4);
    const u64 start = 0x1000'0000 - u64{back} * 0x1000;
    const u32 len = 1 + m.below(0x14000);
    const u32 g16 = m.below(4);
    const u32 gc = m.below(2);
    const u32 glo = gc == 0 ? m.below(16) : 0;
    const u64 gpu_base = 0x2'0000'0000 + u64{i + 1} * 0x100'0000 + u64{g16} * 16 + u64{glo};
    const u32 v16 = m.below(4);
    const u32 vc = m.below(3);
    const u32 vlo = vc == 0 ? m.below(16) : 0;
    const u64 va = gpu_base - u64{v16} * 16 - u64{vlo};
    const u32 fc = m.below(4);
    const i32 flags = fc == 0 ? 0x2 : 0x5;
    say(" c{}:{:x}.{:x}.{:x}.{:x}.{}", i + 1, start, len, gpu_base, va, flags);
    copies.push_back(std::make_shared<Copy>(Copy{u64{i} + 1, start, len, gpu_base, flags, va}));
  }
  g_w.copies = std::move(copies);
  g_w.next_sig = 0;
  std::array<u64, 3> pool{};
  for (u64& p : pool) {
    const u32 hi = m.below(0x1600);
    const u32 lc = m.below(3);
    const u32 lo = lc == 0 ? m.below(16) : 0;
    p = 0x1000'0000 + u64{hi} * 16 + u64{lo};
  }
  say(" p{:x}.{:x}.{:x}", pool[0], pool[1], pool[2]);
  const u32 h1 = m.below(4);
  St st;
  st.heaps = {0, h1};
  Asks a;
  u32 next_dyn = 0;
  const u32 calls = 1 + m.below(8);
  for (u32 c = 0; c < calls; ++c) {
    const u32 fc = m.below(4);
    const u32 fi = m.below(ncopies);
    const u32 mc = m.below(4);
    const u32 mi = m.below(ncopies);
    const u32 hh = m.below(8);
    const u32 dc = m.below(8);
    const u32 np = m.below(10);
    const u32 ib = m.below(3);
    const u32 uc = m.below(5);
    const u32 uo = m.below(0x1000);
    const u32 ug = m.below(0x10000);
    const u32 ho = m.below(8);
    const u32 cs = m.below(6);
    std::optional<u32> dynamic;
    if (dc != 0) {
      next_dyn += 1;
      dynamic = next_dyn;
    }
    g_w.find = fc != 0 ? std::optional<usize>(fi) : std::nullopt;
    g_w.memo = mc != 0 ? std::optional<usize>(mi) : std::nullopt;
    g_w.has_host = hh != 0;
    g_w.dynamic = dynamic;
    g_w.np = np == 0;
    g_w.ib = ib == 0;
    g_w.uv = uc != 0 ? std::optional<std::pair<u64, u64>>({u64{uo}, 0x3'0000'0000 + u64{ug} * 4}) : std::nullopt;
    g_w.host = ho != 0;
    g_w.cs = cs;
    const u32 kind = m.below(10);
    if (kind < 5) {
      const u32 h0 = m.below(4);
      const u32 ac = m.below(5);
      const u32 ai = m.below(3);
      const std::optional<u64> address = ac != 0 ? std::optional<u64>(pool[ai]) : std::nullopt;
      const u32 param = m.below(8);
      const bool compute = m.below(2) == 1;
      const bool writes = m.below(2) == 1;
      st.heaps[0] = h0;
      say(" |U{}.{}.{}.{}.{}", h0, opt(address), param, compute ? 1 : 0, writes ? 1 : 0);
      const bool r = dr::root_uav_by(a, st, address, param, compute, writes);
      say("={}", r ? 1 : 0);
    } else if (kind < 8) {
      const u32 ac = m.below(6);
      const u32 ai = m.below(3);
      const u32 low = m.below(0x100);
      const u64 address = ac == 0 ? u64{low} : pool[ai];
      const u32 sc = m.below(3);
      const u32 sz = m.below(0x2000);
      const u64 size = sc == 0 ? 0 : u64{sz};
      const bool biased = m.below(2) == 1;
      say(" |V{:x}.{:x}.{}", address, size, biased ? 1 : 0);
      const std::optional<u64> r = dr::root_srv_by(a, st, address, size, biased);
      say("={}", opt(r));
    } else {
      constexpr std::array<std::pair<u32, u32>, 4> kCombos{{{1, 16}, {2, 20}, {3, 12}, {1, 32}}};
      const u32 ci = m.below(4);
      const u32 t = m.below(3);
      if (t == 0) g_mine.clear();
      const auto [k, s] = kCombos[ci];
      say(" |G{}.{}.{}", k, s, t == 0 ? 1 : 0);
      const std::optional<u64> r = dr::host_signature_by(a, k, s, g_mine, g_made);
      say("={}", opt(r));
    }
  }
  std::string s = " D[";
  for (const auto& [h, i, n] : st.dynamic) s += std::format("{}.{}.{},", heap_n(h), i, n);
  s += "] R[";
  std::vector<std::pair<std::tuple<usize, u64, u64>, std::string>> slots;
  for (const auto& [k, v] : st.root_uav_slots)
    slots.emplace_back(std::tuple<usize, u64, u64>{heap_n(k.heap), k.address, k.len},
                       std::format("{}/{}", v.first, v.second ? std::to_string(v.second->n) : std::string("-")));
  std::sort(slots.begin(), slots.end());
  for (const auto& [k, v] : slots) s += std::format("{}.{:x}.{}={},", std::get<0>(k), std::get<1>(k), std::get<2>(k), v);
  s += "] M[";
  s += sigs(g_made.made);
  s += "] T[";
  s += sigs(g_mine);
  s += "]";
  g_said += s;
}

}  // namespace

int gpu_draw_roots_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-draw-roots") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  Mix m{0x8a52'c0d7};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case(m);
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  return 0;
}
