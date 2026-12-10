// `refdiff gpu-shadow-copy <n>` (refdiff-rs gpu_shadow_copy.rs: shadow.rs's
// `Shadow`, a title buffer's host copy, as it stands, with stand-ins for
// host, the watch and the host list): a copy over title memory at the same
// address in both programs (a mirror, a window, mapped, in the card's
// memory, watched or not), then 8 to 24 operations: ranges declared written
// or closed, snapshots, the title's and the shaders' writes, compares and
// copy-backs, refreshes (plain, exact, by a list), merges under the title's
// writes, the card's dirty ranges and merges, the relay's merges, and the
// submissions' numbers. Each prints what it returned and what it asked of
// the stand-ins; the case ends with the pending ranges, the pages' askings,
// the card's ranges, the folds of title memory and the copy, and every
// counter after the copy's release.
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <span>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/gpu/shadow_copy.h"

using namespace larp;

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

constexpr usize kArenaAt = 0x200'0000'0000ull;
constexpr usize kArena = usize{4} << 20;
constexpr usize kPage = gpu::shadow::kPage;

std::string g_asked;
u64 g_moment = 1;
u64 g_now = 1;
bool g_watched = true;
bool g_ahead = false;
std::map<usize, u64> g_journal;

struct List {
  std::vector<u64> held;
};

bool in_arena(usize at, usize len) { return at >= kArenaAt && at + len <= kArenaAt + kArena; }

std::optional<gpu::shadow::Writes> pages(usize start, usize end) {
  gpu::shadow::Writes w;
  w.now = g_now;
  for (auto it = g_journal.lower_bound(start / kPage); it != g_journal.end() && it->first < (end + kPage - 1) / kPage;
       ++it)
    w.written.emplace_back(it->first, it->second);
  return w;
}

void install_hooks() {
  gpu::shadow::CopyHooks h;
  h.moment = [] { return g_moment; };
  h.note_used = [](std::atomic<u64>& used) {
    if (used.load(std::memory_order_relaxed) != g_moment) used.store(g_moment, std::memory_order_relaxed);
  };
  h.read_into = [](const u8* from, std::span<u8> into) {
    if (!in_arena(reinterpret_cast<usize>(from), into.size())) {
      g_asked += " ri-";
      return false;
    }
    std::memcpy(into.data(), from, into.size());
    return true;
  };
  h.copy_mapped = [](u8* to, const u8* from, usize n, bool) {
    g_asked += std::format(" cm{:x}", n);
    std::memcpy(to, from, n);
  };
  h.write_mapped = [](u8* to, const u8* from, usize n) {
    g_asked += std::format(" wm{:x}", n);
    std::memcpy(to, from, n);
  };
  h.shape = [](const gpu::shadow::HostRef&) { return std::pair<u64, u32>{0, 4}; };
  h.buffer_from = [](const gpu::shadow::HostRef& heap, u64 from, u64 bytes, u64) -> gpu::shadow::HostRef {
    g_asked += std::format(" ub{:x}+{:x}", from, bytes);
    return heap;
  };
  h.writes = [](usize from, usize to) -> std::optional<gpu::shadow::Writes> {
    g_asked += std::format(" ww{:x}-{:x}", from, to);
    if (!g_watched) return std::nullopt;
    auto got = pages(from, to);
    ++g_now;
    return got;
  };
  h.asked = [](usize from, usize to) -> std::optional<gpu::shadow::Writes> {
    g_asked += std::format(" wa{:x}-{:x}", from, to);
    if (!g_ahead) return std::nullopt;
    return pages(from, to);
  };
  h.opening = [](std::span<const gpu::shadow::Range> pieces) {
    for (const auto& [a, n] : pieces) g_asked += std::format(" op{:x}+{:x}", a, n);
  };
  h.our_write = [](usize start, usize len, void (*body)(void*), void* ctx) {
    g_asked += std::format(" ow{:x}+{:x}", start, len);
    body(ctx);
  };
  h.pieces_gpu_written = [](u64 address, u64 len) { g_asked += std::format(" pw{:x}+{:x}", address, len); };
  h.hold_copy = [](void* list, const gpu::shadow::ShadowRef& copy) {
    auto& held = static_cast<List*>(list)->held;
    const bool first = std::find(held.begin(), held.end(), copy->id) == held.end();
    if (first) held.push_back(copy->id);
    g_asked += std::format(" hold{}", first ? 1 : 0);
    return first;
  };
  h.note_open_use = [](void*, const gpu::bufobj::ObjectRef&) {
    g_asked += " open";
    return false;
  };
  h.defer_refresh = [](void*, const gpu::shadow::ShadowRef&, usize address, usize len, u32 ask) {
    g_asked += std::format(" dr{:x}+{:x}:{}", address, len, ask);
  };
  h.defer_exact = [](void*, const gpu::shadow::ShadowRef&, usize address, usize len, u32 ask) {
    g_asked += std::format(" de{:x}+{:x}:{}", address, len, ask);
  };
  h.defer_gpu_write = [](void*, const gpu::shadow::ShadowRef&, usize address, usize len) {
    g_asked += std::format(" dw{:x}+{:x}", address, len);
  };
  h.note_readback = [](void*, const gpu::shadow::ShadowRef&, usize address, usize len) {
    g_asked += std::format(" rb{:x}+{:x}", address, len);
  };
  gpu::shadow::set_copy_hooks(h);
}

void fill(u8* at, usize n, u64 x) {
  for (usize i = 0; i < n; ++i) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    at[i] = static_cast<u8>(x >> 56);
  }
}

u32 fold(std::span<const u8> bytes) {
  u32 h = 0x811c'9dc5u;
  for (const u8 b : bytes) h = (h ^ b) * 0x0100'0193u;
  return h;
}

void ranges_text(std::string& out, std::span<const gpu::shadow::Range> ranges, usize base) {
  out += std::format("{}", ranges.size());
  for (const auto& [a, b] : ranges) out += std::format(",{:x}-{:x}", a - base, b - base);
}

std::string took() { return std::exchange(g_asked, std::string()); }

template <usize N>
void counters_text(std::string& out, const std::array<std::atomic<u64>, N>& a) {
  out.push_back(' ');
  for (usize i = 0; i < N; ++i) out += std::format("{}{}", i > 0 ? "," : "", a[i].load(std::memory_order_relaxed));
}

int gpu_shadow_copy_cases(u64 n) {
  namespace sh = gpu::shadow;
  void* got = VirtualAlloc(reinterpret_cast<void*>(kArenaAt), kArena, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (reinterpret_cast<usize>(got) != kArenaAt) {
    std::fprintf(stderr, "the arena's address is taken\n");
    return 1;
  }
  install_hooks();
  const usize base = kArenaAt;
  Mix m{0x5c0b'c0b1};
  u64 prepared = 0;
  u64 ids = 0;
  auto& c = sh::counters();
  for (u64 kase = 0; kase < n; ++kase) {
    const usize page_k = m.below(4);
    const usize sub = usize{m.below(64)} * 16;
    const usize start = base + page_k * kPage + sub;
    const usize halves = m.below(4);
    const usize more = m.below(0x8000);
    const usize len = 1 + halves * (kPage / 2) + more;
    const u64 seed = m.next();
    fill(reinterpret_cast<u8*>(start), len, seed);
    const u32 flags = m.below(16);
    const bool watched = m.below(4) != 0;
    const bool ahead = m.below(4) == 0;
    g_watched = watched;
    g_ahead = ahead;
    g_journal.clear();
    (void)took();
    std::vector<u8> data(len, 0);
    ++ids;
    sh::ShadowRef copy = sh::Shadow::make(std::make_shared<u64>(ids), data.data(), 0x1'0000'0000ull, start, len);
    copy->window = (flags & 1) != 0;
    copy->mapped = (flags & 2) != 0;
    if ((flags & 4) != 0 && !copy->mapped) {
      const u64 size = (u64{len} + kPage - 1) / kPage * kPage;
      copy->card = std::make_unique<sh::Card>();
      copy->card->staging = std::make_shared<u64>(ids << 8);
      copy->card->size = size;
      c.card_bytes[0].fetch_add(size, std::memory_order_relaxed);
    }
    if ((flags & 8) != 0) copy->watched.store(sh::kNotWatched, std::memory_order_relaxed);
    if (copy->mapped) c.mapped[0].fetch_add(len, std::memory_order_relaxed);
    if (!copy->card && !copy->window && !copy->mapped && (u64{len} + 0xffff) / 0x10000 * 0x10000 < sh::kCardLeast)
      c.small[0].fetch_add(1, std::memory_order_relaxed);
    if (copy->card) sh::card_joined(copy);
    List list;
    std::vector<sh::Range> declared;
    // The ranges declared written: the snapshot holds their bytes once taken (only those are compared).
    std::vector<sh::Range> snapped;
    std::string out = std::format("{} {:x}+{:x} f{} w{} a{}:", kase, start - base, len, flags, watched ? 1 : 0, ahead ? 1 : 0);
    const u32 ops = 8 + m.below(17);
    for (u32 i = 0; i < ops; ++i) {
      const u32 op = m.below(14);
      const usize off = m.below(static_cast<u32>(len));
      const usize room = std::min<usize>(len - off, 0x30000);
      const usize k = 1 + usize{m.below(static_cast<u32>(room))};
      const usize a = start + off;
      switch (op) {
        case 0:
          copy->writing(a, k);
          declared.emplace_back(a, a + k);
          snapped.emplace_back(a, a + k);
          out += " w";
          break;
        case 1:
          copy->closing(a, k);
          declared.emplace_back(a, a + k);
          out += " c";
          break;
        case 2:
          sh::take_snapshots();
          out += " t";
          break;
        case 3:
        case 4: {
          const u32 runs = 1 + m.below(6);
          const u64 now = g_now;
          for (u32 r = 0; r < runs; ++r) {
            const usize o = m.below(static_cast<u32>(len));
            const usize cn = 1 + usize{m.below(256)};
            const u8 v = static_cast<u8>(m.below(256));
            const usize cc = std::min(cn, len - o);
            if (op == 3) {
              std::memset(reinterpret_cast<u8*>(start + o), v, cc);
              for (usize p = (start + o) / kPage; p <= (start + o + cc - 1) / kPage; ++p) g_journal[p] = now;
            } else {
              std::memset(copy->data + o, v, cc);
            }
          }
          out += op == 3 ? " T" : " S";
          break;
        }
        case 5: {
          sh::take_snapshots();
          if (snapped.empty()) {
            out += " B-";
            break;
          }
          const usize j = m.below(static_cast<u32>(snapped.size()));
          const auto [sa, se] = snapped[j];
          const sh::Scan scan{copy, sa, se};
          auto found = sh::find_all(std::span<const sh::Scan>(&scan, 1));
          out += " B";
          ranges_text(out, found[0], 0);
          const usize b = copy->copy_back_with(sa, se - sa, found[0]);
          out += std::format("={:x}", b);
          break;
        }
        case 6:
          out += std::format(" U{:x}", copy->update(a, k));
          break;
        case 7: {
          const u32 count = 1 + m.below(3);
          std::vector<sh::Range> ranges;
          for (u32 r = 0; r < count; ++r) {
            const usize o = m.below(static_cast<u32>(len));
            const usize cn = 1 + usize{m.below(static_cast<u32>(len - o))};
            ranges.emplace_back(start + o, cn);
          }
          const auto [x, y, z] = copy->take_exact(ranges);
          out += std::format(" X{}:{:x}:{:x}", x, y, z);
          break;
        }
        case 8:
          if (!declared.empty()) {
            const usize j = m.below(static_cast<u32>(declared.size()));
            const sh::Range r = declared[j];
            copy->copy_back_done(std::span<const sh::Range>(&r, 1));
          }
          out += " D";
          break;
        case 9: {
          sh::take_snapshots();
          usize left = m.below(4);
          const bool settle = copy->merge_under_writes(a, k, left);
          out += std::format(" M{}{}", settle ? 1 : 0, left);
          break;
        }
        case 10: {
          const auto w = copy->stale_why(a, k);
          out += w ? std::format(" Y{:x}", *w) : std::string(" Y-");
          out += std::format("{}", copy->writes_pending() ? 1 : 0);
          break;
        }
        case 11: {
          const u32 which = m.below(5);
          const u32 ask = m.below(9);
          switch (which) {
            case 0: sh::Shadow::used_by(copy, &list, a, k, ask); break;
            case 1: sh::Shadow::refresh(copy, &list, a, k, ask); break;
            case 2: out += std::format(" o{}", sh::Shadow::owned_use(copy, &list, a, k, ask) ? 1 : 0); break;
            case 3: sh::Shadow::refresh_exact(copy, &list, a, k, ask); break;
            default: sh::Shadow::gpu_writes(copy, &list, a, k); break;
          }
          out += std::format(" L{}", which);
          break;
        }
        case 12:
          if (copy->card) {
            const u32 sub2 = m.below(3);
            if (sub2 == 0) {
              copy->card_changed(off, off + k);
            } else if (sub2 == 1) {
              const u64 sent_as = u64{m.below(4)} + prepared;
              for (const auto& [cc, ranges] : sh::card_dirty(sent_as)) {
                out += std::format(" cd{}:", cc->id - copy->id);
                ranges_text(out, ranges, 0);
              }
            } else {
              const usize g = std::min<usize>(k, 4096);
              std::vector<u8> gpu_bytes(copy->data + off, copy->data + off + g);
              const u32 changes = m.below(4);
              for (u32 r = 0; r < changes; ++r) {
                const usize at = m.below(static_cast<u32>(g));
                const u8 v = static_cast<u8>(m.below(256));
                gpu_bytes[at] = v;
              }
              std::vector<u8> title;
              const usize b = copy->card_merge(off, gpu_bytes, title);
              out += std::format(" cm{:x}:{:x}", b, fold(title));
            }
            out += std::format(" C{}", sub2);
          } else {
            const u32 sub2 = m.below(2);
            if (sub2 == 0) {
              copy->relay_compared(a, k);
            } else {
              sh::take_snapshots();
              if (snapped.empty()) {
                out += " rm-";
              } else {
                const usize j = m.below(static_cast<u32>(snapped.size()));
                const auto [sa, se] = snapped[j];
                std::vector<u8> now, title;
                out += std::format(" rm{:x}", copy->relay_merge(sa - start, std::min(se - sa, kPage), now, title));
              }
            }
            out += std::format(" R{}", sub2);
          }
          break;
        default:
          ++g_moment;
          prepared += m.below(3);
          sh::preparing(prepared);
          if (m.below(2) == 0) sh::relay_fetched(prepared);
          out += " P";
          break;
      }
      out += took();
    }
    sh::take_snapshots();
    out += took();
    out += " | p";
    {
      std::lock_guard guard(copy->pending_lock);
      ranges_text(out, copy->pending.list(), start);
    }
    {
      std::lock_guard guard(copy->copied_lock);
      out += " cp[";
      for (usize i = 0; i < copy->copied.size(); ++i) out += std::format("{}{}", i > 0 ? ", " : "", copy->copied[i]);
      out += "]";
    }
    if (copy->card) {
      out += " cd";
      {
        std::lock_guard guard(copy->card->dirty_lock);
        ranges_text(out, copy->card->dirty, 0);
      }
      std::lock_guard guard(copy->card->sent_lock);
      out += " cs[";
      for (usize i = 0; i < copy->card->sent.size(); ++i) {
        const auto& [x, y, z] = copy->card->sent[i];
        out += std::format("{}({}, {}, {})", i > 0 ? ", " : "", x, y, z);
      }
      out += "]";
    }
    out += std::format(" h{:x} {:x}", fold(std::span<const u8>(reinterpret_cast<const u8*>(start), len)), fold(data));
    copy.reset();
    out += " |";
    counters_text(out, c.live);
    counters_text(out, c.owned_live);
    counters_text(out, c.taken_live);
    counters_text(out, c.uploaded_live);
    counters_text(out, c.small);
    counters_text(out, c.merge_settles);
    counters_text(out, c.mapped);
    counters_text(out, c.mapped_read);
    counters_text(out, c.race);
    counters_text(out, c.back_class);
    counters_text(out, c.merged);
    counters_text(out, c.card_bytes);
    counters_text(out, c.card_stats);
    std::printf("%s\n", out.c_str());
  }
  return 0;
}

}  // namespace

// The modes of this file; -1 where `argv[1]` is none of them.
int gpu_copy_run(int argc, char** argv) {
  if (argc >= 3 && std::strcmp(argv[1], "gpu-shadow-copy") == 0)
    return gpu_shadow_copy_cases(std::strtoull(argv[2], nullptr, 10));
  return -1;
}
