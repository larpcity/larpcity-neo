// larp-gpu watch.rs: the journal of the write-watched title memory, the
// guards of view memory, our writes into title memory and the reads in place
// kept apart from changes of mapping (see watch.h).
#include "larp/gpu/watch.h"

#include <windows.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <format>
#include <shared_mutex>
#include <tuple>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/finals.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::watch {
namespace {

using Clock = std::chrono::steady_clock;
constexpr std::string_view kModule = "larp_gpu::watch";
// Guarded blocks of view memory.
constexpr usize kBlock = kPage;

WatchHooks g_hooks;

struct Journal {
  // Numbers the askings; 0 is "never".
  u64 asked = 0;
  // Page number -> the asking that last found it written.
  std::map<usize, u64> written;
  // Room for the kernel's answer.
  std::vector<ULONG_PTR> found;
  // Page ranges asked ahead for a submission's refreshes and the asking that
  // did: writes answers for a range inside one from the journal.
  detail::Runs ahead;
  u64 ahead_asked = 0;
  // The ahead asking stands for a whole submission (ask_once): no other ahead
  // asking is made, and `ahead` stays, until ask_once_end.
  bool kept = false;
};

std::shared_mutex g_journal_lock;
Journal g_journal;
// Mirrors Journal::kept so callers skip redundant work without the lock.
std::atomic<bool> g_kept{false};
std::array<std::atomic<u64>, 4> g_lock_waits{};

std::mutex g_guards_lock;
detail::Guards g_guards;
std::atomic<bool> g_handler_installed{false};
std::array<std::atomic<u64>, 3> g_aliases{};

// A lock taken, its wait counted (`which`: 0 the guards, 1 the journal) when
// it is not free at once.
template <typename Lock, typename M>
Lock counted(M& m, usize which) {
  Lock l(m, std::try_to_lock);
  if (l.owns_lock()) return l;
  const auto started = Clock::now();
  l.lock();
  const u64 us =
      static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - started).count());
  g_lock_waits[which].fetch_add(us, std::memory_order_relaxed);
  if (us >= 100) g_lock_waits[2 + which].fetch_add(1, std::memory_order_relaxed);
  return l;
}

std::shared_lock<std::shared_mutex> journal_read() {
  return counted<std::shared_lock<std::shared_mutex>>(g_journal_lock, 1);
}
std::unique_lock<std::shared_mutex> journal_write() {
  return counted<std::unique_lock<std::shared_mutex>>(g_journal_lock, 1);
}
std::unique_lock<std::mutex> guards() { return counted<std::unique_lock<std::mutex>>(g_guards_lock, 0); }

bool on_wine() {
  if (g_hooks.on_wine != nullptr) return g_hooks.on_wine();
  const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
  return ntdll != nullptr && GetProcAddress(ntdll, "wine_get_version") != nullptr;
}

// How long a block the title writes again soon after it was guarded is left
// open (LARP_GUARD_HOT=<ms>; 20 under Wine unless set, off elsewhere).
std::optional<std::chrono::nanoseconds> hot() {
  static const std::optional<std::chrono::nanoseconds> keep = [] {
    const DWORD n = GetEnvironmentVariableA("LARP_GUARD_HOT", nullptr, 0);
    std::optional<std::string> value;
    if (n > 0) {
      std::string v(n, '\0');
      v.resize(GetEnvironmentVariableA("LARP_GUARD_HOT", v.data(), n));
      value = std::move(v);
    }
    const auto k = detail::parse_hot(value, on_wine());
    log_text(Level::Info, kModule,
             std::format("guards: hot blocks rest unguarded ms={}",
                         k ? static_cast<f64>(k->count()) / 1e6 : 0.0));
    return k;
  }();
  return keep;
}

// Whether block `block` is known view memory: memory found to be a view stays
// known as one until the runtime changes its mapping.
bool known_view(const detail::Guards& g, usize block) {
  return g.views.contains(block) || g.protected_.contains(block) || g.absent.contains(block);
}
bool known_view_now(usize block) {
  const auto held = guards();
  return known_view(g_guards, block);
}

// ---- the kernel's write watch ----

std::vector<std::pair<usize, u64>> range(const Journal& j, usize first, usize last) {
  std::vector<std::pair<usize, u64>> out;
  for (auto it = j.written.lower_bound(first); it != j.written.end() && it->first < last; ++it)
    out.emplace_back(it->first, it->second);
  return out;
}

// GetWriteWatch with the reset over pages [first, last): the count of
// addresses written into `j.found`, none if the range is not write-watched
// memory of one reservation.
std::optional<usize> get_write_watch(Journal& j, usize first, usize last) {
  constexpr DWORD kWriteWatchFlagReset = 1;
  ULONG_PTR count = (last - first) * kPage / kKernelPage;
  if (j.found.size() < count) j.found.resize(count);
  DWORD granularity = 0;
  const UINT failed = GetWriteWatch(kWriteWatchFlagReset, reinterpret_cast<void*>(first * kPage),
                                    (last - first) * kPage, reinterpret_cast<void**>(j.found.data()), &count,
                                    &granularity);
  if (failed != 0) return std::nullopt;
  return static_cast<usize>(count);
}

// Notes the kernel's answer under asking `now`.
void note(Journal& j, usize count, u64 now) {
  usize last_page = ~usize{0};
  for (usize i = 0; i < count; ++i) {
    const usize page = static_cast<usize>(j.found[i]) / kPage;
    if (page != last_page) {
      last_page = page;
      j.written[page] = now;
    }
  }
}

bool ask_kernel(Journal& j, usize first, usize last) {
  const auto count = get_write_watch(j, first, last);
  if (!count) return false;
  note(j, *count, j.ahead_asked);
  return true;
}

// One kernel asking for `pieces` (page ranges in order); by halves if it
// fails. A piece alone is left to writes.
void ask_run(Journal& j, std::span<const std::pair<usize, usize>> pieces) {
  if (pieces.size() < 2) return;
  const usize first = pieces[0].first;
  usize last = first;
  for (const auto& p : pieces) last = std::max(last, p.second);
  if (ask_kernel(j, first, last)) {
    j.ahead.emplace_back(first, last);
    return;
  }
  const usize half = pieces.size() / 2;
  ask_run(j, pieces.first(half));
  ask_run(j, pieces.subspan(half));
}

// ---- the guards ----

MEMORY_BASIC_INFORMATION query(usize at, bool& ok) {
  MEMORY_BASIC_INFORMATION info{};
  ok = VirtualQuery(reinterpret_cast<const void*>(at), &info, sizeof info) != 0;
  return info;
}

bool set_blocks(usize from, usize to, DWORD protection) {
  DWORD old = 0;
  return VirtualProtect(reinterpret_cast<void*>(from * kBlock), (to - from) * kBlock, protection, &old) != 0;
}
bool set_block(usize block, DWORD protection) { return set_blocks(block, block + 1, protection); }

// The end (exclusive) of the whole uncommitted blocks starting at `block`.
usize uncommitted_end(usize block) {
  bool ok = false;
  const MEMORY_BASIC_INFORMATION info = query(block * kBlock, ok);
  if (ok && (info.State == MEM_RESERVE || info.State == MEM_FREE)) {
    const usize base = reinterpret_cast<usize>(info.BaseAddress);
    const usize end = base > ~usize{0} - info.RegionSize ? ~usize{0} : base + info.RegionSize;
    return end / kBlock;
  }
  return block;
}

// Makes the other addresses of the guarded blocks among [from, to) read-only
// too, so that a write through any of them faults and marks the block written.
void protect_aliases(detail::Guards& g, usize from, usize to) {
  if (g_hooks.aliases_of_block == nullptr) return;
  for (usize block = from; block < to; ++block) {
    if (!g.protected_.contains(block)) continue;
    const std::vector<usize> aliases = g_hooks.aliases_of_block(block * kBlock);
    if (aliases.size() >= kManyViews) {
      g_aliases[2].fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if (!aliases.empty() && !g.alias_of.contains(block)) g_aliases[0].fetch_add(1, std::memory_order_relaxed);
    for (const usize alias : aliases) {
      const usize a = alias / kBlock;
      // Read-only already: guarded itself, or an alias of another.
      const bool read_only = g.protected_.contains(a) || g.alias.contains(a);
      if (!read_only && !set_block(a, PAGE_READONLY)) continue;
      g.alias[a].insert(block);
      g.alias_of[block].insert(a);
    }
  }
}

// Forgets the alias links of guarded block `block`, giving write access back
// to aliases that guard nothing else; how many changed protection.
usize release_aliases(detail::Guards& g, usize block) {
  const auto of = g.alias_of.find(block);
  if (of == g.alias_of.end()) return 0;
  const std::set<usize> aliases = std::move(of->second);
  g.alias_of.erase(of);
  usize opened = 0;
  for (const usize a : aliases) {
    const auto shown = g.alias.find(a);
    if (shown == g.alias.end()) continue;
    shown->second.erase(block);
    if (shown->second.empty()) {
      g.alias.erase(shown);
      if (!g.protected_.contains(a)) opened += set_block(a, PAGE_READWRITE) ? 1 : 0;
    }
  }
  return opened;
}

// Makes blocks [from, to) read-only and notes them guarded and clean; block by
// block if they span views, leaving out any that fail and noting those not
// committed absent.
void protect(detail::Guards& g, usize from, usize to) {
  const std::optional<Clock::time_point> now =
      hot() ? std::optional<Clock::time_point>(Clock::now()) : std::nullopt;
  const auto mark = [&](usize a, usize b) {
    for (usize block = a; block < b; ++block) {
      g.protected_.insert(block);
      g.clean.insert(block);
      if (now) g.guarded_at[block] = *now;
    }
  };
  if (set_blocks(from, to, PAGE_READONLY)) {
    mark(from, to);
  } else {
    for (usize block = from; block < to; ++block) {
      if (set_block(block, PAGE_READONLY)) {
        mark(block, block + 1);
      } else if (block < uncommitted_end(block)) {
        g.absent.insert(block);
      }
    }
  }
  protect_aliases(g, from, to);
}

// Whether `block` rests unguarded now; a rest that ended is forgotten.
bool still_hot(detail::Guards& g, usize block) {
  const auto it = g.hot.find(block);
  if (it == g.hot.end()) return false;
  if (Clock::now() < it->second) return true;
  g.hot.erase(it);
  return false;
}

// A title write fault opened `block`: if it was guarded less than hot's time
// ago, it rests unguarded that long.
void faulted(detail::Guards& g, usize block) {
  const auto keep = hot();
  if (!keep) return;
  const auto at = g.guarded_at.find(block);
  if (at == g.guarded_at.end()) return;
  const auto now = Clock::now();
  if (now - at->second < *keep) g.hot[block] = now + *keep;
  g.guarded_at.erase(at);
}

// guard for memory known to be a view, the guards' lock held.
std::vector<usize> guard_view_locked(detail::Guards& g, usize first, usize last) {
  std::vector<usize> written;
  const detail::Runs dirty = detail::missing_runs(g.clean, first, last);
  // Nothing written, mapped or new since the range was last taken.
  if (dirty.empty()) return written;
  usize uncommitted_until = first;
  for (const auto& [d_start, d_end] : dirty) {
    std::optional<usize> run;
    for (usize block = d_start; block < d_end; ++block) {
      bool open = true;
      if (g.absent.contains(block)) {
        if (block >= uncommitted_until) uncommitted_until = uncommitted_end(block);
        open = block >= uncommitted_until;
        if (open) g.absent.erase(block);
      }
      if (open) {
        for (usize page = block * kBlock / kPage; page < (block + 1) * kBlock / kPage; ++page)
          written.push_back(page);
        if (g.protected_.contains(block)) {
          // Written through the runtime, still read-only.
          g.clean.insert(block);
          // A view of its bytes mapped since is guarded now.
          protect_aliases(g, block, block + 1);
        } else if (!g.hot.empty() && still_hot(g, block)) {
          // Resting unguarded: reported written above, not made read-only.
        } else {
          if (!run) run = block;
          continue;
        }
      }
      if (run) {
        protect(g, *run, block);
        run.reset();
      }
    }
    if (run) protect(g, *run, d_end);
  }
  return written;
}

bool writable(usize at) {
  bool ok = false;
  const MEMORY_BASIC_INFORMATION info = query(at, ok);
  return ok && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE;
}

bool accessible(usize at, bool write) {
  bool ok = false;
  const MEMORY_BASIC_INFORMATION info = query(at, ok);
  bool can = false;
  switch (info.Protect) {
    case PAGE_READWRITE:
    case PAGE_EXECUTE_READWRITE: can = true; break;
    case PAGE_READONLY:
    case PAGE_EXECUTE_READ: can = !write; break;
    default: break;
  }
  return ok && info.State == MEM_COMMIT && can;
}

// Gives write access back to `to_open`, one protection change per run of
// adjoining blocks.
void open_blocks(std::vector<usize> to_open) {
  if (to_open.empty()) return;
  std::ranges::sort(to_open);
  to_open.erase(std::unique(to_open.begin(), to_open.end()), to_open.end());
  usize i = 0;
  while (i < to_open.size()) {
    usize k = i + 1;
    while (k < to_open.size() && to_open[k] == to_open[k - 1] + 1) ++k;
    if (!set_blocks(to_open[i], to_open[k - 1] + 1, PAGE_READWRITE))
      for (usize b = i; b < k; ++b) set_block(to_open[b], PAGE_READWRITE);
    i = k;
  }
}

// Gives write access back to the guarded blocks of [start, end) and notes them
// written; true if any was guarded.
bool open(detail::Guards& g, usize start, usize end) {
  if (start >= end || (g.protected_.empty() && g.alias.empty())) return false;
  const usize first = start / kBlock, last = detail::page_up(end);
  if (first + 1 == last && g.alias.empty()) {
    if (g.protected_.erase(first) != 0) {
      g.clean.erase(first);
      set_block(first, PAGE_READWRITE);
      return true;
    }
    return false;
  }
  std::vector<usize> to_open;
  const bool opened = detail::open_into(g, start, end, to_open);
  open_blocks(std::move(to_open));
  return opened;
}

LONG CALLBACK on_write(EXCEPTION_POINTERS* info) {
  const EXCEPTION_RECORD& r = *info->ExceptionRecord;
  constexpr ULONG_PTR kWrite = 1;
  if (r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r.NumberParameters < 2 || r.ExceptionInformation[0] != kWrite)
    return EXCEPTION_CONTINUE_SEARCH;
  const usize at = static_cast<usize>(r.ExceptionInformation[1]);
  // Held across both checks: another thread may have opened the block since
  // this one faulted, and a copy may have guarded it again since.
  auto held = guards();
  if (open(g_guards, at, at + 1)) {
    faulted(g_guards, at / kBlock);
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  held.unlock();
  return writable(at) ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}

void install() {
  static std::once_flag once;
  // Never while holding the guards' lock (on_write takes it).
  std::call_once(once, [] {
    AddVectoredExceptionHandler(1, &on_write);
    g_handler_installed.store(true, std::memory_order_release);
  });
}

// For view memory: the pages of [start, end)'s blocks written since they were
// last guarded, guarding them again; none if the memory is not a view.
std::optional<std::vector<usize>> guard(usize start, usize end) {
  const usize first = start / kBlock, last = detail::page_up(end);
  auto g = guards();
  bool in_views = g_guards.views.contains(first);
  if (!in_views && !g_guards.protected_.contains(first) && !g_guards.absent.contains(first)) {
    g.unlock();
    if (!detail::is_view(start, end)) return std::nullopt;
    install();
    g.lock();
    in_views = g_guards.views.contains(first);
  } else if (!g_handler_installed.load(std::memory_order_acquire)) {
    g.unlock();
    install();
    g.lock();
    in_views = g_guards.views.contains(first);
  }
  if (!in_views)
    for (usize b = first; b < last; ++b) g_guards.views.insert(b);
  return guard_view_locked(g_guards, first, last);
}

// What has to come before a write of ours into title memory: what is final
// there stops being so, and its guarded blocks are opened.
void write_begins(usize at, usize len) {
  finals::written(at, len, false);
  const usize end = at > ~usize{0} - len ? ~usize{0} : at + len;
  const auto held = guards();
  open(g_guards, at, end);
}

// A write of ours is done: the consumers that take the bytes at their own pace
// are told (the textures of the title's events, uploaded again).
void write_told(usize at, usize len) { texevents::ours(at, len); }

// ---- reads in place and changes of mapping ----

struct Spans {
  u64 next = 0;
  // Reads under way: number, start, end.
  std::vector<std::tuple<u64, usize, usize>> reads;
  // Changes of mapping: number, start, end, and whether under way (false:
  // waiting for the reads that meet it).
  std::vector<std::tuple<u64, usize, usize, bool>> changes;
  usize waiting = 0;
};
std::mutex g_spans_lock;
Spans g_spans;
std::condition_variable g_spans_left;
std::array<std::atomic<u64>, 3> g_remaps{};
std::array<std::atomic<u64>, 12> g_view_calls{};
// The range any change of mapping has touched, for the gap handler.
std::atomic<usize> g_changed_lo{~usize{0}}, g_changed_hi{0};
thread_local u32 t_changing = 0;

bool meet(usize a, usize b, usize c, usize d) { return a < d && c < b; }

void spans_wait(std::unique_lock<std::mutex>& s) {
  ++g_spans.waiting;
  g_spans_left.wait(s);
  --g_spans.waiting;
}

void span_gone(u64 id, bool change) {
  const std::lock_guard s(g_spans_lock);
  if (change) {
    std::erase_if(g_spans.changes, [&](const auto& c) { return std::get<0>(c) == id; });
  } else {
    const auto it = std::ranges::find_if(g_spans.reads, [&](const auto& r) { return std::get<0>(r) == id; });
    if (it != g_spans.reads.end()) {
      *it = g_spans.reads.back();
      g_spans.reads.pop_back();
    }
  }
  if (g_spans.waiting > 0) g_spans_left.notify_all();
}

// A thread that faults on bytes whose mapping is being changed waits for the
// change; one that faults on bytes there again goes on.
LONG CALLBACK on_gap(EXCEPTION_POINTERS* info) {
  const EXCEPTION_RECORD& r = *info->ExceptionRecord;
  if (r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r.NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
  // (The thread that makes a change touches none of its bytes.)
  if (t_changing != 0) return EXCEPTION_CONTINUE_SEARCH;
  const ULONG_PTR what = r.ExceptionInformation[0];
  const usize at = static_cast<usize>(r.ExceptionInformation[1]);
  if ((what != 0 && what != 1) || at < g_changed_lo.load(std::memory_order_relaxed) ||
      at >= g_changed_hi.load(std::memory_order_relaxed))
    return EXCEPTION_CONTINUE_SEARCH;
  const auto held = [&] {
    return std::ranges::any_of(g_spans.changes,
                               [&](const auto& c) { return std::get<1>(c) <= at && at < std::get<2>(c); });
  };
  std::unique_lock s(g_spans_lock);
  if (held()) {
    while (held()) spans_wait(s);
    g_view_calls[6].fetch_add(1, std::memory_order_relaxed);
    return EXCEPTION_CONTINUE_EXECUTION;
  }
  // Looked at under the spans' lock: no change begins meanwhile.
  const bool again = accessible(at, what == 1);
  s.unlock();
  if (!again) return EXCEPTION_CONTINUE_SEARCH;
  g_view_calls[7].fetch_add(1, std::memory_order_relaxed);
  return EXCEPTION_CONTINUE_EXECUTION;
}

void install_gap() {
  static std::once_flag once;
  std::call_once(once, [] { AddVectoredExceptionHandler(1, &on_gap); });
}

// What the guards knew of [at, at + len) is forgotten: other bytes now, with
// their own protection.
void unguarded(usize at, usize len) {
  if (g_hooks.views_gone != nullptr) g_hooks.views_gone(at, len);
  if (len == 0) return;
  const usize end = at > ~usize{0} - len ? ~usize{0} : at + len;
  const usize first = at / kBlock, last = detail::page_up(end);
  const auto held = guards();
  detail::Guards& g = g_guards;
  const auto erase_range = [&](auto& set) {
    set.erase(set.lower_bound(first), set.lower_bound(last));
  };
  erase_range(g.absent);
  erase_range(g.views);
  erase_range(g.hot);
  erase_range(g.guarded_at);
  std::vector<usize> blocks(g.protected_.lower_bound(first), g.protected_.lower_bound(last));
  for (const usize block : blocks) {
    g.protected_.erase(block);
    g.clean.erase(block);
    // Its aliases elsewhere still show the old pages, read-only by us.
    (void)release_aliases(g, block);
  }
  // Aliases mapped anew here are read-write and show other bytes now.
  std::vector<usize> aliases;
  for (auto it = g.alias.lower_bound(first); it != g.alias.end() && it->first < last; ++it)
    aliases.push_back(it->first);
  for (const usize a : aliases) {
    const auto shown = g.alias.find(a);
    const std::set<usize> blocks_shown = std::move(shown->second);
    g.alias.erase(shown);
    for (const usize block : blocks_shown) {
      const auto of = g.alias_of.find(block);
      if (of == g.alias_of.end()) continue;
      of->second.erase(a);
      if (of->second.empty()) g.alias_of.erase(of);
    }
  }
}

}  // namespace

void set_watch_hooks(const WatchHooks& hooks) noexcept { g_hooks = hooks; }

bool kept() noexcept { return g_kept.load(std::memory_order_acquire); }

void ask_ahead(std::span<const std::pair<usize, usize>> ranges) {
  if (kept()) return;
  detail::Runs pieces;
  for (const auto& [start, end] : ranges)
    if (start < end) pieces.emplace_back(start / kPage, detail::page_up(end));
  // Known views would fail the asking of every run they are in: left to
  // writes, which guards them.
  {
    const auto held = guards();
    std::erase_if(pieces, [](const auto& p) { return known_view(g_guards, p.first); });
  }
  if (pieces.size() < 2) return;
  std::ranges::sort(pieces);
  const auto lock = journal_write();
  Journal& j = g_journal;
  if (j.kept) return;
  j.asked += 1;
  j.ahead_asked = j.asked;
  j.ahead.clear();
  usize i = 0;
  while (i < pieces.size()) {
    const usize first = pieces[i].first;
    usize last = pieces[i].second;
    usize k = i + 1;
    while (k < pieces.size() && pieces[k].first <= last + kAheadGap &&
           std::max(last, pieces[k].second) - first <= kAheadMax) {
      last = std::max(last, pieces[k].second);
      ++k;
    }
    ask_run(j, std::span(pieces).subspan(i, k - i));
    i = k;
  }
  detail::normalize_ahead(j.ahead);
}

void ask_ahead_done() {
  if (kept()) return;
  const auto lock = journal_write();
  if (!g_journal.kept) g_journal.ahead.clear();
}

void ask_once(std::span<const std::pair<usize, usize>> ranges) {
  ask_once_end();
  ask_ahead(ranges);
  const auto lock = journal_write();
  Journal& j = g_journal;
  if (j.ahead.empty()) {
    // ask_ahead asked nothing (fewer than two ranges).
    j.asked += 1;
    j.ahead_asked = j.asked;
  }
  // A range that lies alone is asked here, once; what is not write-watched
  // stays with writes.
  detail::Runs ahead = std::move(j.ahead);
  (void)detail::ask_once_uncovered(
      ahead, ranges, [](usize first) { return known_view_now(first); },
      [&](usize first, usize last) { return ask_kernel(j, first, last); });
  j.ahead = std::move(ahead);
  j.kept = !j.ahead.empty();
  g_kept.store(j.kept, std::memory_order_release);
}

void ask_once_end() {
  if (!kept()) return;
  const auto lock = journal_write();
  if (g_journal.kept) {
    g_journal.kept = false;
    g_kept.store(false, std::memory_order_release);
    g_journal.ahead.clear();
  }
}

void wrote(usize at, usize len) {
  if (!kept() || len == 0) return;
  const auto lock = journal_write();
  Journal& j = g_journal;
  if (!j.kept) return;
  j.asked += 1;
  const u64 now = j.asked;
  j.ahead_asked = now;
  const usize end = at > ~usize{0} - len ? ~usize{0} : at + len;
  for (usize page = at / kPage; page < detail::page_up(end); ++page) j.written[page] = now;
}

std::optional<Written> asked(usize start, usize end) {
  const usize first = start / kPage, last = detail::page_up(end);
  const auto lock = journal_read();
  if (!detail::ahead_covers(g_journal.ahead, first, last)) return std::nullopt;
  return Written{g_journal.ahead_asked, range(g_journal, first, last)};
}

std::optional<Written> writes(usize start, usize end) {
  const usize first = start / kPage, last = detail::page_up(end);
  {
    const auto lock = journal_read();
    if (detail::ahead_covers(g_journal.ahead, first, last))
      return Written{g_journal.ahead_asked, range(g_journal, first, last)};
  }
  const auto lock = journal_write();
  Journal& j = g_journal;
  if (detail::ahead_covers(j.ahead, first, last)) return Written{j.ahead_asked, range(j, first, last)};
  // A known view: the asking would fail.
  const bool view = known_view_now(first);
  std::optional<usize> count = view ? std::nullopt : get_write_watch(j, first, last);
  std::vector<usize> guarded;
  if (!count) {
    count = 0;
    std::optional<std::vector<usize>> written = guard(first * kPage, last * kPage);
    if (!written) return std::nullopt;
    guarded = std::move(*written);
  }
  j.asked += 1;
  const u64 now = j.asked;
  note(j, *count, now);
  for (const usize page : guarded) j.written[page] = now;
  return Written{now, range(j, first, last)};
}

std::array<u64, 4> lock_waits() noexcept {
  std::array<u64, 4> out{};
  for (usize i = 0; i < 4; ++i) out[i] = g_lock_waits[i].exchange(0, std::memory_order_relaxed);
  return out;
}

void views_mapped(usize at, usize len) {
  if (len == 0) return;
  // The guards' lock, then the views' (the order protect_aliases takes them
  // in). With no block noted clean there is none to note written.
  const auto held = guards();
  if (g_guards.clean.empty() || g_hooks.aliases_of_range == nullptr) return;
  g_hooks.aliases_of_range(at, len, kManyViews, [](usize a) {
    const usize block = a / kBlock;
    if (g_guards.protected_.contains(block) && g_guards.clean.erase(block) != 0)
      g_aliases[1].fetch_add(1, std::memory_order_relaxed);
  });
}

u8 read_only_why(usize at, usize len) {
  if (len == 0) return 3;
  const usize end = at > ~usize{0} - len ? ~usize{0} : at + len;
  const usize first = at / kBlock, last = detail::page_up(end);
  const std::unique_lock g(g_guards_lock, std::try_to_lock);
  if (!g.owns_lock()) return 1;
  if (detail::first_missing(g_guards.protected_, first, last) == last) return 0;
  for (usize b = first; b < last; ++b)
    if (!(g_guards.protected_.contains(b) || g_guards.absent.contains(b) || g_guards.views.contains(b) ||
          g_guards.alias.contains(b) || g_guards.alias_of.contains(b)))
      return 3;
  return 2;
}

void opening(std::span<const std::pair<usize, usize>> ranges) {
  // What shaders wrote goes back there: not final any longer.
  for (const auto& [at, len] : ranges) finals::written(at, len, true);
  // Every opening under one hold.
  const auto held = guards();
  std::vector<usize> to_open;
  for (const auto& [at, len] : ranges)
    detail::open_into(g_guards, at, at > ~usize{0} - len ? ~usize{0} : at + len, to_open);
  open_blocks(std::move(to_open));
}

Writing::Writing(usize at, usize len) : at_(at), len_(len) { write_begins(at, len); }
Writing::~Writing() { write_told(at_, len_); }

std::unique_lock<std::mutex> detail::our_write_begins(usize at, usize len) {
  // What shaders wrote, put back: not final any longer; buffer objects of
  // bufobj's class there leave it; textures of the title's events there are
  // counted and uploaded again.
  finals::written(at, len, true);
  bufobj::layer_writes(at, len);
  texevents::ours(at, len);
  const usize end = at > ~usize{0} - len ? ~usize{0} : at + len;
  auto held = guards();
  open(g_guards, at, end);
  return held;
}

void detail::our_write_ends(usize at, usize len) {
  // In the heap fed in the card's memory: the bytes go up to it too.
  heapfeed::layer_wrote(at, len);
}

void kernel_write_begins(usize at, usize len) { write_begins(at, len); }
void kernel_wrote(usize at, usize len) { write_told(at, len); }

Reading::~Reading() {
  if (id_ != 0) span_gone(id_, false);
}
Remapping::~Remapping() {
  if (id_ == 0) return;
  span_gone(id_, true);
  if (t_changing > 0) --t_changing;
}

Remapping title_memory_remapping(usize at, usize len) {
  install_gap();
  const usize end = at > ~usize{0} - len ? ~usize{0} : at + len;
  usize lo = g_changed_lo.load(std::memory_order_relaxed);
  while (at < lo && !g_changed_lo.compare_exchange_weak(lo, at, std::memory_order_relaxed)) {
  }
  usize hi = g_changed_hi.load(std::memory_order_relaxed);
  while (end > hi && !g_changed_hi.compare_exchange_weak(hi, end, std::memory_order_relaxed)) {
  }
  ++t_changing;
  const auto started = Clock::now();
  u64 id = 0;
  {
    std::unique_lock s(g_spans_lock);
    id = ++g_spans.next;
    g_spans.changes.emplace_back(id, at, end, false);
    const auto blocked = [&] {
      return std::ranges::any_of(g_spans.reads,
                                 [&](const auto& r) { return meet(std::get<1>(r), std::get<2>(r), at, end); }) ||
             std::ranges::any_of(g_spans.changes, [&](const auto& c) {
               return std::get<3>(c) && meet(std::get<1>(c), std::get<2>(c), at, end);
             });
    };
    while (blocked()) spans_wait(s);
    for (auto& c : g_spans.changes)
      if (std::get<0>(c) == id) std::get<3>(c) = true;
  }
  g_remaps[0].fetch_add(1, std::memory_order_relaxed);
  g_remaps[1].fetch_add(
      static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - started).count()),
      std::memory_order_relaxed);
  return Remapping(id);
}

Reading title_memory_reading(usize at, usize len) {
  const usize end = at > ~usize{0} - len ? ~usize{0} : at + len;
  std::unique_lock s(g_spans_lock);
  const auto blocked = [&] {
    return std::ranges::any_of(g_spans.changes,
                               [&](const auto& c) { return meet(std::get<1>(c), std::get<2>(c), at, end); });
  };
  while (blocked()) spans_wait(s);
  const u64 id = ++g_spans.next;
  g_spans.reads.emplace_back(id, at, end);
  return Reading(id);
}

std::optional<Reading> title_memory_reading_now(usize at, usize len) {
  const usize end = at > ~usize{0} - len ? ~usize{0} : at + len;
  const std::lock_guard s(g_spans_lock);
  if (std::ranges::any_of(g_spans.changes,
                          [&](const auto& c) { return meet(std::get<1>(c), std::get<2>(c), at, end); }))
    return std::nullopt;
  const u64 id = ++g_spans.next;
  g_spans.reads.emplace_back(id, at, end);
  return Reading(id);
}

void title_memory_remapped(usize at, usize len) {
  finals::remapped(at, len);
  unguarded(at, len);
}

void title_memory_view_again(usize at, usize len) { unguarded(at, len); }

void title_memory_view_short(ViewShort why, usize n) {
  g_view_calls[8 + static_cast<usize>(why)].fetch_add(n, std::memory_order_relaxed);
}
void title_memory_view_call(bool map, usize pages, usize) {
  const usize i = map ? 0 : 2;
  g_view_calls[i].fetch_add(1, std::memory_order_relaxed);
  g_view_calls[i + 1].fetch_add(pages, std::memory_order_relaxed);
}
void title_memory_view_cut(usize again) {
  g_view_calls[4].fetch_add(1, std::memory_order_relaxed);
  g_view_calls[5].fetch_add(again, std::memory_order_relaxed);
}

std::array<u64, 12> view_calls() noexcept {
  std::array<u64, 12> out{};
  for (usize i = 0; i < out.size(); ++i) out[i] = g_view_calls[i].load(std::memory_order_relaxed);
  return out;
}
std::array<u64, 3> remaps() noexcept {
  return {g_remaps[0].load(std::memory_order_relaxed), g_remaps[1].load(std::memory_order_relaxed),
          g_remaps[2].load(std::memory_order_relaxed)};
}
std::array<u64, 3> aliases() noexcept {
  return {g_aliases[0].load(std::memory_order_relaxed), g_aliases[1].load(std::memory_order_relaxed),
          g_aliases[2].load(std::memory_order_relaxed)};
}

LocksState locks_state() {
  LocksState out;
  {
    const std::unique_lock g(g_guards_lock, std::try_to_lock);
    out.guards_held = !g.owns_lock();
  }
  {
    const std::unique_lock j(g_journal_lock, std::try_to_lock);
    out.journal_held = !j.owns_lock();
  }
  const std::unique_lock s(g_spans_lock, std::try_to_lock);
  if (!s.owns_lock()) {
    out.spans = "the spans' lock held";
    return out;
  }
  std::string reads, changes;
  for (usize i = 0; i < std::min<usize>(6, g_spans.reads.size()); ++i)
    reads += std::format("{}{:#x}", i == 0 ? "" : ", ", std::get<1>(g_spans.reads[i]));
  for (usize i = 0; i < std::min<usize>(6, g_spans.changes.size()); ++i)
    changes += std::format("{}{:#x}", i == 0 ? "" : ", ", std::get<1>(g_spans.changes[i]));
  out.spans = std::format("reads in place {} (first [{}]), changes of mapping [{}], threads waiting {}",
                          g_spans.reads.size(), reads, changes, g_spans.waiting);
  return out;
}

namespace detail {

void normalize_ahead(Runs& ahead) {
  if (ahead.size() <= 1) return;
  std::ranges::sort(ahead);
  usize write = 0;
  for (usize read = 1; read < ahead.size(); ++read) {
    const auto [start, end] = ahead[read];
    if (start <= ahead[write].second) {
      ahead[write].second = std::max(ahead[write].second, end);
    } else {
      ahead[++write] = {start, end};
    }
  }
  ahead.resize(write + 1);
}

void insert_ahead_run(Runs& ahead, usize first, usize last) {
  if (first >= last) return;
  const usize lo = static_cast<usize>(
      std::ranges::partition_point(ahead, [&](const auto& r) { return r.second < first; }) - ahead.begin());
  usize hi = lo;
  while (hi < ahead.size() && ahead[hi].first <= last) {
    first = std::min(first, ahead[hi].first);
    last = std::max(last, ahead[hi].second);
    ++hi;
  }
  if (lo == hi) {
    ahead.insert(ahead.begin() + static_cast<std::ptrdiff_t>(lo), {first, last});
  } else {
    ahead[lo] = {first, last};
    if (hi > lo + 1)
      ahead.erase(ahead.begin() + static_cast<std::ptrdiff_t>(lo + 1), ahead.begin() + static_cast<std::ptrdiff_t>(hi));
  }
}

bool ahead_covers(const Runs& ahead, usize first, usize last) noexcept {
  const usize i = static_cast<usize>(
      std::ranges::partition_point(ahead, [&](const auto& r) { return r.first <= first; }) - ahead.begin());
  return i > 0 && first <= last && last <= ahead[i - 1].second;
}

usize first_missing(const std::set<usize>& set, usize first, usize last) {
  if (first >= last) return last;
  usize expected = first;
  for (auto it = set.lower_bound(first); it != set.end() && *it < last; ++it) {
    if (*it != expected) break;
    ++expected;
  }
  return expected;
}

Runs missing_runs(const std::set<usize>& set, usize first, usize last) {
  Runs runs;
  if (first >= last) return runs;
  usize expected = first;
  for (auto it = set.lower_bound(first); it != set.end() && *it < last; ++it) {
    if (*it > expected) runs.emplace_back(expected, *it);
    expected = *it + 1;
  }
  if (expected < last) runs.emplace_back(expected, last);
  return runs;
}

bool open_into(Guards& g, usize start, usize end, std::vector<usize>& to_open) {
  if (start >= end || (g.protected_.empty() && g.alias.empty())) return false;
  const usize first = start / kBlock, last = page_up(end);
  if (first + 1 == last && (g.alias.empty() || !g.alias.contains(first))) {
    if (g.protected_.erase(first) != 0) {
      g.clean.erase(first);
      to_open.push_back(first);
      (void)release_aliases(g, first);
      return true;
    }
    return false;
  }
  std::vector<usize> blocks(g.protected_.lower_bound(first), g.protected_.lower_bound(last));
  // Aliases in the range: the guarded blocks whose bytes they show are
  // written as well.
  for (auto it = g.alias.lower_bound(first); it != g.alias.end() && it->first < last; ++it)
    blocks.insert(blocks.end(), it->second.begin(), it->second.end());
  bool opened = false;
  for (const usize block : blocks) {
    if (g.protected_.erase(block) != 0) {
      g.clean.erase(block);
      to_open.push_back(block);
      opened = true;
    }
    // Written: its aliases need no guard until it is guarded again.
    opened = release_aliases(g, block) > 0 || opened;
  }
  return opened;
}

Guards guards_now() {
  const auto held = guards();
  return g_guards;
}

bool is_view(usize start, usize end) {
  usize at = start;
  for (;;) {
    bool ok = false;
    const MEMORY_BASIC_INFORMATION info = query(at, ok);
    if (!ok) return false;
    if (info.Type == MEM_MAPPED) return true;
    // Committed memory that is no view (the title's heaps, ours).
    if (info.State == MEM_COMMIT) return false;
    // A hole (a placeholder, or free): on to what follows it.
    const usize base = reinterpret_cast<usize>(info.BaseAddress);
    const usize next = base > ~usize{0} - info.RegionSize ? ~usize{0} : base + info.RegionSize;
    if (next <= at || next >= end) return true;
    at = next;
  }
}

std::optional<std::chrono::nanoseconds> parse_hot(std::optional<std::string_view> value, bool wine) {
  std::optional<f64> given;
  if (value) {
    const std::string_view v = switches::detail::trimmed(*value);
    f64 ms = 0;
    const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), ms);
    if (!v.empty() && ec == std::errc() && end == v.data() + v.size()) given = ms;
  }
  const f64 ms = given.value_or(wine ? 20.0 : 0.0);
  if (!(ms > 0.0) || !std::isfinite(ms)) return std::nullopt;
  return std::chrono::nanoseconds(static_cast<i64>(std::min(ms, 10'000.0) * 1e6));
}

void reset_for_test() {
  {
    const std::unique_lock lock(g_journal_lock);
    g_journal = Journal{};
    g_kept.store(false, std::memory_order_release);
  }
  const std::lock_guard held(g_guards_lock);
  g_guards = Guards{};
}

}  // namespace detail

}  // namespace larp::gpu::watch
