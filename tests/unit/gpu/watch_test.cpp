// The journal of write-watched title memory (watch.rs, in part): the Rust's
// own tests of the ahead runs, of the one asking per submission and of the
// missing-block helpers, and the journal over memory reserved with write
// watching: pages written found and kept for the next asker, a submission's
// asking standing until its end, our own writes told to it, and memory that
// is not watched or is a view.
#include <windows.h>

#include <array>
#include <cstring>
#include <set>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/watch.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace w = larp::gpu::watch;
using w::detail::Runs;
using w::kPage;

namespace {

struct Rng {
  u64 seed;
  u64 next() {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
  }
};

// Memory reserved with write watching (as larp-hle's xmem reserves title GPU
// memory), `pages` 64 KiB pages, committed.
struct Watched {
  u8* base;
  usize pages;
  explicit Watched(usize n, DWORD kind = MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH) : pages(n) {
    base = static_cast<u8*>(VirtualAlloc(nullptr, n * kPage, kind, PAGE_READWRITE));
  }
  ~Watched() { VirtualFree(base, 0, MEM_RELEASE); }
  usize at(usize page) const { return reinterpret_cast<usize>(base) + page * kPage; }
  usize page(usize i) const { return at(i) / kPage; }
  void touch(usize page) const { base[page * kPage + 100] = 1; }
};

std::vector<usize> pages_of(const std::optional<w::Written>& got) {
  std::vector<usize> out;
  if (got)
    for (const auto& [page, asking] : got->pages) out.push_back(page);
  return out;
}

}  // namespace

TEST(gpu_watch_normalize_ahead_and_ahead_covers_match_page_union) {
  Runs ahead;
  w::detail::normalize_ahead(ahead);
  CHK(ahead.empty() && !w::detail::ahead_covers(ahead, 0, 1) && !w::detail::ahead_covers(ahead, 0, 0));

  ahead = {{20, 30}, {5, 10}, {10, 15}, {7, 12}, {25, 40}, {50, 55}};
  w::detail::normalize_ahead(ahead);
  CHK(ahead == Runs{{5, 15}, {20, 40}, {50, 55}});
  const auto c = [&](usize a, usize b) { return w::detail::ahead_covers(ahead, a, b); };
  CHK(c(5, 15) && c(8, 12) && c(20, 40) && c(50, 55));
  CHK(!c(4, 10) && !c(14, 16) && !c(15, 20) && !c(54, 56));
  CHK(c(5, 5) && c(15, 15) && !c(16, 16) && !c(0, 0) && !c(12, 8) && !c(20, 19));
  CHK(!c(4, 5) && !c(15, 16) && !c(4, 6) && !c(14, 16) && !c(19, 21) && !c(39, 41));
  CHK(!c(14, 21));

  const usize max = ~usize{0};
  Runs hi = {{max - 20, max - 10}, {max - 10, max}, {max - 15, max - 5}};
  w::detail::normalize_ahead(hi);
  CHK(hi == Runs{{max - 20, max}});
  CHK(w::detail::ahead_covers(hi, max - 20, max) && w::detail::ahead_covers(hi, max - 1, max) &&
      w::detail::ahead_covers(hi, max, max));
  CHK(!w::detail::ahead_covers(hi, max - 21, max) && !w::detail::ahead_covers(hi, max, max - 1));
  std::set<usize> hi_set;
  for (usize b = max - 4; b < max; ++b) hi_set.insert(b);
  CHK(w::detail::first_missing(hi_set, max - 4, max) == max && w::detail::missing_runs(hi_set, max - 4, max).empty());
  hi_set.erase(max - 2);
  CHK(w::detail::first_missing(hi_set, max - 4, max) == max - 2);
  CHK(w::detail::missing_runs(hi_set, max - 4, max) == Runs{{max - 2, max - 1}});
  CHK(w::detail::first_missing(hi_set, max, max) == max && w::detail::missing_runs(hi_set, max, max).empty());

  // Randomized: normalize, incremental insert and covers against the page
  // union.
  Rng rng{0x5EED'CAFE'1234'5678ull};
  bool all = true;
  for (int round = 0; round < 500; ++round) {
    std::array<bool, 128> covered{};
    Runs raw, incremental;
    const usize count = rng.next() % 16;
    for (usize i = 0; i < count; ++i) {
      const usize a = rng.next() % 120;
      const usize b = std::min<usize>(a + 1 + rng.next() % 16, 128);
      raw.emplace_back(a, b);
      w::detail::insert_ahead_run(incremental, a, b);
      for (usize p = a; p < b; ++p) covered[p] = true;
    }
    Runs norm = raw;
    w::detail::normalize_ahead(norm);
    all = all && incremental == norm;
    for (usize i = 0; i + 1 < norm.size(); ++i)
      all = all && norm[i].first < norm[i].second && norm[i].second < norm[i + 1].first;
    for (int q = 0; q < 64; ++q) {
      const usize a = rng.next() % 128;
      const usize b = std::min<usize>(a + 1 + rng.next() % 20, 128);
      bool expected = true;
      for (usize p = a; p < b; ++p) expected = expected && covered[p];
      all = all && w::detail::ahead_covers(norm, a, b) == expected;
    }
  }
  CHK(all);
}

TEST(gpu_watch_ask_once_uncovered_normalizes_incrementally_and_counts_kernel_asks) {
  const auto p = [](usize page) { return page * kPage; };
  using R = std::vector<std::pair<usize, usize>>;
  const auto never = [](usize) { return false; };
  {
    Runs ahead;
    int asks = 0;
    const R ranges = {{p(10), p(20)}, {p(20), p(30)}, {p(15), p(25)}};
    const Runs added = w::detail::ask_once_uncovered(ahead, ranges, never, [&](usize, usize) {
      ++asks;
      return true;
    });
    CHK(ahead == Runs{{10, 30}} && asks == 2 && added == Runs{{10, 20}, {20, 30}});
  }
  {
    Runs ahead;
    int asks = 0;
    const R ranges = {{p(10), p(22)}, {p(18), p(30)}, {p(12), p(28)}};
    const Runs added = w::detail::ask_once_uncovered(ahead, ranges, never, [&](usize, usize) {
      ++asks;
      return true;
    });
    CHK(ahead == Runs{{10, 30}} && asks == 2 && added == Runs{{10, 22}, {18, 30}});
  }
  {
    Runs ahead = {{100, 110}};
    int asks = 0, views = 0;
    const R ranges = {{p(50), p(50)},   {p(60), p(55)},   {p(102), p(108)}, {p(40), p(50)},  {p(42), p(48)},
                      {p(10), p(20)},   {p(70), p(75)},   {p(110), p(120)}, {p(105), p(115)}, {p(200), p(210)}};
    const Runs added = w::detail::ask_once_uncovered(
        ahead, ranges,
        [&](usize first) {
          if (first != 70) return false;
          ++views;
          return true;
        },
        [&](usize first, usize) {
          ++asks;
          return first != 200;
        });
    CHK(ahead == Runs{{10, 20}, {40, 50}, {100, 120}});
    CHK(views == 1 && asks == 4);
    CHK(added == Runs{{40, 50}, {10, 20}, {110, 120}});
  }
  {
    Runs ahead;
    int asks = 0;
    const usize top_start = ~usize{0} - 2 * kPage + 1;
    const R ranges = {{top_start, ~usize{0}}};
    const Runs added = w::detail::ask_once_uncovered(ahead, ranges, never, [&](usize, usize) {
      ++asks;
      return true;
    });
    const std::pair<usize, usize> pair{top_start / kPage, w::detail::page_up(~usize{0})};
    CHK(asks == 1 && ahead == Runs{pair} && added == Runs{pair});
    CHK(w::detail::ahead_covers(ahead, pair.first, pair.second));
  }
}

TEST(gpu_watch_first_missing_and_missing_runs_match_reference) {
  std::set<usize> full;
  for (usize b = 100; b < 200; ++b) full.insert(b);
  CHK(w::detail::first_missing(full, 100, 200) == 200 && w::detail::missing_runs(full, 100, 200).empty());
  CHK(w::detail::first_missing(full, 150, 150) == 150 && w::detail::first_missing(full, 160, 150) == 150);
  CHK(w::detail::missing_runs(full, 150, 150).empty() && w::detail::missing_runs(full, 160, 150).empty());
  Rng rng{0xDEAD'BEEF'9876'5432ull};
  bool all = true;
  for (int round = 0; round < 500; ++round) {
    std::set<usize> set;
    const usize density = rng.next() % 101;
    for (usize b = 0; b < 128; ++b)
      if (rng.next() % 100 < density) set.insert(b);
    const usize first = rng.next() % 128;
    const usize last = first + rng.next() % (129 - first);
    usize expected_first = last;
    std::vector<usize> expected_missing;
    for (usize b = first; b < last; ++b)
      if (!set.contains(b)) {
        if (expected_first == last) expected_first = b;
        expected_missing.push_back(b);
      }
    all = all && w::detail::first_missing(set, first, last) == expected_first;
    const Runs runs = w::detail::missing_runs(set, first, last);
    std::vector<usize> expanded;
    for (const auto& [a, b] : runs) {
      all = all && a < b;
      for (usize x = a; x < b; ++x) expanded.push_back(x);
    }
    for (usize i = 0; i + 1 < runs.size(); ++i) all = all && runs[i].second < runs[i + 1].first;
    all = all && expanded == expected_missing;
  }
  CHK(all);
}

TEST(gpu_watch_the_journal_keeps_what_the_kernel_found_for_every_copy) {
  w::detail::reset_for_test();
  w::set_watch_hooks({});
  const Watched m(8);
  REQUIRE(m.base != nullptr);
  const usize start = m.at(0), end = m.at(8);
  // Whatever committing counted, taken.
  REQUIRE(w::writes(start, end).has_value());
  const auto clean = w::writes(start, end);
  CHK(clean && clean->pages.empty());
  // Two pages written: both found, under this asking.
  m.touch(2);
  m.touch(5);
  const auto first = w::writes(start, end);
  REQUIRE(first.has_value());
  CHK(pages_of(first) == std::vector<usize>{m.page(2), m.page(5)});
  CHK(first->pages[0].second == first->asking && first->pages[1].second == first->asking);
  // Asked again: the kernel has nothing new, the journal keeps them for the
  // other copies, at the earlier asking.
  const auto again = w::writes(m.at(1), m.at(6));
  REQUIRE(again.has_value());
  CHK(again->asking > first->asking);
  CHK(again->pages == first->pages);
  // A part of a page asks the whole page.
  m.touch(5);
  const auto part = w::writes(m.at(5) + 10, m.at(5) + 20);
  REQUIRE(part.has_value());
  CHK(part->pages == std::vector<std::pair<usize, u64>>{{m.page(5), part->asking}});
  // Nothing to answer from the journal alone outside a submission's asking.
  CHK(!w::asked(start, end));
  // Memory without write watching, and no guards: none.
  const Watched plain(2, MEM_RESERVE | MEM_COMMIT);
  REQUIRE(plain.base != nullptr);
  CHK(!w::writes(plain.at(0), plain.at(2)));
}

TEST(gpu_watch_a_submissions_one_asking_stands_until_its_end) {
  w::detail::reset_for_test();
  w::set_watch_hooks({});
  const Watched m(16);
  REQUIRE(m.base != nullptr);
  (void)w::writes(m.at(0), m.at(16));
  m.touch(1);
  m.touch(9);
  // Two ranges far apart in one reservation, and one alone in another.
  const Watched other(2);
  REQUIRE(other.base != nullptr);
  (void)w::writes(other.at(0), other.at(2));
  other.touch(0);
  const std::vector<std::pair<usize, usize>> ranges = {
      {m.at(0), m.at(4)}, {m.at(8), m.at(12)}, {other.at(0), other.at(1)}};
  w::ask_once(ranges);
  CHK(w::kept());
  const auto in = w::asked(m.at(0), m.at(4));
  REQUIRE(in.has_value());
  CHK(pages_of(in) == std::vector<usize>{m.page(1)});
  CHK(pages_of(w::asked(m.at(8), m.at(12))) == std::vector<usize>{m.page(9)});
  CHK(pages_of(w::asked(other.at(0), other.at(1))) == std::vector<usize>{other.page(0)});
  // Inside the asking the title's later writes are not seen: they are for the
  // next submission.
  m.touch(2);
  const auto standing = w::writes(m.at(0), m.at(4));
  REQUIRE(standing.has_value());
  CHK(standing->asking == in->asking && pages_of(standing) == std::vector<usize>{m.page(1)});
  // Ahead askings and their end change nothing while it stands.
  w::ask_ahead(ranges);
  w::ask_ahead_done();
  CHK(w::kept() && w::asked(m.at(0), m.at(4)).has_value());
  // Our own write is told to it.
  w::wrote(m.at(3), 1);
  const auto told = w::writes(m.at(0), m.at(4));
  REQUIRE(told.has_value());
  CHK(told->asking > in->asking);
  CHK(pages_of(told) == std::vector<usize>{m.page(1), m.page(3)});
  // A range outside the asking: the kernel is asked.
  CHK(!w::asked(m.at(13), m.at(14)));
  // The end: the kernel sees the title's write.
  w::ask_once_end();
  CHK(!w::kept() && !w::asked(m.at(0), m.at(4)));
  const auto after = w::writes(m.at(0), m.at(4));
  REQUIRE(after.has_value());
  CHK(pages_of(after) == std::vector<usize>{m.page(1), m.page(2), m.page(3)});
  // An ahead asking without the submission's: until it is done. (Within one
  // reservation: one placed near it would join the run, which fails and
  // leaves both pieces alone to writes.)
  m.touch(10);
  const std::vector<std::pair<usize, usize>> one_reservation = {{m.at(0), m.at(4)}, {m.at(8), m.at(12)}};
  w::ask_ahead(one_reservation);
  CHK(!w::kept() && pages_of(w::asked(m.at(8), m.at(12))) == std::vector<usize>{m.page(9), m.page(10)});
  w::ask_ahead_done();
  CHK(!w::asked(m.at(8), m.at(12)));
  // wrote outside a submission's asking does nothing.
  w::wrote(m.at(15), 1);
  CHK(pages_of(w::writes(m.at(15), m.at(16))).empty());
}

namespace {

// A view of a section (as xmem maps physical pages): not write-watched.
struct View {
  HANDLE section = nullptr;
  u8* base = nullptr;
  usize blocks;
  explicit View(usize n) : blocks(n) {
    section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, static_cast<DWORD>(n * kPage), nullptr);
    if (section != nullptr)
      base = static_cast<u8*>(MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, n * kPage));
  }
  // A second address of the same bytes.
  u8* again() const { return static_cast<u8*>(MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, blocks * kPage)); }
  ~View() {
    if (base != nullptr) UnmapViewOfFile(base);
    if (section != nullptr) CloseHandle(section);
  }
  usize at(usize block) const { return reinterpret_cast<usize>(base) + block * kPage; }
  usize block(usize i) const { return at(i) / kPage; }
};

DWORD protection(usize at) {
  MEMORY_BASIC_INFORMATION info{};
  VirtualQuery(reinterpret_cast<const void*>(at), &info, sizeof info);
  return info.Protect;
}

}  // namespace

TEST(gpu_watch_view_memory_is_guarded_and_its_writes_fault_once) {
  w::detail::reset_for_test();
  w::set_watch_hooks({});
  const View v(4);
  REQUIRE(v.base != nullptr);
  CHK(w::detail::is_view(v.at(0), v.at(4)));
  const Watched heap(1, MEM_RESERVE | MEM_COMMIT);
  REQUIRE(heap.base != nullptr);
  CHK(!w::detail::is_view(heap.at(0), heap.at(1)));
  // First guarding: everything is new, so written, and made read-only.
  const auto first = w::writes(v.at(0), v.at(4));
  REQUIRE(first.has_value());
  CHK(pages_of(first) == std::vector<usize>{v.block(0), v.block(1), v.block(2), v.block(3)});
  CHK(protection(v.at(0)) == PAGE_READONLY && protection(v.at(3)) == PAGE_READONLY);
  CHK(w::read_only_why(v.at(0), 4 * kPage) == 0);
  // Nothing written since: nothing new, still read-only (later askings).
  const auto clean = w::writes(v.at(0), v.at(4));
  REQUIRE(clean.has_value());
  CHK(clean->asking > first->asking);
  for (const auto& [page, asking] : clean->pages) CHK(asking == first->asking);
  // The title writes one block: the handler opens it, the write goes on.
  v.base[2 * kPage + 7] = 42;
  CHK(v.base[2 * kPage + 7] == 42 && protection(v.at(2)) == PAGE_READWRITE);
  CHK(w::read_only_why(v.at(0), 4 * kPage) == 2);
  const auto after = w::writes(v.at(0), v.at(4));
  REQUIRE(after.has_value());
  usize newer = 0;
  for (const auto& [page, asking] : after->pages)
    if (asking == after->asking) {
      CHK(page == v.block(2));
      ++newer;
    }
  CHK(newer == 1 && protection(v.at(2)) == PAGE_READONLY);
  // A known view is not asked ahead.
  const std::vector<std::pair<usize, usize>> ranges = {{v.at(0), v.at(1)}, {v.at(2), v.at(3)}};
  w::ask_once(ranges);
  CHK(!w::asked(v.at(0), v.at(1)));
  w::ask_once_end();
  // Our write through the kernel opens it; the runtime's remap forgets it.
  {
    const auto ours = w::writing(v.at(1), 16);
    CHK(protection(v.at(1)) == PAGE_READWRITE);
  }
  CHK(w::our_write(v.at(3), 4, [&] {
        std::memcpy(v.base + 3 * kPage, "abcd", 4);
        return 7;
      }) == 7);
  CHK(protection(v.at(3)) == PAGE_READWRITE);
  w::title_memory_remapped(v.at(0), 4 * kPage);
  const auto g = w::detail::guards_now();
  CHK(g.protected_.empty() && g.clean.empty() && g.views.empty());
  CHK(w::read_only_why(v.at(0), kPage) == 3);
  // Give the remaining read-only block its access back for the unmap.
  DWORD old = 0;
  VirtualProtect(v.base, 4 * kPage, PAGE_READWRITE, &old);
}

TEST(gpu_watch_aliases_of_a_guarded_block_are_guarded_with_it) {
  w::detail::reset_for_test();
  static View* view = nullptr;
  static u8* second = nullptr;
  const View v(2);
  REQUIRE(v.base != nullptr);
  u8* const other = v.again();
  REQUIRE(other != nullptr);
  view = const_cast<View*>(&v);
  second = other;
  w::WatchHooks h;
  h.aliases_of_block = [](usize address) {
    const usize offset = address - reinterpret_cast<usize>(view->base);
    return std::vector<usize>{reinterpret_cast<usize>(second) + offset};
  };
  w::set_watch_hooks(h);
  (void)w::writes(v.at(0), v.at(2));
  const usize alias = reinterpret_cast<usize>(other);
  CHK(protection(alias) == PAGE_READONLY);
  const auto g = w::detail::guards_now();
  CHK(g.alias.contains(alias / kPage) && g.alias_of.contains(v.block(0)));
  // A write through the other address faults, opens both, and is seen.
  other[5] = 9;
  CHK(v.base[5] == 9 && protection(v.at(0)) == PAGE_READWRITE && protection(alias) == PAGE_READWRITE);
  const auto after = w::writes(v.at(0), v.at(1));
  REQUIRE(after.has_value());
  CHK(after->pages.size() == 1 && after->pages[0].second == after->asking);
  w::title_memory_remapped(v.at(0), 2 * kPage);
  w::title_memory_remapped(alias, 2 * kPage);
  DWORD old = 0;
  VirtualProtect(v.base, 2 * kPage, PAGE_READWRITE, &old);
  VirtualProtect(other, 2 * kPage, PAGE_READWRITE, &old);
  UnmapViewOfFile(other);
  w::set_watch_hooks({});
}

TEST(gpu_watch_open_into_single_block_and_multi_block_match) {
  w::detail::Guards g;
  std::vector<usize> to_open;
  CHK(!w::detail::open_into(g, 4 * kPage, 5 * kPage, to_open) && to_open.empty());
  g.protected_ = {4, 5, 6};
  g.clean = {4, 5, 6};
  CHK(w::detail::open_into(g, 5 * kPage + 128, 5 * kPage + 129, to_open));
  CHK(to_open == std::vector<usize>{5} && !g.protected_.contains(5) && !g.clean.contains(5));
  CHK(g.protected_.contains(4) && g.protected_.contains(6));
  to_open.clear();
  CHK(!w::detail::open_into(g, 5 * kPage, 5 * kPage + 1, to_open) && to_open.empty());
  g.protected_.insert(10);
  g.clean.insert(10);
  g.protected_.insert(20);
  g.clean.insert(20);
  g.alias[20].insert(10);
  g.alias_of[10].insert(20);
  to_open.clear();
  CHK(w::detail::open_into(g, 20 * kPage, 20 * kPage + 1, to_open));
  CHK(std::ranges::find(to_open, 20) != to_open.end() && std::ranges::find(to_open, 10) != to_open.end());
  CHK(!g.protected_.contains(10) && !g.protected_.contains(20) && g.alias.empty() && g.alias_of.empty());
}

TEST(gpu_watch_hot_time_is_read_as_the_rust_reads_it) {
  using std::chrono::milliseconds;
  CHK(!w::detail::parse_hot(std::nullopt, false));
  CHK(w::detail::parse_hot(std::nullopt, true) == milliseconds(20));
  CHK(w::detail::parse_hot(" 5 ", false) == milliseconds(5));
  CHK(!w::detail::parse_hot("0", true) && !w::detail::parse_hot("-3", true));
  CHK(w::detail::parse_hot("x", true) == milliseconds(20));
  CHK(w::detail::parse_hot("99999", false) == milliseconds(10'000));
  CHK(!w::detail::parse_hot("inf", true));
}

TEST(gpu_watch_reads_in_place_and_changes_of_mapping_keep_apart_where_they_meet) {
  {
    std::optional<w::Reading> read(w::title_memory_reading(0x10000, 0x1000));
    // A change elsewhere goes ahead.
    { const auto change = w::title_memory_remapping(0x20000, 0x1000); }
    std::atomic<bool> changed{false};
    std::thread t([&] {
      const auto change = w::title_memory_remapping(0x10800, 0x1000);
      changed = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHK(!changed.load());
    // A change under way (waiting) keeps new readings there out.
    CHK(!w::title_memory_reading_now(0x10800, 1) || !changed.load());
    read.reset();
    t.join();
    CHK(changed.load());
  }
  const auto now = w::title_memory_reading_now(0x10000, 0x1000);
  CHK(now.has_value());
  const auto counted = w::remaps();
  CHK(counted[0] >= 2);
  CHK(!w::locks_state().guards_held && w::locks_state().spans.find("reads in place 1") != std::string::npos);
}
