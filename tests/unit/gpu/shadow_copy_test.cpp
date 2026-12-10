// A title buffer's host copy (gpu/shadow_copy.h): shadow.rs's tests are of
// the arithmetic (gpu/shadow.h), so these go through a copy's own functions
// with stand-ins for the hooks, and the refdiff mode gpu-shadow-copy runs it
// against the Rust's lines.
#include <atomic>
#include <cstring>
#include <thread>
#include <tuple>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr usize kPage = sh::kPage;

bool g_watched = true;
u64 g_now = 1;
std::map<usize, u64> g_journal;
std::string g_asked;

struct List {
  std::vector<u64> held;
};

// Title memory: 4 pages, 64 KiB aligned.
struct Title {
  std::vector<u8> bytes = std::vector<u8>(5 * kPage, 0);
  usize start() const { return (reinterpret_cast<usize>(bytes.data()) + kPage - 1) / kPage * kPage; }
  u8* at(usize off) { return reinterpret_cast<u8*>(start() + off); }
};

void fresh() {
  sh::detail::copy_reset();
  g_watched = true;
  g_now = 1;
  g_journal.clear();
  g_asked.clear();
  sh::CopyHooks h;
  h.moment = [] { return u64{7}; };
  h.read_into = [](const u8* from, std::span<u8> into) {
    std::memcpy(into.data(), from, into.size());
    return true;
  };
  h.copy_mapped = [](u8* to, const u8* from, usize n, bool) { std::memcpy(to, from, n); };
  h.write_mapped = [](u8* to, const u8* from, usize n) { std::memcpy(to, from, n); };
  h.writes = [](usize from, usize to) -> std::optional<sh::Writes> {
    if (!g_watched) return std::nullopt;
    sh::Writes w;
    w.now = g_now++;
    for (auto it = g_journal.lower_bound(from / kPage); it != g_journal.end() && it->first < (to + kPage - 1) / kPage; ++it)
      w.written.emplace_back(it->first, it->second);
    return w;
  };
  h.our_write = [](usize, usize, void (*body)(void*), void* ctx) { body(ctx); };
  h.hold_copy = [](void* list, const sh::ShadowRef& copy) {
    auto& held = static_cast<List*>(list)->held;
    for (const u64 id : held)
      if (id == copy->id) return false;
    held.push_back(copy->id);
    return true;
  };
  h.defer_refresh = [](void*, const sh::ShadowRef&, usize, usize len, u32) { g_asked += " dr" + std::to_string(len); };
  h.defer_gpu_write = [](void*, const sh::ShadowRef&, usize, usize len) { g_asked += " dw" + std::to_string(len); };
  sh::set_copy_hooks(h);
}

}  // namespace

TEST(gpu_shadow_copy_update_copies_written_pages_only) {
  fresh();
  Title t;
  for (usize i = 0; i < 3 * kPage; ++i) *t.at(i) = static_cast<u8>(i * 7);
  std::vector<u8> data(3 * kPage, 0);
  auto copy = sh::Shadow::make(nullptr, data.data(), 0x1000'0000, t.start(), 3 * kPage);
  // First use: every page.
  CK(copy->update(t.start(), 3 * kPage) == 3 * kPage);
  CK(std::memcmp(data.data(), t.at(0), 3 * kPage) == 0);
  // Nothing written since: nothing copied.
  CK(copy->update(t.start(), 3 * kPage) == 0);
  // The title writes page 1 after that asking: page 1 alone.
  *t.at(kPage + 5) = 0xee;
  g_journal[t.start() / kPage + 1] = g_now;
  CK(copy->update(t.start(), 3 * kPage) == kPage);
  CK(data[kPage + 5] == 0xee);
  // Not watched: all of the range, every time.
  g_watched = false;
  CK(copy->update(t.start() + 10, 100) == 100);
  copy.reset();
  CK(sh::counters().live[0].load() == 0 && sh::counters().live[1].load() == 0);
}

TEST(gpu_shadow_copy_shader_writes_go_back_as_runs) {
  fresh();
  Title t;
  for (usize i = 0; i < 2 * kPage; ++i) *t.at(i) = static_cast<u8>(i);
  std::vector<u8> data(2 * kPage, 0);
  auto copy = sh::Shadow::make(nullptr, data.data(), 0x1000'0000, t.start(), 2 * kPage);
  CK(copy->update(t.start(), 2 * kPage) == 2 * kPage);
  const usize a = t.start() + 0x100, n = 0x1000;
  copy->writing(a, n);
  CK(copy->writes_pending());
  sh::take_snapshots();
  // The declared range is closed to refreshes.
  *t.at(0x180) = 0x55;
  g_journal[t.start() / kPage] = g_now;
  CK(copy->update(a, n) == 0);
  // Shaders write 3 bytes; the title wrote one other byte meanwhile.
  data[0x200] = 0xa1;
  data[0x201] = 0xa2;
  data[0x900] = 0xa3;
  const sh::Scan scan{copy, a, a + n};
  const auto found = sh::find_all(std::span<const sh::Scan>(&scan, 1));
  CK(found.size() == 1 && found[0].size() == 1);
  CK(copy->copy_back_with(a, n, found[0]) == 3);
  CK(*t.at(0x200) == 0xa1 && *t.at(0x201) == 0xa2 && *t.at(0x900) == 0xa3);
  // The title's own byte, outside what the shaders changed, stays.
  CK(*t.at(0x180) == 0x55);
  const sh::Range r{a, a + n};
  copy->copy_back_done(std::span<const sh::Range>(&r, 1));
  CK(!copy->writes_pending());
}

TEST(gpu_shadow_copy_a_lists_uses_hold_and_defer) {
  fresh();
  Title t;
  std::vector<u8> data(kPage, 0);
  auto copy = sh::Shadow::make(nullptr, data.data(), 0x1000'0000, t.start(), kPage);
  List list;
  sh::Shadow::refresh(copy, &list, t.start() + 16, 32, 0);
  sh::Shadow::gpu_writes(copy, &list, t.start() + 64, 8);
  CK(g_asked == " dr32 dw8");
  // A use of the copy as it is holds it in the list, once.
  (void)sh::Shadow::owned_use(copy, &list, t.start(), 16, 0);
  (void)sh::Shadow::owned_use(copy, &list, t.start(), 16, 0);
  CK(list.held.size() == 1 && list.held[0] == copy->id);
  CK(copy->gpu(t.start() + 64) == 0x1000'0040);
  CK(copy->offset_in(t.start() + kPage) == std::nullopt);
  CK(copy->left(t.start() + 16) == kPage - 16);
}

TEST(gpu_shadow_copy_card_dirty_ranges_join_and_go_up) {
  fresh();
  Title t;
  std::vector<u8> data(2 * kPage, 0);
  auto copy = sh::Shadow::make(nullptr, data.data(), 0x1000'0000, t.start(), 2 * kPage);
  copy->card = std::make_unique<sh::Card>();
  copy->card->size = 2 * kPage;
  sh::card_joined(copy);
  copy->card_changed(0x100, 0x200);
  copy->card_changed(0x180, 0x300);
  copy->card_changed(0x1000, 0x1010);
  sh::preparing(3);
  auto dirty = sh::card_dirty(3);
  CK(dirty.size() == 1 && dirty[0].first == copy);
  CK(dirty[0].second == std::vector<sh::Range>{{0x100, 0x300}, {0x1000, 0x1010}});
  CK(sh::card_dirty(4).empty());
  CK(sh::card_stats()[7] == 1);
  dirty.clear();
  copy.reset();
  CK(sh::card_stats()[7] == 0);
}

TEST(gpu_shadow_copy_wide_runs_every_job_once_beside_other_callers) {
  fresh();
  // Several callers at once, each with jobs of its own: every job runs once,
  // and each call returns only once all of its jobs are done.
  std::array<std::atomic<u32>, 4 * 64> runs{};
  std::array<bool, 4> whole{};
  std::vector<std::thread> callers;
  for (usize c = 0; c < 4; ++c) {
    callers.emplace_back([&, c] {
      if (c == 3) sh::wide_behind();
      std::vector<sh::Job> jobs;
      for (usize i = 0; i < 64; ++i) jobs.emplace_back([&runs, c, i] { runs[c * 64 + i].fetch_add(1); });
      sh::wide_run(std::move(jobs));
      bool all = true;
      for (usize i = 0; i < 64; ++i) all = all && runs[c * 64 + i].load() == 1;
      whole[c] = all;
    });
  }
  for (auto& t : callers) t.join();
  for (const auto& r : runs) CK(r.load() == 1);
  CK(whole[0] && whole[1] && whole[2] && whole[3]);
  const auto& pool = sh::counters().wide_pool;
  CK(pool[0].load() == 3 && pool[3].load() == 1);
}

TEST(gpu_shadow_copy_wide_copies_and_finds_whole_pieces) {
  fresh();
  // Copies cut into jobs of 1 MiB put every byte in place.
  const usize n = 3 * sh::kWideJob + 12345;
  std::vector<u8> from(n), to(n, 0), small(300, 7), small_to(300, 0);
  for (usize i = 0; i < n; ++i) from[i] = static_cast<u8>(i * 131 + (i >> 9));
  std::vector<std::tuple<usize, usize, usize>> copies{
      {reinterpret_cast<usize>(from.data()), reinterpret_cast<usize>(to.data()), n},
      {reinterpret_cast<usize>(small.data()), reinterpret_cast<usize>(small_to.data()), small.size()}};
  auto jobs = sh::detail::copy_jobs(copies);
  CK(jobs.size() == 4);
  sh::wide_run(std::move(jobs));
  CK(to == from && small_to == small);
  // The pieces that differ, cut at 64 KiB of title memory from a start off
  // the grid, in order across jobs.
  std::vector<u8> now = from;
  const usize start = 0x1234'5000;
  const usize marks[] = {5, sh::kPiece + 3, sh::kWideJob + 77, 2 * sh::kWideJob + 4096, n - 1};
  for (const usize at : marks) now[at] ^= 0xff;
  sh::detail::ScanAt scan{reinterpret_cast<usize>(now.data()), reinterpret_cast<usize>(from.data()), start, 0, n};
  sh::detail::ScanAt none{};
  const auto found = sh::detail::find_pieces({scan, none, scan});
  CK(found.size() == 3 && found[1].empty() && found[0] == found[2]);
  std::vector<sh::Range> want;
  for (const usize at : marks) {
    const usize piece = (start + at) / sh::kPiece;
    const usize lo = std::max(piece * sh::kPiece, start) - start;
    const usize hi = std::min((piece + 1) * sh::kPiece - start, n);
    want.emplace_back(lo, hi - lo);
  }
  CK(found[0] == want);
}
