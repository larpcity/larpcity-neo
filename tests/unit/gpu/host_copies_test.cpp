// The copy queue's runs (gpu/host_copies.h): host.rs's copy_runs tests and
// host/copy_stream.rs's tests.
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_copies.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace cs = larp::gpu::host::copy_stream;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

using Copy = std::tuple<usize, u64, u64>;
using Runs = std::vector<std::vector<usize>>;

Runs core(const std::vector<Copy>& b) {
  return ho::copy_runs_core(b.size(), [&](usize i) { return b[i]; });
}

// The plain planner the Rust tests compare with.
Runs copy_runs_ref(const std::vector<Copy>& copies) {
  if (copies.empty()) return {};
  if (copies.size() == 1) return {{0}};
  std::map<usize, ho::Spans> later;
  std::vector<bool> kept(copies.size(), false);
  std::vector<u64> scratch;
  for (usize i = copies.size(); i-- > 0;) {
    const auto [to, at, len] = copies[i];
    ho::Spans& l = later[to];
    if (!l.covers(at, at + len)) {
      kept[i] = true;
      l.add(at, at + len, scratch);
    }
  }
  Runs runs;
  std::map<usize, ho::Spans> run;
  for (usize i = 0; i < copies.size(); ++i) {
    if (!kept[i]) continue;
    const auto [to, at, len] = copies[i];
    const auto f = run.find(to);
    if (runs.empty() || (f != run.end() && f->second.meets(at, at + len))) {
      runs.emplace_back();
      run.clear();
    }
    run[to].add(at, at + len, scratch);
    runs.back().push_back(i);
  }
  return runs;
}

std::vector<std::vector<std::pair<usize, u64>>> sequence(const std::vector<cs::Info>& v, bool fast, bool batch) {
  auto info = [&](usize i) { return v[i]; };
  auto fallback = [&] { return ho::copy_runs_core(v.size(), [&](usize i) { return std::tuple{v[i].dst, v[i].at, v[i].len}; }); };
  cs::Runs p;
  if (fast)
    p = cs::prepare(v.size(), info, fallback);
  else
    p.indexed = fallback();
  std::vector<std::vector<std::pair<usize, u64>>> out;
  for (usize k = 0; k < p.len(); ++k) {
    std::vector<std::pair<usize, u64>> ops;
    p.emit(k, info, batch, [&](usize i, u64 n) { ops.emplace_back(i, n); });
    out.push_back(std::move(ops));
  }
  return out;
}

bool linear(const std::vector<cs::Info>& v) {
  return cs::detail::linear(v.size(), [&](usize i) { return v[i]; });
}

}  // namespace

TEST(gpu_host_copies_repeated_copy_spans_keep_the_last_input_index) {
  std::vector<Copy> batch;
  for (int k = 0; k < 32; ++k) {
    batch.emplace_back(1, 12, 7);
    batch.emplace_back(2, 12, 7);
    batch.emplace_back(1, 19, 7);
  }
  const Runs runs = core(batch);
  CK(runs == Runs{{93, 94, 95}});
  CK(runs == copy_runs_ref(batch));
  for (const Copy tail : {Copy{1, 12, 5}, Copy{1, 18, 3}, Copy{1, 19, 0}}) {
    batch.push_back(tail);
    CK(core(batch) == copy_runs_ref(batch));
    batch.pop_back();
  }
}

TEST(gpu_host_copies_ordered_copies_preserve_interleaved_destinations_and_reject_ambiguity) {
  std::vector<Copy> batch;
  for (u64 i = 0; i < 128; ++i) batch.emplace_back(static_cast<usize>(i % 8), i / 8 * 4, 4);
  auto check = [&](const std::vector<Copy>& b, bool ordered) {
    std::vector<std::tuple<usize, u64, u64, u32>> items;
    for (usize i = 0; i < b.size(); ++i) {
      const auto [id, at, len] = b[i];
      items.emplace_back(id, at, at > ~u64{0} - len ? ~u64{0} : at + len, static_cast<u32>(i));
    }
    CK(ho::detail::ordered_copies(items) == ordered);
    CK(core(b) == copy_runs_ref(b));
  };
  check(batch, true);
  for (const Copy tail : {Copy{0, 63, 4}, Copy{0, 0, 4}, Copy{8, 64, 4}, Copy{0, 64, 0}}) {
    batch.push_back(tail);
    check(batch, false);
    batch.pop_back();
  }
  const std::vector<std::tuple<usize, u64, u64, u32>> top{{0, ~u64{0} - 1, ~u64{0}, 0}};
  CK(!ho::detail::ordered_copies(top));
}

TEST(gpu_host_copies_copy_runs_matches_reference_fuzz) {
  u64 seed = 0x1234'5678'9ABC'DEF0ull;
  auto next = [&] {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
  };
  const std::vector<std::vector<Copy>> fixed{
      {},
      {{1, 0, 16}},
      {{1, 0, 20}, {1, 0, 10}, {1, 10, 10}},
      {{1, 5, 10}, {1, 0, 10}, {1, 10, 10}},
      {{1, 0, 10}, {1, 10, 10}, {1, 5, 10}},
      {{1, 5, 0}, {1, 0, 5}, {1, 5, 10}},
      {{1, 0, 5}, {1, 5, 0}, {1, 5, 10}},
      {{1, 0, 10}, {2, 0, 10}, {1, 0, 10}, {3, 0, 10}},
  };
  for (const auto& c : fixed) CK(core(c) == copy_runs_ref(c));
  for (int k = 0; k < 2000; ++k) {
    const usize n = static_cast<usize>(next() % 40);
    const usize bufs = 1 + static_cast<usize>(next() % 5);
    const u64 max_off = 1 + next() % 64;
    std::vector<Copy> c;
    for (usize i = 0; i < n; ++i) {
      const usize to = 1 + static_cast<usize>(next()) % bufs;
      const u64 at = next() % max_off;
      u64 len = 0;
      if (next() % 20 != 0) len = 1 + next() % 16;
      c.emplace_back(to, at, len);
    }
    CK(core(c) == copy_runs_ref(c));
  }
}

TEST(gpu_host_copies_direct_only_for_disjoint_writes_in_emission_order) {
  std::vector<cs::Info> v{{1, 1, 0, 0, 4, 0}, {1, 1, 4, 4, 4, 0}, {1, 1, 8, 8, 4, 1}, {2, 1, 0, 0, 4, 0}};
  CK(linear(v));
  using Ops = std::vector<std::vector<std::pair<usize, u64>>>;
  CK(sequence(v, true, true) == Ops{{{0, 8}, {2, 4}, {3, 4}}});
  CK(sequence(v, true, false) == sequence(v, false, false));
  for (const cs::Info bad : {cs::Info{1, 1, 3, 4, 4, 0}, cs::Info{1, 0, 4, 4, 4, 0}, cs::Info{0, 1, 4, 4, 4, 0},
                             cs::Info{1, 1, 4, 4, 0, 0}, cs::Info{1, 1, ~u64{0}, 4, 4, 0}}) {
    v[1] = bad;
    CK(!linear(v));
  }
  const auto none = cs::prepare(0, [](usize) { return cs::Info{}; }, [] { return Runs{}; });
  CK(none.len() == 0);
}

TEST(gpu_host_copies_direct_and_indexed_emission_agree) {
  u64 seed = 391;
  for (u64 trial = 0; trial < 1200; ++trial) {
    std::vector<cs::Info> v;
    for (u64 i = 0; i < trial % 97; ++i) {
      seed = seed * 6364136223846793005ull + 1;
      const usize d = static_cast<usize>(seed >> 60) % 3;
      u64 pos = 0;
      switch (trial % 4) {
        case 0: pos = i * 8; break;
        case 1: pos = ((seed >> 30) % 4) * 7; break;
        case 2: pos = 0; break;
        default: pos = (seed >> 31) % 48; break;
      }
      const u64 len = trial % 4 == 3 ? 1 + seed % 20 : 7;
      v.push_back(cs::Info{d, 2, pos, i * 32, len, static_cast<usize>(i % 2)});
    }
    for (const bool batch : {false, true}) CK(sequence(v, true, batch) == sequence(v, false, batch));
  }
}

TEST(gpu_host_copies_direct_emission_preserves_order_and_source_gaps) {
  std::vector<cs::Info> v;
  for (u64 i = 0; i < 512; ++i)
    v.push_back(cs::Info{static_cast<usize>(i / 128), static_cast<usize>(i / 32), i * 4, i * 4 + i / 7, 4,
                         static_cast<usize>(i / 9 % 2)});
  CK(linear(v));
  for (const bool batch : {false, true}) CK(sequence(v, true, batch) == sequence(v, false, batch));
  // A source change does not allow overlap in the same destination.
  v[32].at = v[31].at;
  CK(!linear(v));
}
