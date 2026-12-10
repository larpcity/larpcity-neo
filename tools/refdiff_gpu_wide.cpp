// `refdiff gpu-shadow-wide <n>` (refdiff-rs gpu_shadow_wide.rs: shadow.rs's
// pool of threads and the work it is given, as they stand): per case, 1 to 4
// copies and their snapshots a few bytes apart are compared in pieces of
// work spread over the kept threads (the pieces found, in order); 1 to 4
// ranges are copied in jobs of about 1 MiB (the jobs' count, the folds of
// what arrived); 1 to 40 jobs of their own each count once. What is printed
// is what the work returns, never the order the threads ran it in.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <tuple>
#include <vector>

#include "larp/gpu/shadow_copy.h"

using namespace larp;

namespace {

namespace sh = larp::gpu::shadow;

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

void fill8(std::vector<u8>& bytes, u64 x) {
  for (usize at = 0; at < bytes.size(); at += 8) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const usize n = std::min<usize>(8, bytes.size() - at);
    for (usize i = 0; i < n; ++i) bytes[at + i] = static_cast<u8>(x >> (8 * i));
  }
}

u32 fold(const std::vector<u8>& bytes) {
  u32 h = 0x811c'9dc5u;
  for (const u8 b : bytes) h = (h ^ b) * 0x0100'0193u;
  return h;
}

usize size(Mix& m, u32 big, u32 small) {
  const bool wide = m.below(8) == 0;
  const u32 n = wide ? m.below(big) : m.below(small);
  return 1 + usize{n};
}

int cases(u64 n) {
  Mix m{0x51de'c0b1};
  for (u64 c = 0; c < n; ++c) {
    std::string out = std::format("{}:", c);
    // The compares: 1 to 4 copies and their snapshots, a few bytes apart.
    usize count = 1 + m.below(4);
    std::vector<std::vector<u8>> nows, befores;
    std::vector<std::tuple<usize, usize, usize, bool>> spans;
    for (usize i = 0; i < count; ++i) {
      const usize len = size(m, 3u << 20, 256u << 10);
      const usize start = usize{m.below(1u << 20)} * 16;
      const u64 seed = m.next();
      std::vector<u8> now(len, 0);
      fill8(now, seed);
      std::vector<u8> before = now;
      const u32 flips = m.below(6);
      for (u32 f = 0; f < flips; ++f) {
        const usize at = m.below(static_cast<u32>(len));
        const u8 by = static_cast<u8>(1 + m.below(255));
        before[at] ^= by;
      }
      const usize from = m.below(static_cast<u32>(len) + 1);
      const usize to = from + m.below(static_cast<u32>(len - from) + 1);
      const bool none = m.below(8) == 0;
      nows.push_back(std::move(now));
      befores.push_back(std::move(before));
      spans.emplace_back(start, from, to, none);
    }
    std::vector<sh::detail::ScanAt> scans;
    for (usize i = 0; i < count; ++i) {
      const auto [start, from, to, none] = spans[i];
      if (none) {
        scans.push_back({});
      } else {
        scans.push_back({reinterpret_cast<usize>(nows[i].data()), reinterpret_cast<usize>(befores[i].data()), start,
                         from, to});
      }
    }
    for (const auto& pieces : sh::detail::find_pieces(std::move(scans))) {
      out += std::format(" f{}", pieces.size());
      for (const auto& [a, b] : pieces) out += std::format(",{:x}+{:x}", a, b);
    }
    // The copies: 1 to 4 ranges cut into jobs.
    count = 1 + m.below(4);
    std::vector<std::vector<u8>> froms, tos;
    for (usize i = 0; i < count; ++i) {
      const usize len = size(m, 3u << 20, 64u << 10);
      const u64 seed = m.next();
      std::vector<u8> from(len, 0);
      fill8(from, seed);
      froms.push_back(std::move(from));
      tos.emplace_back(len, u8{0});
    }
    std::vector<std::tuple<usize, usize, usize>> copies;
    for (usize i = 0; i < count; ++i)
      copies.emplace_back(reinterpret_cast<usize>(froms[i].data()), reinterpret_cast<usize>(tos[i].data()),
                          froms[i].size());
    auto jobs = sh::detail::copy_jobs(std::move(copies));
    out += std::format(" j{}", jobs.size());
    sh::wide_run(std::move(jobs));
    for (usize i = 0; i < count; ++i) out += std::format(" c{:x}:{}", fold(tos[i]), tos[i] == froms[i] ? 1 : 0);
    // Jobs of their own: each counts once.
    const usize jobs_n = 1 + m.below(40);
    std::atomic<u64> ran{0};
    std::vector<sh::Job> own;
    for (usize i = 0; i < jobs_n; ++i) own.emplace_back([&ran, i] { ran.fetch_add(u64{1} << (i % 32)); });
    sh::wide_run(std::move(own));
    out += std::format(" r{:x}", ran.load());
    std::puts(out.c_str());
  }
  return 0;
}

}  // namespace

// The mode gpu-shadow-wide; -1 for another mode.
int gpu_wide_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-shadow-wide") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
