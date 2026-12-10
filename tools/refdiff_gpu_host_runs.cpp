// `refdiff gpu-host-runs <n>` (the Rust side: host.rs's `Spans`,
// `ordered_copies`, `copy_runs_core` and host/copy_stream.rs verbatim, with
// the same driver): per case up to 80 copies of one of four kinds (random,
// ordered per destination, a repeated pattern, near the top of the address
// space), their runs, then copy_stream's prepare + emit without batching and,
// when no copy is empty, with batching (an empty copy can tie on the batch
// sort's key, whose order the Rust's unstable sort leaves unspecified).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <tuple>
#include <vector>

#include "larp/gpu/host_copies.h"

using namespace larp;

namespace {

namespace ho = larp::gpu::host;
namespace cs = larp::gpu::host::copy_stream;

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

std::string case_line(Mix& m, u64 c) {
  std::string out = std::format("{}:", c);
  const u32 kind = m.below(4);
  const bool big = m.below(4) == 0;
  usize n = 0;
  if (big) {
    const u32 k = m.below(64);
    n = 16 + usize{k};
  } else {
    n = m.below(40);
  }
  const bool many = m.below(6) == 0;
  u32 bufs = 0;
  if (many) {
    const u32 k = m.below(6);
    bufs = 6 + k;
  } else {
    const u32 k = m.below(5);
    bufs = 1 + k;
  }
  u64 pos[16]{};
  u64 offpos[4]{};
  std::vector<cs::Info> v;
  v.reserve(n);
  for (usize i = 0; i < n; ++i) {
    usize to = 1 + usize{m.below(bufs)};
    u64 at = 0;
    u64 len = 0;
    switch (kind) {
      case 0: {
        at = m.below(64);
        const bool empty = m.below(20) == 0;
        if (empty) {
          len = 0;
        } else {
          len = 1 + u64{m.below(16)};
        }
        break;
      }
      case 1: {
        len = 1 + u64{m.below(8)};
        const u64 gap = m.below(3);
        const bool wild = m.below(16) == 0;
        if (wild) {
          at = m.below(64);
        } else {
          at = pos[to] + gap;
        }
        pos[to] = at + len;
        break;
      }
      case 2: {
        const u32 pick = m.below(4);
        if (pick == 0 || pick == 1) {
          at = 12;
          len = 7;
        } else if (pick == 2) {
          at = 19;
          len = 7;
        } else {
          at = 10 + u64{m.below(12)};
          len = m.below(9);
        }
        break;
      }
      default: {
        const u64 below_top = m.below(64);
        at = ~u64{0} - below_top;
        const u64 room = ~u64{0} - at;
        len = m.below(static_cast<u32>(std::min<u64>(room, 16)) + 1);
        break;
      }
    }
    if (kind == 2) to = 1 + (to % 2);
    const usize src = m.below(3);
    u64 off = 0;
    if (kind == 1) {
      const bool skip = m.below(4) == 0;
      const u64 o = offpos[src] + (skip ? 1 : 0);
      offpos[src] = o + len;
      off = o;
    } else {
      off = m.below(128);
    }
    const usize cls = m.below(2);
    v.push_back(cs::Info{to, src, at, off, len, cls});
  }
  out += std::format(" k{} n{} r", kind, n);
  auto get3 = [&](usize i) { return std::tuple{v[i].dst, v[i].at, v[i].len}; };
  const auto runs = ho::copy_runs_core(v.size(), get3);
  for (const auto& run : runs) {
    out += "[";
    for (usize j = 0; j < run.size(); ++j) {
      if (j > 0) out += ",";
      out += std::format("{}", run[j]);
    }
    out += "]";
  }
  bool empty = false;
  for (const auto& c2 : v)
    if (c2.len == 0) empty = true;
  for (const bool batch : {false, true}) {
    if (batch && empty) {
      out += " s1-";
      continue;
    }
    auto info = [&](usize i) { return v[i]; };
    auto p = cs::prepare(v.size(), info, [&] { return ho::copy_runs_core(v.size(), get3); });
    const bool direct = p.direct.has_value();
    out += std::format(" s{}{}{}", batch ? 1 : 0, direct ? "d" : "i", p.len());
    for (usize k = 0; k < p.len(); ++k) {
      out += "{";
      p.emit(k, info, batch, [&](usize i, u64 b) { out += std::format("({},{})", i, b); });
      out += "}";
    }
  }
  return out;
}

int cases(u64 n) {
  Mix m{0x4057'c0de};
  std::string text;
  for (u64 c = 0; c < n; ++c) {
    text += case_line(m, c);
    text += "\n";
  }
  std::fwrite(text.data(), 1, text.size(), stdout);
  return 0;
}

}  // namespace

// The mode gpu-host-runs; -1 for another mode.
int gpu_host_runs_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-runs") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
