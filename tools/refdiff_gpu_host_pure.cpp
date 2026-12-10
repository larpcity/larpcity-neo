// `refdiff gpu-host-pure <n>` (the Rust side: host.rs's pure helpers verbatim
// with the same driver): per case one of 16 groups of gpu/host_pure.h's
// helpers, with inputs at and around each branch's bounds. Never two draws of
// the Mix in one expression.
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/gpu/host_pure.h"

using namespace larp;

namespace {

namespace ho = larp::gpu::host;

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

template <class T, usize N>
T pick(Mix& m, const std::array<T, N>& v) {
  const usize i = m.below(static_cast<u32>(N));
  return v[i];
}

std::string units(std::span<const u16> v) {
  std::string s;
  for (usize i = 0; i < v.size(); ++i) {
    if (i > 0) s += '.';
    s += std::format("{:x}", v[i]);
  }
  return s;
}

const char* ob(std::optional<bool> v) { return !v ? "n" : (*v ? "t" : "f"); }

std::optional<bool> opt_bool(Mix& m) {
  const u32 s = m.below(3);
  if (s == 0) return std::nullopt;
  if (s == 1) return false;
  return true;
}

int u(bool b) { return b ? 1 : 0; }

constexpr std::array<std::string_view, 20> WS = {
    " ",  "\t",           "\n",           "\r",           "\x0b",         "\x0c",         "\xc2\x85",
    "\xc2\xa0",           "\xe1\x9a\x80", "\xe2\x80\x80", "\xe2\x80\x8a", "\xe2\x80\xa8", "\xe2\x80\xa9",
    "\xe2\x80\xaf",       "\xe2\x81\x9f", "\xe3\x80\x80", "\xe2\x80\x8b", "\xef\xbb\xbf", "\xe1\xa0\x8e",
    "\x1c"};
constexpr std::array<std::string_view, 8> NUMS = {
    "18446744073709551615", "18446744073709551616", "67108864", "67108865", "768", "0", "00000000000000000000012",
    "99999999999999999999"};
constexpr std::array<u32, 18> SIZES = {0, 1, 2, 3, 4, 8, 640, 720, 1080, 1280, 1440, 1920, 2160, 2560, 3440, 3840,
                                       5120, 7680};
constexpr std::array<std::string_view, 28> WORDS = {
    "NVIDIA",   "GeForce",  "RTX",      "5090", "5060",  "Laptop", "GPU",   "PRO",          "6000",
    "Blackwell", "blackwell", "Ada",    "ada",  "ADA",   "Adapter", "Generation", "Quadro", "quadro",
    "RTX 5000", "rtx 50",   "4070",     "Ti",   "SUPER", "RTX50",  "Ada-Lovelace", "\xc3\xa9" "Ada", "\xc3\x84" "DA",
    "rtx5000"};
constexpr std::array<std::string_view, 5> SEPS = {" ", "-", "_", "", "/"};

u32 size(Mix& m) {
  const u32 s = m.below(8);
  if (s == 0) return m.below(8000);
  if (s == 1) return 0xffff'ffffu;
  return pick(m, SIZES);
}

using Range = std::pair<usize, usize>;
std::string ranges_dbg(std::span<const Range> v) {
  std::string s = "[";
  for (usize i = 0; i < v.size(); ++i) {
    if (i > 0) s += ", ";
    s += std::format("({}, {})", v[i].first, v[i].second);
  }
  return s + "]";
}

std::string case_line(Mix& m, u64 c) {
  std::string out = std::format("{}:", c);
  const u32 kind = m.below(16);
  out += std::format(" k{}", kind);
  switch (kind) {
    case 0: {
      const u64 a = m.next();
      const u32 sel = m.below(4);
      u64 raw = 0;
      if (sel == 0) {
        raw = a;
      } else if (sel == 1) {
        raw = a & ho::REG_TOKEN_MASK;
      } else if (sel == 2) {
        const u64 n = m.below(4096);
        raw = (a & ho::REG_TOKEN_MASK) | (n << ho::REG_SHIFT);
      } else {
        const u64 n = m.below(4096);
        const u64 g = m.below(4096);
        raw = (a & ho::REG_TOKEN_MASK) | (n << ho::REG_SHIFT) | (g << ho::RETIRE_GATE_SHIFT);
      }
      out += std::format(" {:x} r{} g{} t{:x} c{:x},{:x},{:x},{:x},{:x},{:x},{:x}", raw, ho::reg_count(raw),
                         ho::retire_gate_count(raw), raw & ho::REG_TOKEN_MASK, ho::REG_ONE, ho::REG_TOKEN_MASK,
                         ho::REG_COUNT_MAX, ho::REG_COUNT_MASK, ho::RETIRE_GATE_ONE, ho::RETIRE_GATE_MAX,
                         ho::RETIRE_GATE_MASK);
      break;
    }
    case 1: {
      for (int r = 0; r < 4; ++r) {
        const u32 sel = m.below(8);
        u64 now = 0, then = 0;
        if (sel == 0) {
          now = m.next();
          then = m.next();
        } else {
          const bool big = m.below(8) == 0;
          u64 f1 = 0;
          if (big) {
            f1 = 0xffff'ffffu - m.below(4);
          } else {
            f1 = m.below(100);
          }
          const u64 df = m.below(8);
          const u64 f2 = std::min<u64>(f1 + 2 > df ? f1 + 2 - df : 0, 0xffff'ffffu);
          const bool late = m.below(8) == 0;
          u64 t1 = 0;
          if (late) {
            t1 = 0xffff'ffffu - m.below(64);
          } else {
            t1 = m.below(1u << 20);
          }
          const u64 dt = m.below(64);
          const u64 t2 = std::min<u64>(t1 + 8 > dt ? t1 + 8 - dt : 0, 0xffff'ffffu);
          now = (f1 << 32) | t1;
          then = (f2 << 32) | t2;
        }
        const u64 ms = m.below(8000);
        const u64 frames = m.below(6);
        out += std::format(" {:x}/{:x}/{}/{}={}", now, then, ms, frames, u(ho::long_ago_at(now, then, ms, frames)));
      }
      break;
    }
    case 2: {
      constexpr u64 GIB = u64{1024} * 1024 * 1024;
      for (int r = 0; r < 3; ++r) {
        u64 floor = 0;
        {
          const u32 s = m.below(6);
          if (s == 0) floor = 0;
          else if (s == 1) floor = 768;
          else if (s == 2) floor = 1;
          else if (s == 3) floor = u64{1} << 26;
          else floor = m.below(5000);
        }
        const u32 sel = m.below(8);
        u64 base = 0;
        if (sel == 0) base = 2 * GIB;
        else if (sel == 1) base = 4 * GIB;
        else if (sel == 2) base = u64{768} << 20;
        else if (sel == 3) base = floor << 20;
        else if (sel == 4) base = m.next();
        else base = floor << 20;
        u64 d = 0;
        {
          const u32 s = m.below(6);
          if (s == 0) d = base - 1;
          else if (s == 1) d = base + 1;
          else if (s == 2) d = base - (u64{1} << 20);
          else if (s == 3) d = base + (u64{1} << 20);
          else d = base;
        }
        const bool none = m.below(6) == 0;
        const std::optional<u64> avail = none ? std::nullopt : std::optional<u64>(d);
        out += std::format(" {}/{}={},{}", avail ? std::format("{:x}", *avail) : std::string("-"), floor,
                           ho::ram_idle_ms(avail), u(ho::host_ram_ok_for(avail, floor)));
      }
      break;
    }
    case 3: {
      const bool none = m.below(10) == 0;
      std::string s;
      const u32 pre = m.below(3);
      for (u32 k = 0; k < pre; ++k) s += pick(m, WS);
      const u32 sign = m.below(8);
      if (sign == 0) s += "+";
      else if (sign == 1) s += "-";
      const bool whole = m.below(4) == 0;
      if (whole) {
        s += pick(m, NUMS);
      } else {
        const u32 n = m.below(24);
        for (u32 k = 0; k < n; ++k) {
          const u32 d = m.below(10);
          s += std::to_string(d);
        }
      }
      const bool junk = m.below(10) == 0;
      if (junk) {
        usize at = m.below(static_cast<u32>(s.size()) + 1);
        while (at < s.size() && at > 0 && (static_cast<unsigned char>(s[at]) & 0xc0) == 0x80) --at;
        const std::array<std::string_view, 4> J = {"x", " ", "_", "1"};
        const std::string_view j = pick(m, J);
        s.insert(at, j);
      }
      const u32 post = m.below(3);
      for (u32 k = 0; k < post; ++k) s += pick(m, WS);
      const std::optional<std::string_view> v = none ? std::nullopt : std::optional<std::string_view>(s);
      std::string hex;
      for (const char ch : s) hex += std::format("{:02x}", static_cast<unsigned char>(ch));
      out += std::format(" {}{}={}", none ? "n" : "s", hex, ho::host_ram_floor_from(v));
      break;
    }
    case 4: {
      const auto b = opt_bool(m);
      const auto ms = opt_bool(m);
      const auto r = ho::required_shader_caps(b, ms);
      std::string v;
      if (r.kind == ho::RequiredShaderCaps::Supported) v = "S";
      else v = std::format("{}{}{}", r.kind == ho::RequiredShaderCaps::Unknown ? "U" : "R", u(r.barycentrics),
                           u(r.mesh_shaders));
      const bool x = m.below(2) == 1;
      const bool y = m.below(2) == 1;
      const bool wine = m.below(2) == 1;
      out += std::format(" {}{}={} [{}] {}{}{} [{}]", ob(b), ob(ms), v, ho::shader_cap_names(x, y), u(x), u(y), u(wine),
                         ho::shader_caps_refusal(x, y, wine));
      break;
    }
    case 5: {
      const u32 s = m.below(11);
      std::optional<i32> tier;
      switch (s) {
        case 0: break;
        case 1: tier = 0; break;
        case 2: tier = -1; break;
        case 3: tier = 9; break;
        case 4: tier = 10; break;
        case 5: tier = 11; break;
        case 6: tier = 12; break;
        case 7: tier = 99; break;
        case 8: tier = INT32_MIN; break;
        case 9: tier = INT32_MAX; break;
        default: tier = static_cast<i32>(m.next()); break;
      }
      const bool allow = m.below(2) == 1;
      const char* v = "";
      switch (ho::ray_queries(tier, allow)) {
        case ho::RayQueries::Supported: v = "S"; break;
        case ho::RayQueries::Partial: v = "P"; break;
        case ho::RayQueries::Unknown: v = "U"; break;
        case ho::RayQueries::AllowedWithout: v = "A"; break;
        case ho::RayQueries::Refused: v = "R"; break;
      }
      const i32 other = static_cast<i32>(m.next());
      const i32 t = tier.value_or(other);
      const bool wine = m.below(2) == 1;
      out += std::format(" {}/{}={} {}:{} {} [{}] [{}]", tier ? std::to_string(*tier) : std::string("-"), u(allow), v,
                         t, ho::tier_text(t), ho::EXIT_UNSUPPORTED_GPU, ho::ray_queries_refusal(t, wine),
                         ho::ray_queries_partial(wine));
      break;
    }
    case 6: {
      ho::AdapterDesc desc;
      bool z = m.below(8) == 0;
      if (!z) desc.vendor = static_cast<u32>(m.next());
      z = m.below(8) == 0;
      if (!z) desc.device = static_cast<u32>(m.next());
      desc.subsys = static_cast<u32>(m.next());
      desc.revision = m.below(256);
      const std::array<u32, 8> FLAGS = {0, 0, 0, 1, 2, 3, 4, 8};
      desc.flags = pick(m, FLAGS);
      const usize n = std::min<u32>(m.below(130), 128);
      for (usize k = 0; k < n; ++k) {
        const u32 s = m.below(8);
        u16 v = 0;
        if (s == 0) v = 0;
        else if (s == 1) v = static_cast<u16>(m.below(65536));
        else if (s == 2) v = static_cast<u16>(128 + m.below(128));
        else if (s <= 5) v = static_cast<u16>('A' + m.below(26));
        else if (s == 6) v = static_cast<u16>('a' + m.below(26));
        else v = static_cast<u16>('0' + m.below(10));
        desc.description[k] = v;
      }
      const u32 s = m.below(6);
      std::optional<std::vector<u16>> path;
      if (s == 1) {
        path.emplace();
      } else if (s == 2) {
        const u32 k = m.below(3);
        path.emplace(1, u16{0});
        for (u32 q = 0; q < k; ++q) {
          const u16 v = static_cast<u16>(m.below(128));
          path->push_back(v);
        }
      } else if (s == 3) {
        const u32 k = 1 + m.below(5);
        path.emplace();
        for (u32 q = 0; q < k; ++q) {
          const u16 v = static_cast<u16>(1 + m.below(300));
          path->push_back(v);
        }
      } else if (s >= 4) {
        const u32 k = 1 + m.below(40);
        path.emplace();
        for (u32 q = 0; q < k; ++q) {
          const u16 v = static_cast<u16>(1 + m.below(300));
          path->push_back(v);
        }
        path->push_back(0);
        const u32 more = m.below(3);
        for (u32 q = 0; q < more; ++q) {
          const u16 v = static_cast<u16>(m.below(300));
          path->push_back(v);
        }
      }
      const auto [name, used] =
          ho::adapter_identity_name(desc, path ? std::optional<std::span<const u16>>(*path) : std::nullopt);
      z = m.below(6) == 0;
      u64 driver = 0;
      if (!z) driver = m.next();
      const bool pix = m.below(2) == 1;
      const auto ident = [&](std::span<const u16> nm) {
        const auto i = ho::adapter_identity(desc, nm, driver, pix);
        if (!i) return std::string("-");
        std::string h;
        for (const u8 b : i->adapter) h += std::format("{:02x}", b);
        return std::format("{}/{:x}/{}", h, i->driver, u(i->pix));
      };
      const u32 s2 = m.below(4);
      std::vector<u16> raw;
      if (s2 == 0) {
        raw = {0};
      } else if (s2 == 1) {
        raw = {65};
      } else if (s2 == 2) {
        const u32 k = m.below(6);
        for (u32 q = 0; q < k; ++q) {
          const u16 v = static_cast<u16>(m.below(256));
          raw.push_back(v);
        }
        raw.push_back(0);
      }
      out += std::format(" {:x},{:x},{:x},{},{} [{}] [{}] {}={} {} {}", desc.vendor, desc.device, desc.subsys,
                         desc.revision, desc.flags, units(std::span<const u16>(desc.description.data(), n)),
                         path ? units(*path) : std::string("-"), units(name), u(used), ident(name), ident(raw));
      break;
    }
    case 7: {
      const u32 s = m.below(4);
      u64 bytes = 0;
      if (s == 0) {
        const u32 sh = m.below(64);
        bytes = u64{1} << sh;
      } else if (s == 1) {
        const u32 sh = m.below(64);
        bytes = m.next() >> sh;
      } else if (s == 2) {
        bytes = m.below(1u << 18);
      } else {
        const u32 sh = 16 + m.below(20);
        bytes = (u64{1} << sh) - 1;
      }
      const u32 first = m.below(1u << 20);
      const bool big = m.below(8) == 0;
      u32 skew = 0;
      if (big) {
        skew = static_cast<u32>(m.next());
      } else {
        skew = m.below(1u << 17);
      }
      const u32 i = m.below(1u << 12);
      const u32 floor = static_cast<u32>(m.next());
      const u32 d = m.below(1u << 17);
      const u32 k = floor + d - (1u << 16);
      const u32 sh = m.below(16);
      const u32 slots = 1u << sh;
      out += std::format(" {:x}={} {},{},{}={} {},{},{}={} c{:x},{:x},{:x},{}", bytes, ho::inflight_slots(bytes), first,
                         skew, i, ho::inflight_piece_from(first, skew, i), k, floor, slots,
                         u(ho::inflight_gets_slot(k, floor, slots)), ho::INFLIGHT_FETCH_BYTES, ho::INFLIGHT_SLOT,
                         ho::INFLIGHT_NONE, ho::inflight_slots(ho::INFLIGHT_FETCH_BYTES));
      break;
    }
    case 8: {
      const u32 n = m.below(12);
      std::vector<ho::LineThing> line;
      for (u32 k = 0; k < n; ++k) {
        const bool none = m.below(3) == 0;
        if (none) {
          line.emplace_back();
        } else {
          const usize q = m.below(2);
          const u64 f = m.below(20);
          line.emplace_back(std::pair<usize, u64>(q, f));
        }
      }
      const u64 c0 = m.below(20);
      const u64 c1 = m.below(20);
      out += " ";
      for (const auto& f : line) {
        if (!f) out += "-,";
        else out += std::format("{}:{},", f->first, f->second);
      }
      out += std::format(" {},{}={}", c0, c1, ho::landable(line, {c0, c1}));
      break;
    }
    case 9: {
      const u32 n = m.below(16);
      std::vector<std::tuple<usize, u32, bool>> flags;
      for (u32 k = 0; k < n; ++k) {
        const usize a = m.below(4);
        const u32 b = m.below(8);
        const bool f = m.below(2) == 1;
        flags.emplace_back(a, b, f);
      }
      const auto got = ho::flagged_pieces(flags);
      out += " ";
      for (const auto& [a, b, f] : flags) out += std::format("{}.{}.{},", a, b, u(f));
      out += " =";
      for (const auto& [a, b] : got) out += std::format("{}.{},", a, b);
      break;
    }
    case 10: {
      const u32 n = m.below(5);
      std::vector<std::vector<Range>> ranges(n);
      std::vector<ho::ClosedRanges> closed;
      out += " ";
      for (u32 q = 0; q < n; ++q) {
        const usize own = m.below(4);
        const u32 k = m.below(4);
        for (u32 r = 0; r < k; ++r) {
          const usize a = m.below(1000);
          const usize l = m.below(64);
          ranges[q].emplace_back(a, a + l);
        }
        const usize from = m.below(4);
        for (const auto& [a, b] : ranges[q]) out += std::format("{}.{}.{}.{},", own, a, b, from);
        out += ";";
        closed.push_back({from, ranges[q]});
      }
      out += " =";
      for (const auto& [o, a, b] : ho::closed_in_line(closed)) out += std::format("{}.{}.{},", o, a, b);
      break;
    }
    case 11: {
      constexpr std::array<Range, 6> POOL = {Range{4, 8}, Range{12, 16}, Range{20, 24}, Range{0, 4}, Range{4, 12},
                                             Range{8, 8}};
      const u32 nb = m.below(5);
      std::vector<Range> back;
      for (u32 k = 0; k < nb; ++k) back.push_back(pick(m, POOL));
      const u32 nr = m.below(6);
      std::vector<Range> ranges;
      for (u32 k = 0; k < nr; ++k) ranges.push_back(pick(m, POOL));
      ho::ReleaseRanges merged(back);
      std::vector<Range> dups;
      ho::merge_release_ranges(merged, ranges, [&](Range r) { dups.push_back(r); });
      out += std::format(" {} {} ={} {} {}", ranges_dbg(back), ranges_dbg(ranges), u(merged.is_owned()),
                         ranges_dbg(merged.view()), ranges_dbg(dups));
      break;
    }
    case 12: {
      for (int r = 0; r < 4; ++r) {
        const bool wide = m.below(8) == 0;
        i32 f = 0;
        if (wide) {
          f = static_cast<i32>(m.next());
        } else {
          f = static_cast<i32>(m.below(140));
        }
        const auto g = ho::swap_format(f);
        out += std::format(" {}={}", f, g ? std::to_string(*g) : std::string("-"));
      }
      const bool ready = m.below(2) == 1;
      const u32 n = m.below(5);
      out += std::format(" {}{}={} {}", u(ready), n, ho::buffers(ready, n), ho::BUFFERS);
      break;
    }
    case 13: {
      const u32 ow = size(m);
      const u32 oh = size(m);
      const bool near = m.below(2) == 1;
      u32 cw = 0, ch = 0;
      if (near) {
        const u32 a = m.below(3);
        const u32 b = m.below(3);
        cw = ow + a - 1;
        ch = oh + b - 1;
      } else {
        cw = size(m);
        ch = size(m);
      }
      const auto d = ho::downscaled({ow, oh}, {cw, ch});
      const auto w = ho::oversized_generation_warning({ow, oh}, {cw, ch});
      out += std::format(" {}x{} {}x{} {} [{}]", ow, oh, cw, ch,
                         d ? std::format("{:x},{:x},{:x}", std::bit_cast<u64>(d->kept_width),
                                         std::bit_cast<u64>(d->kept_height), std::bit_cast<u64>(d->surplus))
                           : std::string("-"),
                         w ? *w : std::string("-"));
      break;
    }
    case 14: {
      const bool low = m.below(2) == 1;
      const u32 a = static_cast<u32>(m.next());
      const u32 state = low ? (a & 0x00ff'ffffu) : a;
      const u32 flags = m.below(16);
      const u64 umd = m.next();
      const u32 s = m.below(4);
      u64 va = 0;
      if (s == 0) {
        va = m.next();
      } else if (s == 1) {
        const u64 r = m.next();
        va = (u64{1} << 47) | (r & ((u64{1} << 47) - 1));
      } else if (s == 2) {
        const u64 r = m.next();
        va = 0xffff'8000'0000'0000ull | (r & ((u64{1} << 47) - 1));
      } else {
        va = m.next() >> 16;
      }
      const u32 nw = 1 + m.below(6);
      std::string d;
      for (u32 w = 0; w < nw; ++w) {
        if (w > 0) d += pick(m, SEPS);
        d += pick(m, WORDS);
      }
      const auto se = ho::sign_extended_fault(va);
      out += std::format(" {:x}={:x},{:x} {} {:x}={} {:x}={} [{}]={} c{:x},{:x}", state, ho::use_class(state),
                         ho::legal_for(flags, state), flags, umd, ho::nvidia_driver_version_from_umd(umd), va,
                         se ? std::format("{:x}", *se) : std::string("-"), d, u(ho::is_nvidia_blackwell_description(d)),
                         ho::WRITE_STATES, ho::TEXTURE_READ);
      break;
    }
    default: {
      u32 sh = m.below(64);
      const u64 start = (m.next() >> 1) >> sh;
      sh = 2 + m.below(62);
      const u64 bytes = m.next() >> sh;
      const u64 end = start + bytes;
      const u32 s = m.below(4);
      u64 va = 0;
      if (s == 0) {
        const u64 d = m.below(1u << 20);
        va = start > d ? start - d : 0;
      } else if (s == 1) {
        const u64 d = m.next() >> 1;
        va = start + d % std::max<u64>(bytes, 1);
      } else if (s == 2) {
        const u64 d = m.below(1u << 20);
        va = end + d;
      } else {
        va = m.next() >> 1;
      }
      const usize n = m.below(30);
      std::vector<i32> history;
      for (usize k = 0; k < n; ++k) {
        const u32 s2 = m.below(10);
        i32 op = 0;
        if (s2 <= 1) op = 0;
        else if (s2 == 2) op = 15;
        else op = static_cast<i32>(m.below(20));
        history.push_back(op);
      }
      const usize done = m.below(static_cast<u32>(n) + 1);
      const u32 k = m.below(6);
      std::vector<std::pair<u32, std::string>> markers;
      for (u32 q = 0; q < k; ++q) {
        const u32 at = m.below(static_cast<u32>(n) + 2);
        const u32 t = m.below(100);
        markers.emplace_back(at, std::format("m{}", t));
      }
      out += std::format(" {:x}+{:x}@{:x}=[{}] ", start, bytes, va, ho::fault_in(va, {start, bytes}));
      for (const i32 op : history) out += std::format("{},", op);
      for (const auto& [at, t] : markers) out += std::format(" {}:{}", at, t);
      out += std::format(" @{}=[{}]", done, ho::in_flight(history, markers, done));
      break;
    }
  }
  return out;
}

int cases(u64 n) {
  Mix m{0x4057'9e7eull};
  std::string text;
  for (u64 c = 0; c < n; ++c) {
    text += case_line(m, c);
    text += '\n';
  }
  std::fwrite(text.data(), 1, text.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_pure_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-pure") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
