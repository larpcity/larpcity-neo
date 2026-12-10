// overlay/panels.rs, overlay/perf.rs and overlay/painted*: the settings of
// the panels, the performance panel's sizes, its medium panel of text and
// its small painted one.
#include "larp/gpu/overlay_perf.h"

#include <windows.h>
#include <intrin.h>
#include <psapi.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>

#include "env_win.h"
#include "larp/core/switch.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/present_hooks.h"

namespace larp::gpu::overlay {

namespace {

using Clock = std::chrono::steady_clock;
constexpr auto kRelaxed = std::memory_order_relaxed;

std::string_view trimmed(std::string_view v) { return switches::detail::trimmed(v); }

// str::parse::<u32> (digits, with one `+` in front allowed).
std::optional<u32> parse_u32(std::string_view v) {
  if (v.starts_with('+')) v.remove_prefix(1);
  if (v.empty()) return std::nullopt;
  u64 n = 0;
  for (const char c : v) {
    if (c < '0' || c > '9') return std::nullopt;
    n = n * 10 + static_cast<u64>(c - '0');
    if (n > 0xffff'ffffull) return std::nullopt;
  }
  return static_cast<u32>(n);
}

// A setting's own environment variable (LARP_<KEY>), unless it is blank.
std::optional<std::string> var(std::string_view key) {
  std::wstring name = L"LARP_";
  for (const char c : key) name += static_cast<wchar_t>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c);
  auto v = env::var(name.c_str());
  if (v && trimmed(*v).empty()) return std::nullopt;
  return v;
}

// A float as Rust's `{:.N}` prints it.
std::string fixed(f64 v, int decimals) {
  if (std::isnan(v)) return "NaN";
  return std::format("{:.{}f}", v, decimals);
}
std::string fixed(f32 v, int decimals) {
  if (std::isnan(v)) return "NaN";
  return std::format("{:.{}f}", v, decimals);
}

// Duration::as_secs_f32 and as_secs_f64.
f32 secs_f32(Clock::duration d) {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
  return static_cast<f32>(ns / 1'000'000'000) + static_cast<f32>(ns % 1'000'000'000) / 1e9f;
}
f64 secs_f64(Clock::duration d) {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
  return static_cast<f64>(ns / 1'000'000'000) + static_cast<f64>(ns % 1'000'000'000) / 1e9;
}

u32 to_u32(f32 v) noexcept {
  if (!(v > 0.0f)) return 0;
  if (v >= 4294967296.0f) return 0xffff'ffffu;
  return static_cast<u32>(v);
}
u8 to_u8(f32 v) noexcept {
  if (!(v > 0.0f)) return 0;
  if (v >= 255.0f) return 255;
  return static_cast<u8>(v);
}
i32 to_i32(f32 v) noexcept {
  if (std::isnan(v)) return 0;
  if (v >= 2147483648.0f) return 0x7fff'ffff;
  if (v <= -2147483648.0f) return static_cast<i32>(0x8000'0000u);
  return static_cast<i32>(v);
}

}  // namespace

// ---------------------------------------------------------------- panels

namespace panels {

namespace {
constexpr u32 kUnread = 0xffff'ffffu;
std::atomic<u32> g_hidden{kUnread};
std::atomic<u8> g_corner{0xff};
std::atomic<u8> g_opacity{0xff};
std::atomic<u8> g_colour{0xff};
std::atomic<u8> g_scale{0xff};

u8 colour_of(std::string_view value) noexcept {
  const std::string_view wanted = trimmed(value);
  for (usize i = 0; i < kColours.size(); ++i)
    if (kColours[i].first == wanted) return static_cast<u8>(i);
  return 0;
}

u32 hidden() {
  const u32 h = g_hidden.load(std::memory_order_acquire);
  if (h != kUnread) return h;
  u32 read = 0;
  for (const auto& [part, key] : kParts) {
    const auto v = var(key);
    if (v && detail::off(*v)) read |= 1u << static_cast<u32>(part);
  }
  u32 unread = kUnread;
  g_hidden.compare_exchange_strong(unread, read, std::memory_order_acq_rel, std::memory_order_acquire);
  return g_hidden.load(std::memory_order_acquire);
}
}  // namespace

Corners background() {
  u8 i = g_colour.load(kRelaxed);
  if (i == 0xff) {
    i = colour_of(var("panel_color").value_or(std::string()));
    g_colour.store(i, kRelaxed);
  }
  return kColours[std::min<usize>(i, kColours.size() - 1)].second;
}

bool shows(Part part) { return (hidden() & (1u << static_cast<u32>(part))) == 0; }

std::pair<bool, bool> sides() {
  u8 c = g_corner.load(kRelaxed);
  if (c == 0xff) {
    c = detail::corner_of(var("panel_corner").value_or(std::string()));
    g_corner.store(c, kRelaxed);
  }
  return {(c & 1) != 0, (c & 2) != 0};
}

f32 opacity() {
  u8 p = g_opacity.load(kRelaxed);
  if (p == 0xff) {
    const auto v = var("panel_opacity");
    p = v ? detail::opacity_of(*v) : u8{50};
    g_opacity.store(p, kRelaxed);
  }
  return static_cast<f32>(p) / 100.0f;
}

f32 scale() {
  u8 p = g_scale.load(kRelaxed);
  if (p == 0xff) {
    const auto v = var("panel_scale");
    p = v ? detail::scale_of(*v) : u8{100};
    g_scale.store(p, kRelaxed);
  }
  return static_cast<f32>(p) / 100.0f;
}

bool set(std::string_view key, std::string_view value) {
  if (key == "panel_corner") {
    g_corner.store(detail::corner_of(value), kRelaxed);
  } else if (key == "panel_opacity") {
    g_opacity.store(detail::opacity_of(value), kRelaxed);
  } else if (key == "panel_scale") {
    g_scale.store(detail::scale_of(value), kRelaxed);
  } else if (key == "panel_color") {
    g_colour.store(colour_of(value), kRelaxed);
  } else {
    const auto part = std::ranges::find_if(kParts, [&](const auto& p) { return p.second == key; });
    if (part == kParts.end()) return false;
    const u32 bit = 1u << static_cast<u32>(part->first);
    u32 now = hidden();
    g_hidden.compare_exchange_strong(now, detail::off(value) ? now | bit : now & ~bit, std::memory_order_acq_rel,
                                     std::memory_order_acquire);
  }
  return true;
}

std::pair<u32, u32> place(std::pair<u32, u32> size, std::pair<u32, u32> output, u32 margin) {
  const auto [right, bottom] = sides();
  return detail::place_at(size, output, margin, right, bottom);
}

namespace detail {

u8 corner_of(std::string_view value) noexcept {
  const std::string_view v = trimmed(value);
  if (v == "top-right" || v == "right") return 1;
  if (v == "bottom-left") return 2;
  if (v == "bottom-right") return 3;
  return 0;
}

u8 opacity_of(std::string_view value) noexcept {
  const auto p = parse_u32(trimmed(value));
  return p ? static_cast<u8>(std::min<u32>(*p, 100)) : u8{50};
}

u8 scale_of(std::string_view value) noexcept {
  const auto p = parse_u32(trimmed(value));
  return p ? static_cast<u8>(std::clamp<u32>(*p, 50, 200)) : u8{100};
}

bool off(std::string_view value) noexcept {
  const std::string_view v = trimmed(value);
  return v == "0" || v == "off" || v == "false";
}

std::pair<u32, u32> place_at(std::pair<u32, u32> size, std::pair<u32, u32> output, u32 margin, bool right,
                             bool bottom) noexcept {
  const auto sub = [](u32 a, u32 b) { return a > b ? a - b : 0; };
  const u32 room_x = sub(output.first, size.first), room_y = sub(output.second, size.second);
  return {right ? sub(room_x, margin) : std::min(margin, room_x), bottom ? sub(room_y, margin) : std::min(margin, room_y)};
}

void reset() {
  g_hidden.store(kUnread, kRelaxed);
  g_corner.store(0xff, kRelaxed);
  g_opacity.store(0xff, kRelaxed);
  g_colour.store(0xff, kRelaxed);
  g_scale.store(0xff, kRelaxed);
}

}  // namespace detail

}  // namespace panels

// ------------------------------------------------------------------ perf

namespace perf {

namespace {

constexpr u32 kUnread = 0xffff'ffffu;
// How many times the key has been pressed, from the size the run started at.
std::atomic<u32> g_toggles{kUnread};
std::atomic<bool> g_held{false};
// The presents so far.
std::atomic<u64> g_presents{0};
// The card's last second, as f32 bits (NaN: not known).
std::atomic<u32> g_busy{0xffff'ffffu};
std::atomic<u32> g_copied{0xffff'ffffu};

u32 toggles() {
  const u32 t = g_toggles.load(std::memory_order_acquire);
  if (t != kUnread) return t;
  const Size start = detail::start_size(env::var(L"LARP_PERF_OVERLAY").value_or(std::string()));
  u32 unread = kUnread;
  g_toggles.compare_exchange_strong(unread, static_cast<u32>(start), std::memory_order_acq_rel,
                                    std::memory_order_acquire);
  return g_toggles.load(std::memory_order_acquire);
}

// Each round of three presses is one session; the start size counts as the
// first round's.
u32 session(u32 t) { return t / 3; }

// f32::total_cmp, descending.
bool total_greater(f32 a, f32 b) noexcept {
  const auto key = [](f32 v) {
    const i32 bits = std::bit_cast<i32>(v);
    return bits ^ static_cast<i32>(static_cast<u32>(bits >> 31) >> 1);
  };
  return key(a) > key(b);
}

// ------------------------------------------------ the small, painted one

constexpr std::array<u8, 3> kWhite = {255, 255, 255};
constexpr std::array<u8, 3> kLabel = {213, 162, 212};
constexpr std::array<u8, 3> kCyan = {253, 116, 175};

// Figures are drawn this much larger than the size asked.
constexpr f32 kFigures = 1.18f;

enum class Face : u8 { Plain, Names };
const wchar_t* face_name(Face face) { return face == Face::Plain ? L"Verdana" : L"Bahnschrift SemiBold Condensed"; }

bool is_digit(wchar_t unit) { return unit >= L'0' && unit <= L'9'; }

// Whether a text's figures are set in cells of one width.
bool tabular(i32 weight, std::wstring_view wide) {
  if (weight != 600) return false;
  bool digit = false;
  for (const wchar_t u : wide) {
    if (u >= 0xD800 && u < 0xE000) return false;
    digit = digit || is_digit(u);
  }
  return digit;
}

struct Mask {
  u32 w = 0;
  u32 h = 0;
  std::vector<u8> cover;
};

// A thread's GDI: a memory DC with a DIB of its own, the fonts made, and the
// texts drawn so far.
struct Gdi {
  HDC dc = nullptr;
  u8* bits = nullptr;
  HBITMAP bitmap = nullptr;
  u32 bw = 4096;
  u32 bh = 512;
  std::vector<std::pair<std::tuple<Face, u32, i32>, HFONT>> fonts;
  Face face = Face::Plain;
  std::map<Face, bool> found;
  std::map<std::tuple<Face, u32, i32, std::string>, std::shared_ptr<const Mask>> cache;

  Gdi() {
    dc = CreateCompatibleDC(nullptr);
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = static_cast<LONG>(bw);
    bi.bmiHeader.biHeight = -static_cast<LONG>(bh);
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    void* mem = nullptr;
    bitmap = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &mem, nullptr, 0);
    bits = static_cast<u8*>(mem);
    SelectObject(dc, bitmap);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, 0x00FF'FFFF);
  }
  Gdi(const Gdi&) = delete;
  Gdi& operator=(const Gdi&) = delete;
  ~Gdi() {
    // The DC first, so that nothing of ours is selected into a live one.
    DeleteDC(dc);
    DeleteObject(bitmap);
    for (const auto& f : fonts) DeleteObject(f.second);
  }

  void font(f32 size, i32 weight) {
    const std::tuple<Face, u32, i32> key{face, to_u32(std::round(size)), weight};
    HFONT f = nullptr;
    const auto have = std::ranges::find_if(fonts, [&](const auto& e) { return e.first == key; });
    if (have != fonts.end()) {
      f = have->second;
    } else {
      f = CreateFontW(-static_cast<int>(std::get<1>(key)), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, OUT_TT_PRECIS,
                      CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, VARIABLE_PITCH | FF_SWISS, face_name(face));
      fonts.emplace_back(key, f);
    }
    SelectObject(dc, f);
  }

  // The face texts are drawn in: `wanted` if the system has it, else the
  // plain one.
  void choose(Face wanted) {
    if (wanted != Face::Plain && !found.contains(wanted)) {
      face = wanted;
      font(20.0f, 400);
      wchar_t name[64] = {};
      const int n = GetTextFaceW(dc, 64, name);
      std::wstring_view got(name, static_cast<usize>(std::clamp(n, 0, 64)));
      while (!got.empty() && got.back() == L'\0') got.remove_suffix(1);
      found[wanted] = got == face_name(wanted);
    }
    const auto here = found.find(wanted);
    face = here != found.end() && here->second ? wanted : Face::Plain;
  }

  u32 times(f32 size) const { return std::clamp<u32>(bh / (to_u32(std::max(std::round(size), 1.0f)) * 2), 1, 4); }

  // Where each character of a text with figures stands, every figure in a
  // cell as wide as the widest, and the text's width.
  std::pair<std::vector<int>, u32> places(std::wstring_view wide) const {
    const auto width = [&](wchar_t unit) {
      SIZE sz{};
      GetTextExtentPoint32W(dc, &unit, 1, &sz);
      return std::max<int>(sz.cx, 0);
    };
    int cell = 0;
    for (wchar_t d = L'0'; d <= L'9'; ++d) cell = std::max(cell, width(d));
    int x = 0;
    std::vector<int> at;
    at.reserve(wide.size());
    for (const wchar_t unit : wide) {
      const int own = width(unit);
      const int room = is_digit(unit) ? cell : own;
      at.push_back(x + (room - own) / 2);
      x += room;
    }
    return {std::move(at), static_cast<u32>(std::max(x, 0))};
  }

  std::optional<Mask> draw(f32 size, i32 weight, std::string_view text) {
    if (dc == nullptr || bits == nullptr || text.empty()) return std::nullopt;
    const u32 t = times(size);
    font(std::round(size) * static_cast<f32>(t), weight);
    std::wstring wide;
    for (const char32_t c : overlay::detail::chars(text)) {
      if (c >= 0x10000) {
        const u32 v = static_cast<u32>(c) - 0x10000;
        wide += static_cast<wchar_t>(0xD800 + (v >> 10));
        wide += static_cast<wchar_t>(0xDC00 + (v & 0x3FF));
      } else {
        wide += static_cast<wchar_t>(c);
      }
    }
    SIZE sz{};
    GetTextExtentPoint32W(dc, wide.data(), static_cast<int>(wide.size()), &sz);
    std::optional<std::pair<std::vector<int>, u32>> placed;
    if (face == Face::Plain && tabular(weight, wide)) placed = places(wide);
    if (placed) sz.cx = static_cast<LONG>(placed->second);
    // The picture's size once brought down (a little room right and under
    // for what reaches past the text's own), and the large one that gives it.
    const auto div_ceil = [](u32 a, u32 b) { return (a + b - 1) / b; };
    const u32 w = std::min(div_ceil(static_cast<u32>(std::max<LONG>(sz.cx, 1)), t) + 4, bw / t);
    const u32 h = std::min(div_ceil(static_cast<u32>(std::max<LONG>(sz.cy, 1)), t) + 2, bh / t);
    const u32 lw = w * t, lh = h * t;
    for (u32 row = 0; row < lh; ++row) std::memset(bits + usize{row} * bw * 4, 0, usize{lw} * 4);
    if (placed) {
      for (usize i = 0; i < wide.size(); ++i) TextOutW(dc, placed->first[i], 0, &wide[i], 1);
    } else {
      TextOutW(dc, 0, 0, wide.data(), static_cast<int>(wide.size()));
    }
    GdiFlush();
    std::vector<u32> sum(usize{w} * h, 0);
    for (u32 row = 0; row < lh; ++row) {
      for (u32 col = 0; col < lw; ++col) {
        const u8* p = bits + (usize{row} * bw + col) * 4;
        sum[usize{row / t} * w + col / t] += std::max({p[0], p[1], p[2]});
      }
    }
    // (Thin strokes averaged down look faint: lifted a little.)
    const f32 whole = static_cast<f32>(t * t * 255);
    Mask mask{w, h, {}};
    mask.cover.reserve(sum.size());
    for (const u32 v : sum)
      mask.cover.push_back(to_u8(std::round(std::pow(static_cast<f32>(v) / whole, 0.8f) * 255.0f)));
    return mask;
  }

  std::shared_ptr<const Mask> cached(f32 size, i32 weight, std::string_view text) {
    const std::tuple<Face, u32, i32, std::string> key{face, to_u32(std::round(size * 4.0f)), weight, std::string(text)};
    if (const auto hit = cache.find(key); hit != cache.end()) return hit->second;
    if (cache.size() > 2000) cache.clear();
    auto drawn = draw(size, weight, text);
    if (!drawn) return nullptr;
    auto made = std::make_shared<const Mask>(std::move(*drawn));
    cache.emplace(key, made);
    return made;
  }
};

Gdi& gdi() {
  thread_local Gdi g;
  return g;
}

// A picture being painted: premultiplied RGBA.
struct Painting {
  u32 w = 0;
  u32 h = 0;
  std::vector<u8> px;
  Face face = Face::Plain;
  f32 k = 1.0f;

  Painting(u32 width, u32 height) : w(width), h(height), px(usize{width} * height * 4, 0) {}

  void put(int x, int y, std::array<u8, 3> c, f32 alpha) {
    if (x < 0 || y < 0 || x >= static_cast<int>(w) || y >= static_cast<int>(h) || !(alpha > 0.0f)) return;
    const f32 a = alpha < 1.0f ? alpha : 1.0f;
    u8* p = px.data() + (usize{static_cast<u32>(y)} * w + static_cast<u32>(x)) * 4;
    const f32 keep = 1.0f - a;
    p[0] = to_u8(std::round(static_cast<f32>(c[0]) * a + static_cast<f32>(p[0]) * keep));
    p[1] = to_u8(std::round(static_cast<f32>(c[1]) * a + static_cast<f32>(p[1]) * keep));
    p[2] = to_u8(std::round(static_cast<f32>(c[2]) * a + static_cast<f32>(p[2]) * keep));
    p[3] = to_u8(std::round(255.0f * a + static_cast<f32>(p[3]) * keep));
  }

  // Draws `text` with its left at `x` and its top at `y`; its width.
  f32 text(f32 x, f32 y, f32 size, i32 weight, std::array<u8, 3> color, f32 alpha, std::string_view said) {
    // (Bahnschrift's condensed figures look smaller than Verdana's labels at one size.)
    if (weight >= 600 && size <= 18.0f * k) size *= kFigures;
    Gdi& g = gdi();
    // (As the settings menu: figures and headings in Bahnschrift, the rest in Verdana.)
    const Face wanted = weight >= 600 ? Face::Names : face;
    g.choose(wanted);
    const auto found = g.cached(size, weight, said);
    if (!found) return 0.0f;
    const int x0 = to_i32(std::round(x));
    // (Bahnschrift's letters sit higher in their cell.)
    const auto here = g.found.find(wanted);
    const bool narrow = wanted != Face::Plain && here != g.found.end() && here->second;
    const f32 lower = narrow ? size * 0.08f : 0.0f;
    const int y0 = to_i32(std::round(y + lower));
    // A dark halo first (below and to the right, and a lighter one on the
    // other sides), so that small text reads over a bright picture and over
    // a grey one.
    const int off = to_i32(std::max(std::round(size / 14.0f), 1.0f));
    struct Pass {
      int dx, dy;
      std::array<u8, 3> c;
      f32 a;
    };
    const Pass passes[6] = {
        {off, off, {0, 0, 0}, 0.80f * alpha}, {off, 0, {0, 0, 0}, 0.55f * alpha}, {0, off, {0, 0, 0}, 0.55f * alpha},
        {-off, 0, {0, 0, 0}, 0.30f * alpha},  {0, -off, {0, 0, 0}, 0.30f * alpha}, {0, 0, color, alpha},
    };
    for (const Pass& pass : passes) {
      for (u32 yy = 0; yy < found->h; ++yy) {
        for (u32 xx = 0; xx < found->w; ++xx) {
          const u8 m = found->cover[usize{yy} * found->w + xx];
          if (m > 0)
            put(x0 + static_cast<int>(xx) + pass.dx, y0 + static_cast<int>(yy) + pass.dy, pass.c,
                pass.a * static_cast<f32>(m) / 255.0f);
        }
      }
    }
    return static_cast<f32>(found->w);
  }
};

// The newest snapshot for the painting thread.
struct Mailbox {
  std::mutex lock;
  std::condition_variable ready;
  std::optional<detail::Snapshot> newest;
  bool closed = false;
};

constexpr f64 kEveryMs = 500.0;
constexpr f64 kMinuteMs = 60'000.0;
constexpr f64 kWarmMs = 2000.0;
constexpr f64 kMinRateMs = 100.0;

// The output the small panel was last asked to paint for (0: none yet).
std::atomic<u64> g_output{0};

std::pair<u32, u32> output() {
  const u64 v = g_output.load(kRelaxed);
  return v == 0 ? std::pair<u32, u32>{1920, 1080} : std::pair<u32, u32>{static_cast<u32>(v >> 32), static_cast<u32>(v)};
}

// The small panel's record of the title's frames.
struct Recorder {
  Clock::time_point start;
  // The last minute's frames: when (ms since `start`) and how long (ms).
  std::deque<std::pair<f64, f32>> minute;
  // The presents and the time at the last paint, and the frames since.
  u64 presents0 = 0;
  f64 at0 = 0.0;
  u32 frames = 0;
  f64 last_paint = -1e9;
  std::optional<Clock::time_point> last_frame;
  std::shared_ptr<Mailbox> to_paint;

  ~Recorder() {
    if (!to_paint) return;
    {
      const std::lock_guard guard(to_paint->lock);
      to_paint->closed = true;
    }
    to_paint->ready.notify_all();
  }

  detail::Snapshot snapshot(f64 now, u64 presents) {
    const f64 secs = std::max((now - at0) / 1000.0, 0.001);
    std::vector<f32> times;
    times.reserve(minute.size());
    for (const auto& f : minute) times.push_back(f.second);
    const detail::Snapshot s = detail::snapshot_of(frames, presents - presents0, secs, times, detail::generation(),
                                                   output().second);
    presents0 = presents;
    at0 = now;
    frames = 0;
    return s;
  }
};

std::mutex g_recorder_lock;
std::unique_ptr<Recorder> g_recorder;

Painter shows(std::shared_ptr<const Painted> strip) {
  const auto painted_for = output();
  return std::make_shared<const std::function<std::optional<Painted>(u32, u32)>>(
      [strip = std::move(strip), painted_for](u32 w, u32 h) -> std::optional<Painted> {
        g_output.store((u64{w} << 32) | u64{h}, kRelaxed);
        // (Whether it fits is the overlay's to say, once squeezed as the picture is.)
        if (std::pair{w, h} == painted_for && strip->height > 0) return *strip;
        return std::nullopt;
      });
}

void paint_loop(std::shared_ptr<Mailbox> from) {
  for (;;) {
    detail::Snapshot s;
    {
      std::unique_lock held(from->lock);
      from->ready.wait(held, [&] { return from->newest.has_value() || from->closed; });
      if (!from->newest) return;
      s = *from->newest;
      from->newest.reset();
    }
    {
      const std::lock_guard guard(g_recorder_lock);
      if (!g_recorder) continue;
    }
    detail::Canvas canvas = detail::paint_small(s, s.height);
    detail::shade(canvas.px, canvas.w, panels::background(), 0.9f * panels::opacity());
    auto strip = std::make_shared<Painted>();
    strip->width = canvas.w;
    strip->height = canvas.h;
    strip->pixels = detail::straight(canvas.px);
    // Under the record's lock, which a change of size takes: a picture made
    // as the panel is hidden is not shown after.
    const std::lock_guard guard(g_recorder_lock);
    if (g_recorder && size() == Size::Small) show_painted_in_corner(shows(std::move(strip)));
  }
}

std::shared_ptr<Mailbox> painter() {
  auto box = std::make_shared<Mailbox>();
  std::thread([box] {
    SetThreadDescription(GetCurrentThread(), L"larp-perf-panel");
    paint_loop(box);
  }).detach();
  return box;
}

// The title presented a frame while the small panel shows.
void painted_frame(u64 presents) {
  const std::lock_guard guard(g_recorder_lock);
  // The size is read again under the lock that hiding the panel takes: a
  // present that read it before F9 turned the panel off must not make a
  // record (and a thread) anew.
  if (size() != Size::Small) return;
  if (!g_recorder) {
    g_recorder = std::make_unique<Recorder>();
    g_recorder->start = Clock::now();
    g_recorder->presents0 = presents;
    g_recorder->to_paint = painter();
  }
  Recorder& r = *g_recorder;
  const Clock::time_point at = Clock::now();
  const f64 now = secs_f64(at - r.start) * 1000.0;
  // (The time since the last frame: none at the first.)
  const f32 ms = r.last_frame ? secs_f32(at - *r.last_frame) * 1000.0f : 0.0f;
  r.last_frame = at;
  r.frames += 1;
  if (ms > 0.0f && now >= kWarmMs) {
    r.minute.emplace_back(now, ms);
    while (!r.minute.empty() && now - r.minute.front().first > kMinuteMs) r.minute.pop_front();
  }
  // (Not at the first frames: a rate over a few milliseconds is not one.)
  if (now - r.last_paint < kEveryMs || now - r.at0 < kMinRateMs) return;
  r.last_paint = now;
  const detail::Snapshot snapshot = r.snapshot(now, presents);
  {
    const std::lock_guard box(r.to_paint->lock);
    r.to_paint->newest = snapshot;
  }
  r.to_paint->ready.notify_one();
}

// The size changed: what the painting thread paints for the size left is
// not shown after this.
void painted_sized(Size size) {
  const std::lock_guard guard(g_recorder_lock);
  if (size != Size::Small) g_recorder.reset();
  if (size == Size::Off) hide_corner();
}

// ------------------------------------------------- the medium one, of text

constexpr u16 kColumns = 30;
// The frames in the graph: one bar to three pixels, four bars a column.
usize graph(u16 columns) { return usize{columns} * 4; }
constexpr std::chrono::milliseconds kRefresh{250};
constexpr f32 kRateOverMs = 1000.0f;
constexpr f32 kLowsOverMs = 60'000.0f;
constexpr usize kPresentSamples = 5;

struct Sampler {
  u32 session = 0;
  Clock::time_point last;
  std::deque<f32> times;
  std::deque<f32> minute;
  f32 minute_ms = 0.0f;
  std::optional<Clock::time_point> refreshed;
  std::deque<std::pair<Clock::time_point, u64>> presents;
  u16 columns = kColumns;
};
std::mutex g_sampler_lock;
std::optional<Sampler> g_sampler;

constexpr u64 kPollEveryMs = 50;

// Outside the menu the title's window takes no F9 of its own: polled while
// the foreground window is this process's.
void poll_key() {
  static const Clock::time_point start = Clock::now();
  static std::atomic<u64> last{0};
  const u64 now =
      static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count()) + 1;
  const u64 before = last.load(kRelaxed);
  if (before != 0 && now - before < kPollEveryMs) return;
  last.store(now, kRelaxed);
  DWORD pid = 0;
  const HWND window = GetForegroundWindow();
  const bool ours = window != nullptr && GetWindowThreadProcessId(window, &pid) != 0 && pid == GetCurrentProcessId();
  if (ours) key((static_cast<u16>(GetAsyncKeyState(VK_F9)) & 0x8000) != 0);
}

u64 private_bytes() {
  PROCESS_MEMORY_COUNTERS c{};
  c.cb = sizeof c;
  K32GetProcessMemoryInfo(GetCurrentProcess(), &c, c.cb);
  return c.PagefileUsage;
}

Span span(u16 column, std::string text, Tone tone) { return Span{column, std::move(text), tone}; }

Span right(std::string text, Tone tone) {
  const u16 width = static_cast<u16>(overlay::detail::display_width(text));
  return span(kColumns > width ? static_cast<u16>(kColumns - width) : u16{0}, std::move(text), tone);
}

Row line(std::string_view label, std::string value, Tone tone) {
  Row row;
  row.spans.push_back(span(0, std::string(label), Tone::Dim));
  row.spans.push_back(right(std::move(value), tone));
  return row;
}

f64 gb(u64 bytes) { return static_cast<f64>(bytes) / 1073741824.0; }

constexpr std::array<std::array<u8, 3>, 13> kPoolColours = {{
    {86, 156, 255},   // Streamed
    {255, 146, 72},   // Textures
    {96, 206, 124},   // Copies
    {236, 206, 76},   // FedHeap
    {184, 124, 255},  // Geometry
    {255, 98, 124},   // RayTracing
    {80, 214, 214},   // Bind
    {244, 124, 206},  // FrameGen
    {140, 232, 176},  // Sharpen
    {168, 196, 92},   // Upload
    {204, 164, 126},  // ReadBack
    {164, 164, 196},  // Diagnostics
    {226, 232, 120},  // AliasPool
}};
constexpr std::array<u8, 3> kGenerated = {132, 204, 148};
constexpr std::array<u8, 3> kFree = {112, 132, 162};
constexpr std::array<u8, 3> kOther = {136, 140, 150};
constexpr std::array<u8, 3> kUnnamed = {84, 92, 110};
// The least a pool's bytes are for a row of its own.
constexpr u64 kRowLeast = 64ull << 20;

// (bytes * 65535 / scale) as u16, the product in 128 bits.
u16 share(u64 bytes, u64 scale) {
  u64 hi = 0;
  const u64 lo = _umul128(bytes, 0xffff, &hi);
  u64 rem = 0;
#if defined(__clang__)
  const unsigned __int128 numerator = (static_cast<unsigned __int128>(hi % scale) << 64) | lo;
  const u64 q = static_cast<u64>(numerator / scale);
#else
  const u64 q = _udiv128(hi % scale, lo, scale, &rem);
#endif
  return static_cast<u16>(q);
}

Row meter(std::vector<std::pair<u16, std::array<u8, 3>>> parts, std::optional<u16> mark, u8 thick) {
  Row row;
  row.band.kind = Band::Meter;
  row.band.parts = std::move(parts);
  row.band.mark = mark;
  row.band.thick = thick;
  return row;
}

// The card's memory by the layer's pools: a bar stacked of them over the
// budget with a mark at it, then a row and a bar for each pool of some size.
void memory(std::vector<Row>& rows, const detail::Memory& m, u64 budget, u64 used) {
  struct Part {
    std::string name;
    u64 bytes;
    std::array<u8, 3> colour;
  };
  std::vector<Part> parts;
  for (const detail::Pool& p : m.pools) parts.push_back({p.name, p.bytes, kPoolColours[std::min<usize>(p.pool, 12)]});
  if (m.free > 0) parts.push_back({std::string(present::text("perf.heaps_free", "heaps' free space")), m.free, kFree});
  std::ranges::stable_sort(parts, [](const Part& a, const Part& b) { return a.bytes > b.bytes; });
  const u64 named = m.total;
  const u64 unnamed = used > named ? used - named : 0;
  const u64 scale = std::max({budget, used, named, u64{1}});
  std::vector<std::pair<u16, std::array<u8, 3>>> stacked;
  for (const Part& p : parts) stacked.emplace_back(share(p.bytes, scale), p.colour);
  stacked.emplace_back(share(unnamed, scale), kUnnamed);
  rows.push_back(meter(std::move(stacked), share(budget, scale), 4));
  if (unnamed > 0) {
    const auto at = std::ranges::find_if(parts, [&](const Part& p) { return p.bytes < unnamed; });
    parts.insert(at, {std::string(present::text("perf.unnamed_vram", "named by no pool")), unnamed, kUnnamed});
  }
  u64 small = 0;
  for (const Part& p : parts)
    if (p.bytes < kRowLeast) small += p.bytes;
  std::erase_if(parts, [](const Part& p) { return p.bytes < kRowLeast; });
  if (small > 0) parts.push_back({std::string(present::text("perf.smaller_pools", "the smaller ones")), small, kOther});
  for (Part& p : parts) {
    // The remainder's name in the panel's dim tone: its colour is dimmer, as
    // its bar's place is.
    const Tone tone = p.colour == kUnnamed ? Tone(Tone::Dim) : Tone::colour(p.colour);
    Row row;
    row.spans.push_back(span(0, std::move(p.name), tone));
    row.spans.push_back(right(detail::size_text(p.bytes), Tone::Text));
    rows.push_back(std::move(row));
    rows.push_back(meter({{share(p.bytes, scale), p.colour}}, std::nullopt, 2));
  }
}

detail::Memory memory_now() {
  detail::Memory m;
  m.commit = private_bytes();
  const present::PresentHooks hooks = present::present_hooks();
  if (hooks.host_video_memory_groups != nullptr) m.groups = hooks.host_video_memory_groups();
  if (m.groups) {
    if (hooks.cardmem_target != nullptr) m.target = hooks.cardmem_target();
    if (hooks.hostmem_card != nullptr) {
      present::PresentHooks::CardAccount a = hooks.hostmem_card();
      for (auto& p : a.largest) m.pools.push_back({p.pool, std::move(p.name), p.bytes});
      m.free = a.free;
      m.total = a.total;
    }
  }
  return m;
}

Panel sampler_panel(const Sampler& s) {
  detail::Sample sample;
  sample.times.assign(s.times.begin(), s.times.end());
  sample.minute.assign(s.minute.begin(), s.minute.end());
  sample.generation = detail::generation();
  if (!s.presents.empty()) {
    const auto& [t0, c0] = s.presents.front();
    const auto& [t1, c1] = s.presents.back();
    if (t1 > t0) sample.presents = std::pair{c1 - c0, secs_f64(t1 - t0)};
  }
  sample.busy = std::bit_cast<f32>(g_busy.load(kRelaxed));
  sample.copied = std::bit_cast<f32>(g_copied.load(kRelaxed));
  sample.memory = memory_now();
  sample.pipelines = pipeline::host_counts();
  return detail::medium_panel(sample);
}

}  // namespace

Size size_of(u32 n) noexcept { return n % 3 == 1 ? Size::Small : n % 3 == 2 ? Size::Medium : Size::Off; }

Size size() { return size_of(toggles()); }

void key(bool held) {
  if (g_held.exchange(held, std::memory_order_acq_rel) != held && held) toggle();
}

void toggle() {
  toggles();
  // Under the sampler's lock, so that a panel being made as it is hidden is
  // not shown after.
  const std::lock_guard guard(g_sampler_lock);
  const Size now = size_of(g_toggles.fetch_add(1, std::memory_order_acq_rel) + 1);
  if (now == Size::Off) hide_corner();
  painted_sized(now);
}

void set_size(Size size) {
  const u32 t = toggles();
  const std::lock_guard guard(g_sampler_lock);
  const u32 ahead = (static_cast<u32>(size) + 3 - t % 3) % 3;
  if (ahead == 0) return;
  g_toggles.store(t + ahead, std::memory_order_release);
  if (size == Size::Off) hide_corner();
  painted_sized(size);
}

void presented() noexcept { g_presents.fetch_add(1, kRelaxed); }

void second(std::optional<f64> busy_percent, f64 copied_mb) noexcept {
  g_busy.store(std::bit_cast<u32>(static_cast<f32>(busy_percent.value_or(std::numeric_limits<f64>::quiet_NaN()))),
               kRelaxed);
  g_copied.store(std::bit_cast<u32>(static_cast<f32>(copied_mb)), kRelaxed);
}

void frame() {
  poll_key();
  const Size now_size = size_of(toggles());
  if (now_size == Size::Off) return;
  if (now_size == Size::Small) {
    // (The small panel is painted: its record is its own.)
    painted_frame(g_presents.load(kRelaxed));
    return;
  }
  const std::lock_guard guard(g_sampler_lock);
  const u32 t = g_toggles.load(std::memory_order_acquire);
  if (size_of(t) != Size::Medium) return;
  const Clock::time_point now = Clock::now();
  if (!g_sampler || g_sampler->session != session(t)) {
    g_sampler.emplace();
    g_sampler->session = session(t);
    g_sampler->last = now;
  }
  Sampler& s = *g_sampler;
  if (s.refreshed) {
    const f32 ms = secs_f32(now - s.last) * 1000.0f;
    s.times.push_back(ms);
    while (s.times.size() > graph(s.columns)) s.times.pop_front();
    s.minute.push_back(ms);
    s.minute_ms += ms;
    while (s.minute.size() > 1 && s.minute_ms - s.minute.front() >= kLowsOverMs) {
      s.minute_ms -= s.minute.front();
      s.minute.pop_front();
    }
  }
  s.last = now;
  if (s.refreshed && now - *s.refreshed < kRefresh) return;
  s.refreshed = now;
  s.presents.emplace_back(now, g_presents.load(kRelaxed));
  if (s.presents.size() > kPresentSamples) s.presents.pop_front();
  Panel panel = sampler_panel(s).fit(s.columns);
  s.columns = panel.columns;
  show_in_corner(std::move(panel));
}

std::optional<std::array<f32, 3>> frame_lows(std::span<const f32> times) {
  const usize count = times.size();
  if (count < 100) return std::nullopt;
  std::vector<f32> samples(times.begin(), times.end());
  const usize one = (count + 99) / 100;
  const usize tenth = (count + 999) / 1000;
  std::partial_sort(samples.begin(), samples.begin() + static_cast<std::ptrdiff_t>(one), samples.end(), total_greater);
  f32 sum_one = 0.0f;
  for (usize i = 0; i < one; ++i) sum_one += samples[i];
  f32 sum_tenth = 0.0f;
  for (usize i = 0; i < tenth; ++i) sum_tenth += samples[i];
  return std::array<f32, 3>{sum_one / static_cast<f32>(one), sum_tenth / static_cast<f32>(tenth), samples[0]};
}

namespace detail {

Generation generation() {
  const present::PresentHooks hooks = present::present_hooks();
  if (hooks.slfg_live != nullptr && hooks.slfg_live()) {
    const u32 n = hooks.slfg_shown_per_frame != nullptr ? hooks.slfg_shown_per_frame() : 0;
    return n > 1 ? Generation{n, "DLSS", false, true} : Generation{0, "", false, true};
  }
  const auto running = hooks.dlssfg_running != nullptr ? hooks.dlssfg_running() : std::nullopt;
  if (!running) return {};
  const u32 each = hooks.dlssfg_generated_each != nullptr ? hooks.dlssfg_generated_each() : 0;
  return Generation{each + 1, std::string(running->name), running->amd, false};
}

Size start_size(std::string_view value) {
  std::string word(trimmed(value));
  for (char& c : word)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  if (word.empty() || word == "0" || word == "off") return Size::Off;
  if (word == "mini" || word == "small") return Size::Small;
  return Size::Medium;
}

std::string rate_and_time(f32 ms) {
  const std::string time = ms < 99.95f ? fixed(ms, 1) : fixed(ms, 0);
  const f32 rate = 1000.0f / (ms > 0.001f ? ms : 0.001f);
  return std::format("{:>3} fps {:>6} ms", fixed(rate, 0), time);
}

std::string size_text(u64 bytes) {
  return bytes >= (1ull << 30) ? std::format("{} GB", fixed(gb(bytes), 1)) : std::format("{} MB", bytes >> 20);
}

Panel medium_panel(const Sample& sample) {
  // The title's frames: the last second's rate, large, and its frame time;
  // after the rate, in brackets, what the swap chain was given while frame
  // generation runs.
  u32 n = 0;
  f32 sum = 0.0f;
  for (auto ms = sample.times.rbegin(); ms != sample.times.rend(); ++ms) {
    if (sum >= kRateOverMs) break;
    n += 1;
    sum += *ms;
  }
  const u32 each = sample.generation.times;
  std::optional<f64> shown;
  if (sample.generation.streamline) {
    // (Streamline presents the generated frames itself: the title's rate times them.)
    if (each > 1 && n > 0) shown = static_cast<f64>(n) * 1000.0 / static_cast<f64>(sum) * static_cast<f64>(each);
  } else if (sample.presents && each > 0) {
    shown = static_cast<f64>(sample.presents->first) / sample.presents->second;
  }
  f32 longest = 0.0f;
  for (const f32 ms : sample.times) longest = ms > longest ? ms : longest;
  std::vector<Span> head;
  if (n > 0) {
    std::string rate = fixed(static_cast<f32>(n) * 1000.0f / sum, 0);
    u16 after = static_cast<u16>(static_cast<u16>(rate.size()) * 2 + 1);
    head.push_back(span(0, std::move(rate), Tone::Heading));
    if (shown) {
      std::string text = std::format("({})", fixed(*shown, 0));
      const u16 width = static_cast<u16>(text.size());
      head.push_back(span(after, std::move(text), Tone::colour(kGenerated)));
      after = static_cast<u16>(after + width + 1);
    }
    head.push_back(span(after, "fps", Tone::Dim));
    head.push_back(right(std::format("{} ms", fixed(sum / static_cast<f32>(n), 1)), Tone::Value));
  } else {
    head.push_back(span(0, "-", Tone::Dim));
    head.push_back(span(3, "fps", Tone::Dim));
  }
  std::vector<Row> rows;
  {
    Row row;
    row.band.kind = Band::Head;
    row.spans = std::move(head);
    rows.push_back(std::move(row));
  }
  // The frames' times, a bar each, the top of the graph the longest (at
  // least 33.3 ms, a frame at 30 fps); one more than half again as long as
  // the median is a hitch.
  std::vector<f32> sorted = sample.times;
  std::ranges::stable_sort(sorted, [](f32 a, f32 b) { return total_greater(b, a); });
  const f32 median = sorted.empty() ? 0.0f : sorted[sorted.size() / 2];
  const f32 top = std::max(longest, 1000.0f / 30.0f);
  {
    Row row;
    row.band.kind = Band::Bars;
    for (const f32 ms : sample.times) {
      const f32 tall = ms / top * 255.0f;
      row.band.bars.emplace_back(to_u8(tall < 0.0f ? 0.0f : tall > 255.0f ? 255.0f : tall),
                                 ms > 1.5f * median ? Tone::Fixed : Tone::Value);
    }
    rows.push_back(std::move(row));
  }
  // The last minute's frames: the slowest hundredth and the slowest
  // thousandth of them, each as the mean of those frames' times, and the
  // longest.
  const std::string_view low1 = present::text("perf.1pct_low", "1% low");
  const std::string_view low01 = present::text("perf.01pct_low", "0.1% low");
  const std::string_view slowest = present::text("perf.longest", "longest");
  if (const auto lows = frame_lows(sample.minute)) {
    rows.push_back(line(low1, rate_and_time((*lows)[0]), Tone::Value));
    rows.push_back(line(low01, rate_and_time((*lows)[1]), Tone::Value));
    rows.push_back(line(slowest, rate_and_time((*lows)[2]), Tone::Dim));
  } else {
    for (const std::string_view label : {low1, low01, slowest}) rows.push_back(line(label, "-", Tone::Dim));
  }
  // The card's last second, from the frame line.
  if (!std::isnan(sample.copied)) {
    const std::string busy = std::isnan(sample.busy) ? std::string("-") : std::format("{}%", fixed(sample.busy, 0));
    rows.push_back(line("GPU", std::format("{}  {} MB/frame", busy, fixed(sample.copied, 0)), Tone::Value));
  }
  // Memory: the process's committed private memory, labelled Commit, not
  // RAM: it counts pages committed whether in the PC's physical memory or
  // not; the card's own memory in use, the target the layer aims to stay
  // under and the budget, then that memory by the layer's pools; and the
  // PC's memory shared with the card once it is used.
  rows.push_back(line("Commit", std::format("{} GB", fixed(gb(sample.memory.commit), 1)), Tone::Value));
  if (sample.memory.groups) {
    const auto& g = *sample.memory.groups;
    const auto over = [](const std::array<u64, 4>& group) { return group[1] > group[0] ? Tone::Fixed : Tone::Value; };
    const u64 target = sample.memory.target.value_or(g[0][0]);
    rows.push_back(line("VRAM",
                        std::format("{} / {} / {} GB", fixed(gb(g[0][1]), 1), fixed(gb(target), 1), fixed(gb(g[0][0]), 1)),
                        over(g[0])));
    memory(rows, sample.memory, g[0][0], g[0][1]);
    if (g[1][1] >= (1ull << 29))
      rows.push_back(line(present::text("perf.shared", "shared"),
                          std::format("{} / {} GB", fixed(gb(g[1][1]), 1), fixed(gb(g[1][0]), 1)), over(g[1])));
  }
  // Host pipelines made and loaded so far; and, while any is being made,
  // those being made now and those queued behind them (the queue's count
  // holds both).
  const auto [made, loaded, making, waiting] = sample.pipelines;
  rows.push_back(line(present::text("perf.pipelines", "pipelines"), std::format("{}", made + loaded), Tone::Value));
  if (waiting > 0) {
    const u64 queued = waiting > making ? waiting - making : 0;
    const std::string now_text = std::format("{}", making), queued_text = std::format("{}", queued);
    const std::string_view args[] = {now_text, queued_text};
    rows.push_back(line(present::text("perf.compiling", "compiling"),
                        present::format_template(present::text("perf.compiling_detail", "{0} now, {1} queued"), args),
                        Tone::Fixed));
  }
  return Panel{kColumns, std::move(rows)};
}

std::vector<SmallPart> small_parts(const Snapshot& s, bool detail_shown) {
  std::vector<SmallPart> parts;
  parts.push_back({fixed(s.fps, 0), 600, kWhite, 0.0f});
  parts.push_back({"FPS", 400, kLabel, 0.0f});
  if (s.generation_times > 1) {
    parts.push_back({"FG", 400, kLabel, 0.0f});
    parts.push_back({fixed(s.screen_fps, 0), 600, kCyan, 0.0f});
  }
  if (detail_shown) {
    parts.push_back({fixed(s.frame_ms, 1), 600, kWhite, 0.0f});
    parts.push_back({"ms", 400, kLabel, 0.0f});
    if (s.counted) {
      parts.push_back({"1%", 400, kLabel, 0.0f});
      parts.push_back({fixed(s.low1_fps, 0), 600, kWhite, 0.0f});
    }
  }
  for (usize i = 1; i < parts.size(); ++i) {
    const SmallPart& before = parts[i - 1];
    parts[i].gap =
        parts[i].weight == 600 && before.weight == 400 && before.text != "FG" && before.text != "1%" ? 14.0f : 6.0f;
  }
  return parts;
}

f32 small_scale(u32 height) noexcept { return std::max(static_cast<f32>(height) / 941.0f, 0.5f); }

void shade(std::span<u8> px, u32 w, const panels::Corners& colour, f32 strength) {
  const usize row_bytes = usize{w} * 4;
  const usize rows = px.size() / std::max<usize>(row_bytes, 1);
  if (row_bytes == 0) return;
  const f32 s = strength < 0.0f ? 0.0f : strength > 1.0f ? 1.0f : strength;
  if (!(s > 0.0f)) return;
  for (usize y = 0; y < rows; ++y) {
    u8* row = px.data() + y * row_bytes;
    const f32 fy = static_cast<f32>(y) / static_cast<f32>(std::max<usize>(rows, 2) - 1);
    for (usize x = 0; x < w; ++x) {
      u8* p = row + x * 4;
      const f32 fx = static_cast<f32>(x) / static_cast<f32>(std::max<u32>(w, 2) - 1);
      const f32 a = static_cast<f32>(p[3]) / 255.0f;
      const f32 under = s * (1.0f - a);
      for (usize i = 0; i < 3; ++i) {
        const f32 top = colour[0][i] + (colour[1][i] - colour[0][i]) * fx;
        const f32 bottom = colour[2][i] + (colour[3][i] - colour[2][i]) * fx;
        const f32 at = top + (bottom - top) * fy;
        const f32 v = std::round(static_cast<f32>(p[i]) + under * at);
        p[i] = to_u8(v < 255.0f ? v : 255.0f);
      }
      p[3] = to_u8(std::round((a + under) * 255.0f));
    }
  }
}

std::vector<std::array<u8, 4>> straight(std::span<const u8> px) {
  std::vector<std::array<u8, 4>> out;
  out.reserve(px.size() / 4);
  for (usize i = 0; i + 4 <= px.size(); i += 4) {
    const u8 a = px[i + 3];
    if (a == 0) {
      out.push_back({0, 0, 0, 0});
      continue;
    }
    const auto un = [a](u8 c) { return static_cast<u8>(std::min<u32>((u32{c} * 255 + u32{a} / 2) / u32{a}, 255)); };
    out.push_back({un(px[i]), un(px[i + 1]), un(px[i + 2]), a});
  }
  return out;
}

Snapshot snapshot_of(u32 frames, u64 presents, f64 secs, std::span<const f32> minute, const Generation& g, u32 height) {
  // Rates over the last paint's while.
  const f64 title = static_cast<f64>(frames) / secs;
  const f64 screen = static_cast<f64>(presents) / secs;
  const auto lows = frame_lows(minute);
  Snapshot s;
  s.fps = title;
  s.frame_ms = title > 0.0 ? 1000.0 / title : 0.0;
  s.low1_fps = lows ? 1000.0 / static_cast<f64>((*lows)[0]) : 0.0;
  s.generation_times = g.times;
  s.generation_amd = g.amd;
  // (Through Streamline our presents are the title's: the generated ones are its own.)
  s.screen_fps = g.times > 1 && g.streamline ? title * static_cast<f64>(g.times) : g.times > 1 ? screen : title;
  s.counted = lows.has_value();
  s.height = height;
  return s;
}

Canvas paint_small(const Snapshot& s, u32 height) {
  const f32 k = small_scale(height) * panels::scale();
  const std::vector<SmallPart> parts = small_parts(s, panels::shows(panels::Part::SmallDetail));
  const f32 size = 18.0f;
  const f32 pad = 14.0f;
  // Drawn on a wide picture first, then cut to what it took: the same room at both ends.
  const u32 h = to_u32(std::ceil((16.0f + 18.0f) * k));
  Painting c(to_u32(std::ceil(1400.0f * k)), h);
  c.k = k;
  f32 x = pad;
  for (const SmallPart& part : parts) {
    x += part.gap;
    // (Each text's middle on the box's: the figures are drawn larger than
    // the size asked, and Bahnschrift sits a little lower in its cell.)
    const f32 drawn = part.weight >= 600 ? size * kFigures : size;
    const f32 lift = part.weight >= 600 ? 1.5f : 0.0f;
    const f32 mid = (8.0f + 9.0f) - lift;
    x += c.text(x * k, (mid - drawn * 0.62f) * k, size * k, part.weight, part.colour, 1.0f, part.text) / k;
  }
  const u32 w = std::min(to_u32(std::ceil((x + pad) * k)), c.w);
  Canvas out{w, h, std::vector<u8>(usize{w} * h * 4, 0)};
  for (u32 row = 0; row < h; ++row)
    std::memcpy(out.px.data() + usize{row} * w * 4, c.px.data() + usize{row} * c.w * 4, usize{w} * 4);
  return out;
}

void reset() {
  {
    const std::lock_guard guard(g_sampler_lock);
    g_sampler.reset();
  }
  {
    const std::lock_guard guard(g_recorder_lock);
    g_recorder.reset();
  }
  g_toggles.store(kUnread, kRelaxed);
  g_held.store(false, kRelaxed);
  g_presents.store(0, kRelaxed);
  g_busy.store(0xffff'ffffu, kRelaxed);
  g_copied.store(0xffff'ffffu, kRelaxed);
  g_output.store(0, kRelaxed);
}

}  // namespace detail

}  // namespace perf

}  // namespace larp::gpu::overlay
