// host.rs's pure helpers (gpu/host_pure.h).
#include "larp/gpu/host_pure.h"

#include <bit>
#include <format>
#include <initializer_list>

#include "larp/core/hash.h"

namespace larp::gpu::host {

bool long_ago_at(u64 now, u64 moment, u64 ms, u64 frames) noexcept {
  const u64 a = now & 0xffff'ffffull;
  const u64 b = moment & 0xffff'ffffull;
  const u64 tenths = a > b ? a - b : 0;
  const u64 fa = now >> 32;
  const u64 fb = moment >> 32;
  const u64 frames_since = fa > fb ? fa - fb : 0;
  return frames_since >= frames && tenths * 100 >= ms;
}

u64 ram_idle_ms(std::optional<u64> avail_phys) noexcept {
  constexpr u64 GIB = u64{1024} * 1024 * 1024;
  if (!avail_phys) return 10'000;
  if (*avail_phys < 2 * GIB) return 2'000;
  if (*avail_phys < 4 * GIB) return 5'000;
  return 10'000;
}

namespace {

// Rust's `char::is_whitespace` (Unicode White_Space).
constexpr bool white(u32 c) noexcept {
  return (c >= 0x09 && c <= 0x0d) || c == 0x20 || c == 0x85 || c == 0xa0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

// The code point of the (valid) UTF-8 sequence at `s[at]` and its length.
std::pair<u32, usize> decode(std::string_view s, usize at) noexcept {
  const auto b = [&](usize i) { return static_cast<u32>(static_cast<unsigned char>(s[i])); };
  const u32 c = b(at);
  if (c < 0x80) return {c, 1};
  if (c < 0xe0) return {((c & 0x1f) << 6) | (b(at + 1) & 0x3f), 2};
  if (c < 0xf0) return {((c & 0x0f) << 12) | ((b(at + 1) & 0x3f) << 6) | (b(at + 2) & 0x3f), 3};
  return {((c & 0x07) << 18) | ((b(at + 1) & 0x3f) << 12) | ((b(at + 2) & 0x3f) << 6) | (b(at + 3) & 0x3f), 4};
}

// Rust's `str::trim`.
std::string_view trim(std::string_view s) noexcept {
  usize from = 0;
  while (from < s.size()) {
    const auto [c, n] = decode(s, from);
    if (!white(c)) break;
    from += n;
  }
  usize to = s.size();
  while (to > from) {
    usize at = to - 1;
    while (at > from && (static_cast<unsigned char>(s[at]) & 0xc0) == 0x80) --at;
    if (!white(decode(s, at).first)) break;
    to = at;
  }
  return s.substr(from, to - from);
}

// Rust's `str::parse::<u64>`.
std::optional<u64> parse_u64(std::string_view s) noexcept {
  if (s.empty()) return std::nullopt;
  if (s[0] == '+') {
    if (s.size() == 1) return std::nullopt;
    s.remove_prefix(1);
  }
  u64 v = 0;
  for (const char ch : s) {
    if (ch < '0' || ch > '9') return std::nullopt;
    const u64 d = static_cast<u64>(ch - '0');
    if (v > (~u64{0} - d) / 10) return std::nullopt;
    v = v * 10 + d;
  }
  return v;
}

}  // namespace

u64 host_ram_floor_from(std::optional<std::string_view> value) noexcept {
  u64 v = 768;
  if (value) {
    if (const auto p = parse_u64(trim(*value))) v = *p;
  }
  return std::min<u64>(v, u64{1} << 26);
}

bool host_ram_ok_for(std::optional<u64> avail, u64 floor_mb) noexcept {
  return floor_mb == 0 || !avail || (*avail >> 20) >= floor_mb;
}

RequiredShaderCaps required_shader_caps(std::optional<bool> barycentrics, std::optional<bool> mesh_shaders) noexcept {
  const bool missing_barycentrics = barycentrics == false;
  const bool missing_mesh_shaders = mesh_shaders == false;
  if (missing_barycentrics || missing_mesh_shaders) {
    return {RequiredShaderCaps::Refused, missing_barycentrics, missing_mesh_shaders};
  }
  const bool barycentrics_unknown = !barycentrics.has_value();
  const bool mesh_shaders_unknown = !mesh_shaders.has_value();
  if (barycentrics_unknown || mesh_shaders_unknown) {
    return {RequiredShaderCaps::Unknown, barycentrics_unknown, mesh_shaders_unknown};
  }
  return {};
}

std::string_view shader_cap_names(bool barycentrics, bool mesh_shaders) noexcept {
  if (barycentrics && mesh_shaders) return "SV_Barycentrics and mesh shaders (SM 6.6)";
  if (barycentrics) return "SV_Barycentrics";
  if (mesh_shaders) return "mesh shaders (SM 6.6)";
  return "required D3D12 shader capabilities";
}

namespace {
constexpr std::string_view WINE_SHADER_CAPS =
    " Under Wine/Proton these capabilities come from vkd3d-proton: check that vkd3d-proton and the Vulkan driver are "
    "current.";
constexpr std::string_view WINE_TIER =
    " Under Wine/Proton the tier comes from vkd3d-proton: check that VKD3D_CONFIG has no `nodxr` and that the driver "
    "is current.";
}  // namespace

std::string shader_caps_refusal(bool missing_barycentrics, bool missing_mesh_shaders, bool wine) {
  std::string s = "host device: unsupported GPU: it does not support ";
  s += shader_cap_names(missing_barycentrics, missing_mesh_shaders);
  s += ", which translated pipelines require (D3D12 would refuse them with E_INVALIDARG and the world would not "
       "draw). This is a missing GPU capability, not a lost device. GPUs lacking required D3D12 shader capabilities "
       "(GTX 10-series, RX 5000 / RDNA 1, Vega, many integrated GPUs) are not supported: ";
  s += SUPPORTED_GPUS;
  s += '.';
  if (wine) s += WINE_SHADER_CAPS;
  return s;
}

RayQueries ray_queries(std::optional<i32> tier, bool allow_without) noexcept {
  if (!tier) return RayQueries::Unknown;
  if (*tier >= 11) return RayQueries::Supported;
  if (*tier >= 10) return RayQueries::Partial;
  return allow_without ? RayQueries::AllowedWithout : RayQueries::Refused;
}

std::string tier_text(i32 tier) {
  const i32 major = tier / 10;
  const i32 minor = tier % 10;
  return std::format("{}.{}", major, minor);
}

std::string ray_queries_refusal(i32 tier, bool wine) {
  std::string s = "host device: unsupported GPU: it reports no DirectX ray tracing (DXR tier ";
  s += tier_text(tier);
  s += "), and larp needs DXR (tier 1.1 for full lighting); without it the title stalls or crashes once it reaches "
       "its first 3D scene. This is a missing GPU capability, not a lost device. GPUs below DXR 1.1 (GTX 10- and "
       "16-series, RX 5000 / RDNA 1, many integrated GPUs) are not supported: ";
  s += SUPPORTED_GPUS;
  s += ". LARP_ALLOW_NO_RT=1 starts the title anyway, with host ray tracing off.";
  if (wine) s += WINE_TIER;
  return s;
}

std::string ray_queries_partial(bool wine) {
  std::string s =
      "host device: DXR tier 1.0: the title runs, but host ray tracing needs tier 1.1 and stays off, so indirectly "
      "lit places are dark. GPUs below DXR 1.1 are not supported: ";
  s += SUPPORTED_GPUS;
  s += '.';
  if (wine) s += WINE_TIER;
  return s;
}

namespace {
// The first terminator past the start, if any.
std::optional<usize> name_end(std::span<const u16> name) noexcept {
  const auto it = std::find(name.begin(), name.end(), u16{0});
  if (it == name.end() || it == name.begin()) return std::nullopt;
  return static_cast<usize>(it - name.begin());
}
}  // namespace

std::pair<std::vector<u16>, bool> adapter_identity_name(const AdapterDesc& desc,
                                                        std::optional<std::span<const u16>> display_path) {
  if (display_path) {
    if (const auto end = name_end(*display_path)) {
      return {std::vector<u16>(display_path->begin(), display_path->begin() + static_cast<std::ptrdiff_t>(*end) + 1),
              false};
    }
  }
  std::vector<u16> name;
  for (const char c : std::string_view("desc:")) name.push_back(static_cast<u16>(c));
  for (const u16 unit : desc.description) {
    if (unit == 0) break;
    name.push_back(unit);
  }
  name.push_back(0);
  return {std::move(name), true};
}

std::optional<pipeline::blobs::WindowsIdentity> adapter_identity(const AdapterDesc& desc, std::span<const u16> name,
                                                          u64 driver, bool pix) {
  constexpr u32 REMOTE = 1, SOFTWARE = 2;
  if ((desc.flags & (SOFTWARE | REMOTE)) != 0 || desc.vendor == 0 || desc.device == 0 || driver == 0) {
    return std::nullopt;
  }
  const auto end = name_end(name);
  if (!end) return std::nullopt;
  std::vector<u8> bytes;
  bytes.reserve(16 + *end * 2);
  for (const u32 id : {desc.vendor, desc.device, desc.subsys, desc.revision}) {
    for (int k = 0; k < 4; ++k) bytes.push_back(static_cast<u8>(id >> (8 * k)));
  }
  for (usize i = 0; i < *end; ++i) {
    u16 unit = name[i];
    if (unit >= 'A' && unit <= 'Z') unit = static_cast<u16>(unit + ('a' - 'A'));
    bytes.push_back(static_cast<u8>(unit));
    bytes.push_back(static_cast<u8>(unit >> 8));
  }
  pipeline::blobs::WindowsIdentity identity;
  identity.adapter = blake3_256(bytes);
  identity.driver = driver;
  identity.pix = pix;
  return identity;
}

u32 inflight_slots(u64 bytes) noexcept {
  const u64 wanted = std::clamp<u64>(bytes >> 16, 1, u64{1} << 15);
  return static_cast<u32>(std::bit_floor(wanted));
}

usize inflight_piece_from(u32 first, u32 skew, u32 i) noexcept {
  const usize lo = static_cast<usize>(static_cast<u32>(first + i)) * 65536;
  const usize below = lo > skew ? lo - skew : 0;
  return below & ~usize{15};
}

usize landable(std::span<const LineThing> line, std::array<u64, 2> completed) noexcept {
  for (usize i = 0; i < line.size(); ++i) {
    if (line[i] && line[i]->second > completed[line[i]->first]) return i;
  }
  return line.size();
}

std::set<std::pair<usize, u32>> flagged_pieces(std::span<const std::tuple<usize, u32, bool>> flags) {
  std::set<std::pair<usize, u32>> out;
  for (const auto& [copy, piece, flagged] : flags) {
    if (flagged) out.emplace(copy, piece);
  }
  return out;
}

std::vector<std::tuple<usize, usize, usize>> closed_in_line(std::span<const ClosedRanges> closed) {
  std::vector<std::tuple<usize, usize, usize>> out;
  for (const auto& c : closed) {
    for (const auto& [a, b] : c.ranges) out.emplace_back(c.from, a, b);
  }
  return out;
}

std::optional<i32> swap_format(i32 format) noexcept {
  if (format >= 27 && format <= 32) return 28;                     // R8G8B8A8_UNORM
  if (format == 87 || format == 90 || format == 91) return 87;     // B8G8R8A8_UNORM
  if (format >= 23 && format <= 25) return 24;                     // R10G10B10A2_UNORM
  if (format >= 9 && format <= 14) return 10;                      // R16G16B16A16_FLOAT
  return std::nullopt;
}

std::optional<Downscale> downscaled(std::pair<u32, u32> output, std::pair<u32, u32> client) noexcept {
  const auto [ow, oh] = output;
  const auto [cw, ch] = client;
  if (ow == 0 || oh == 0 || cw == 0 || ch == 0 || (ow <= cw && oh <= ch)) return std::nullopt;
  const auto kept = [](u32 c, u32 o) { return std::min(static_cast<f64>(c) / static_cast<f64>(o), 1.0); };
  const f64 kw = kept(cw, ow);
  const f64 kh = kept(ch, oh);
  return Downscale{kw, kh, 1.0 - kw * kh};
}

std::optional<std::string> oversized_generation_warning(std::pair<u32, u32> output, std::pair<u32, u32> client) {
  const auto d = downscaled(output, client);
  if (!d) return std::nullopt;
  const f64 w = d->kept_width * 100.0;
  const f64 h = d->kept_height * 100.0;
  const f64 s = d->surplus * 100.0;
  return std::format(
      "frame generation is making {}x{} frames shown in a {}x{} window, which scales them down (to {:.0f}% of their "
      "width and {:.0f}% of their height): {:.0f}% of each generated frame's pixels are made beyond what the window "
      "shows, and generating them can lower the frame rate instead of raising it. Set the output to the window's "
      "size: LARP_RESOLUTION={}x{} or the F10 Resolution row (#2445)",
      output.first, output.second, client.first, client.second, w, h, s, client.first, client.second);
}

u32 legal_for(u32 flags, u32 state) noexcept {
  // (flag, set or clear forbids, state bits): render target, unordered
  // access, depth, denied shader resource.
  struct Forbidden {
    u32 flag;
    bool deny;
    u32 bits;
  };
  constexpr Forbidden FORBIDDEN[] = {{0x1, false, 0x4}, {0x4, false, 0x8}, {0x2, false, 0x10 | 0x20},
                                     {0x8, true, 0x40 | 0x80}};
  u32 s = state;
  for (const auto& f : FORBIDDEN) {
    if (((flags & f.flag) != 0) == f.deny) s &= ~f.bits;
  }
  return s;
}

std::string fault_in(u64 va, std::pair<u64, u64> range) {
  const u64 start = range.first;
  const u64 end = start + range.second;
  if (va < start) return std::format(" (fault {:#x} below its source)", start - va);
  if (va < end) return std::format(" (fault at source +{:#x})", va - start);
  return std::format(" (fault {:#x} past its source's end)", va - end);
}

std::string in_flight(std::span<const i32> history, std::span<const std::pair<u32, std::string>> markers,
                      usize done) {
  constexpr i32 SETMARKER = 0, RESOURCEBARRIER = 15;
  usize from = 0;
  for (usize b = done; b > 0; --b) {
    if (history[b - 1] == RESOURCEBARRIER) {
      from = b;
      break;
    }
  }
  usize to = history.size();
  for (usize b = done; b < history.size(); ++b) {
    if (history[b] == RESOURCEBARRIER) {
      to = std::max(b, done + 1);
      break;
    }
  }
  std::string text = std::format(", commands {}..{} between its barriers:", from, to);
  int shown = 0;
  // From just before the command the GPU had not finished: the first
  // twelve after the barrier named draws long done when a list of 79
  // mesh draws stopped at its 45th.
  for (usize i = std::max(from, done > 4 ? done - 4 : 0); i < to; ++i) {
    const i32 op = history[i];
    if (op == SETMARKER || shown == 12) continue;
    ++shown;
    std::string_view marker = "no marker";
    if (i >= 1 && history[i - 1] == SETMARKER) {
      for (const auto& [at, s] : markers) {
        if (static_cast<usize>(at) == i - 1) {
          marker = s;
          break;
        }
      }
    }
    text += std::format("; command {} (op {}): {}", i, op, marker);
  }
  return text;
}

bool is_nvidia_blackwell_description(std::string_view description) {
  std::string upper(description);
  for (char& c : upper) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - ('a' - 'A'));
  }
  const auto has = [&](std::string_view part) { return upper.find(part) != std::string::npos; };
  if (has("BLACKWELL")) return true;
  bool ada = false;
  usize at = 0;
  while (at <= upper.size()) {
    usize end = at;
    while (end < upper.size()) {
      const char c = upper[end];
      const bool alnum = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
      if (!alnum) break;
      ++end;
    }
    if (std::string_view(upper).substr(at, end - at) == "ADA") ada = true;
    at = end + 1;
  }
  if (has("QUADRO") || has("RTX 5000") || ada) return false;
  return has("RTX 50");
}

}  // namespace larp::gpu::host
