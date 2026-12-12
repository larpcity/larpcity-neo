#include "larp/hle/modules/gameinput/ps5_trigger.h"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace larp::hle::gameinput::ps5_trigger {
namespace {

bool eq_ascii_icase(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (usize i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
      return false;
  }
  return true;
}

std::string_view trim_ascii(std::string_view s) noexcept {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return s;
}

u8 scale_strength(Intensity intensity, u8 strength) noexcept {
  const u8 s = std::clamp<u8>(strength, 1, 8);
  switch (intensity) {
    case Intensity::Strong: return s;
    case Intensity::Medium: return static_cast<u8>(std::clamp<u16>((static_cast<u16>(s) * 2 + 1) / 3, 1, 8));
    case Intensity::Weak: return static_cast<u8>(std::clamp<u16>((static_cast<u16>(s) + 1) / 3, 1, 8));
    case Intensity::Off: return 0;
  }
  return s;
}

void encode_zones(std::array<u8, 11>& out, u8 mode, const std::array<u8, 10>& strengths) noexcept {
  u16 active = 0;
  u32 force = 0;
  for (usize i = 0; i < 10; ++i) {
    const u8 s = strengths[i];
    if (s > 0) {
      active |= static_cast<u16>(1u << i);
      const u32 encoded = static_cast<u32>((std::min<u8>(s, 8) - 1) & 7u);
      force |= encoded << (3u * i);
    }
  }
  if (active == 0) {
    out[0] = 0x05;
    return;
  }
  out[0] = mode;
  out[1] = static_cast<u8>(active & 0xFFu);
  out[2] = static_cast<u8>((active >> 8) & 0xFFu);
  out[3] = static_cast<u8>(force & 0xFFu);
  out[4] = static_cast<u8>((force >> 8) & 0xFFu);
  out[5] = static_cast<u8>((force >> 16) & 0xFFu);
  out[6] = static_cast<u8>((force >> 24) & 0xFFu);
}

}  // namespace

Intensity parse_intensity(std::optional<std::string_view> raw) noexcept {
  if (!raw.has_value()) return Intensity::Strong;
  const std::string_view val = trim_ascii(*raw);
  if (eq_ascii_icase(val, "off") || val == "0" || eq_ascii_icase(val, "false") || eq_ascii_icase(val, "none"))
    return Intensity::Off;
  if (eq_ascii_icase(val, "weak") || eq_ascii_icase(val, "low")) return Intensity::Weak;
  if (eq_ascii_icase(val, "medium") || eq_ascii_icase(val, "mid")) return Intensity::Medium;
  return Intensity::Strong;
}

Intensity intensity_from_raw(u8 raw) noexcept {
  switch (raw) {
    case 1: return Intensity::Medium;
    case 2: return Intensity::Weak;
    case 3: return Intensity::Off;
    default: return Intensity::Strong;
  }
}

std::array<u8, 11> scale_encoded(std::array<u8, 11> effect, Intensity intensity) noexcept {
  if (intensity == Intensity::Strong || effect[0] == 0) return effect;
  if (intensity == Intensity::Off) return {};
  if (effect[0] == 0x21 || effect[0] == 0x26) {
    const u16 active = static_cast<u16>(effect[1]) | (static_cast<u16>(effect[2]) << 8);
    const u32 packed = static_cast<u32>(effect[3]) | (static_cast<u32>(effect[4]) << 8) |
                       (static_cast<u32>(effect[5]) << 16) | (static_cast<u32>(effect[6]) << 24);
    u32 scaled = 0;
    for (u32 zone = 0; zone < 10; ++zone) {
      if ((active & static_cast<u16>(1u << zone)) != 0) {
        const u8 s = static_cast<u8>(((packed >> (3u * zone)) & 7u) + 1u);
        const u8 next = scale_strength(intensity, s);
        const u32 val = static_cast<u32>((next > 0 ? (next - 1u) : 0u) & 7u);
        scaled |= val << (3u * zone);
      }
    }
    effect[3] = static_cast<u8>(scaled & 0xFFu);
    effect[4] = static_cast<u8>((scaled >> 8) & 0xFFu);
    effect[5] = static_cast<u8>((scaled >> 16) & 0xFFu);
    effect[6] = static_cast<u8>((scaled >> 24) & 0xFFu);
  } else if (effect[0] == 0x25) {
    const u8 s = static_cast<u8>((effect[3] & 7u) + 1u);
    const u8 next = scale_strength(intensity, s);
    effect[3] = static_cast<u8>((next > 0 ? (next - 1u) : 0u) & 7u);
  }
  return effect;
}

std::array<u8, 11> encode(const Trigger& effect) noexcept {
  std::array<u8, 11> out{};
  switch (effect.kind) {
    case Trigger::Kind::Off: {
      out[0] = 0x05;
      break;
    }
    case Trigger::Kind::Feedback: {
      std::array<u8, 10> s{};
      const usize start = static_cast<usize>(std::min<u8>(effect.a, 9));
      for (usize i = start; i < 10; ++i) s[i] = effect.b;
      encode_zones(out, 0x21, s);
      break;
    }
    case Trigger::Kind::Weapon: {
      const u8 start = std::clamp<u8>(effect.a, 2, 7);
      const u8 end = std::clamp<u8>(effect.b, static_cast<u8>(start + 1), 8);
      if (effect.c == 0) {
        out[0] = 0x05;
      } else {
        const u16 mask = static_cast<u16>((1u << start) | (1u << end));
        out[0] = 0x25;
        out[1] = static_cast<u8>(mask & 0xFFu);
        out[2] = static_cast<u8>((mask >> 8) & 0xFFu);
        out[3] = static_cast<u8>((std::min<u8>(effect.c, 8) - 1u) & 7u);
      }
      break;
    }
    case Trigger::Kind::Vibration: {
      if (effect.c == 0) {
        out[0] = 0x05;
      } else {
        std::array<u8, 10> s{};
        const usize start = static_cast<usize>(std::min<u8>(effect.a, 9));
        for (usize i = start; i < 10; ++i) s[i] = effect.b;
        encode_zones(out, 0x26, s);
        if (out[0] == 0x26) out[9] = effect.c;
      }
      break;
    }
    case Trigger::Kind::MultiFeedback: {
      encode_zones(out, 0x21, effect.zones);
      break;
    }
    case Trigger::Kind::MultiVibration: {
      if (effect.a == 0) {
        out[0] = 0x05;
      } else {
        encode_zones(out, 0x26, effect.zones);
        if (out[0] == 0x26) out[9] = effect.a;
      }
      break;
    }
    case Trigger::Kind::Slope: {
      const u8 start = std::min<u8>(effect.a, 8);
      const u8 end = std::clamp<u8>(effect.b, static_cast<u8>(start + 1), 9);
      const u8 start_strength = effect.c;
      const u8 end_strength = effect.zones[0];
      const float slope = static_cast<float>(static_cast<int>(end_strength) - static_cast<int>(start_strength)) /
                          static_cast<float>(end - start);
      std::array<u8, 10> s{};
      for (u8 i = start; i < 10; ++i) {
        if (i <= end) {
          const float val = std::round(static_cast<float>(start_strength) + slope * static_cast<float>(i - start));
          s[i] = static_cast<u8>(std::clamp(val, 0.0f, 255.0f));
        } else {
          s[i] = end_strength;
        }
      }
      encode_zones(out, 0x21, s);
      break;
    }
  }
  return out;
}

std::optional<Trigger> decode(i32 kind, std::span<const u8, 16> v) noexcept {
  switch (kind) {
    case 2: return Trigger::Off();
    case 3: return Trigger::Feedback(v[0], v[1]);
    case 4: return Trigger::Weapon(v[0], v[1], v[2]);
    case 5: return Trigger::Vibration(v[0], v[1], v[2]);
    case 7: {
      std::array<u8, 10> zones{};
      std::copy_n(v.begin(), 10, zones.begin());
      return Trigger::MultiFeedback(zones);
    }
    case 8: return Trigger::Slope(v[0], v[1], v[2], v[3]);
    case 9: {
      std::array<u8, 10> zones{};
      std::copy_n(v.begin() + 1, 10, zones.begin());
      return Trigger::MultiVibration(v[0], zones);
    }
    default: return std::nullopt;
  }
}

}  // namespace larp::hle::gameinput::ps5_trigger
