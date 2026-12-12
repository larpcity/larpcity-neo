// PS5 DualSense adaptive trigger effects (port of larp-hle
// modules/gameinput/ps5_trigger.rs).
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string_view>

#include "larp/core/base.h"

namespace larp::hle::gameinput::ps5_trigger {

/// PS5-style adaptive trigger effect intensity (`LARP_DS_TRIGGER_STRENGTH` and
/// live F10 setting): scales resistance and vibration amplitude while keeping
/// active zones non-zero on `Weak`/`Medium` and cleanly releasing on `Off`.
enum class Intensity : u8 {
  Strong = 0,
  Medium = 1,
  Weak = 2,
  Off = 3,
};

[[nodiscard]] Intensity parse_intensity(std::optional<std::string_view> raw) noexcept;
[[nodiscard]] Intensity intensity_from_raw(u8 raw) noexcept;

/// Scales an encoded 11-byte DualSense trigger payload (`0x21` Feedback,
/// `0x25` Weapon, `0x26` Vibration) by `intensity`.
[[nodiscard]] std::array<u8, 11> scale_encoded(std::array<u8, 11> effect, Intensity intensity) noexcept;

/// A trigger effect, as the title describes it (the PS5 build's modes).
struct Trigger {
  enum class Kind : u8 {
    Off,
    Feedback,
    Weapon,
    Vibration,
    MultiFeedback,
    MultiVibration,
    Slope,
  };

  Kind kind = Kind::Off;
  u8 a = 0;  // position / start / frequency
  u8 b = 0;  // strength / end / amplitude / start_strength
  u8 c = 0;  // strength / frequency / end_strength
  std::array<u8, 10> zones{};

  [[nodiscard]] static constexpr Trigger Off() noexcept { return Trigger{.kind = Kind::Off}; }
  [[nodiscard]] static constexpr Trigger Feedback(u8 position, u8 strength) noexcept {
    return Trigger{.kind = Kind::Feedback, .a = position, .b = strength};
  }
  [[nodiscard]] static constexpr Trigger Weapon(u8 start, u8 end, u8 strength) noexcept {
    return Trigger{.kind = Kind::Weapon, .a = start, .b = end, .c = strength};
  }
  [[nodiscard]] static constexpr Trigger Vibration(u8 position, u8 amplitude, u8 frequency) noexcept {
    return Trigger{.kind = Kind::Vibration, .a = position, .b = amplitude, .c = frequency};
  }
  [[nodiscard]] static constexpr Trigger MultiFeedback(std::array<u8, 10> strengths) noexcept {
    return Trigger{.kind = Kind::MultiFeedback, .zones = strengths};
  }
  [[nodiscard]] static constexpr Trigger MultiVibration(u8 frequency, std::array<u8, 10> amplitudes) noexcept {
    return Trigger{.kind = Kind::MultiVibration, .a = frequency, .zones = amplitudes};
  }
  [[nodiscard]] static constexpr Trigger Slope(u8 start, u8 end, u8 start_strength, u8 end_strength) noexcept {
    return Trigger{.kind = Kind::Slope, .a = start, .b = end, .c = start_strength, .zones = {end_strength}};
  }

  friend constexpr bool operator==(const Trigger&, const Trigger&) = default;
};

/// Encodes `effect` into the DualSense controller's 11-byte trigger payload.
[[nodiscard]] std::array<u8, 11> encode(const Trigger& effect) noexcept;

/// Decodes the title's trigger effect of `kind` with its 16-byte payload (+0x10).
[[nodiscard]] std::optional<Trigger> decode(i32 kind, std::span<const u8, 16> v) noexcept;

}  // namespace larp::hle::gameinput::ps5_trigger
