// Native PlayStation HID support: DualShock 4 (both revisions and wireless
// adapter) and DualSense / DualSense Edge over USB and Bluetooth (port of
// larp-hle modules/gameinput/playstation.rs at pin 06c7b857).
//
// Port notes vs upstream 06c7b857:
// - When `SDL3.dll` is present, SDL remains the default backend unless
//   `LARP_PAD_HID=1` (upstream uses SDL else XInput-only).
// - Upstream's `LARP_DUALSENSE=0` (disable PS pad reading) and
//   `LARP_DS_TRIGGERS=2/3` test/demo modes are omitted here.
// - `parse_flag(nullopt)` defaults to `true` (unlike Rust's `parse_flag`).
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/hle/modules/gameinput.h"
#include "larp/hle/modules/gameinput/ps5_trigger.h"

namespace larp::hle::gameinput::playstation {

inline constexpr u16 kSonyVendorId = 0x054Cu;
inline constexpr u16 kDs4DongleProductId = 0x0BA0u;

enum class Sony : u8 {
  DualShock4,
  DualSense,
};

[[nodiscard]] std::optional<Sony> sony_of(u16 vendor, u16 product) noexcept;
[[nodiscard]] std::string_view sony_name(Sony pad) noexcept;
[[nodiscard]] u8 full_reports_feature(Sony pad) noexcept;
[[nodiscard]] u8 pairing_feature(Sony pad) noexcept;

using TriggerPayload = std::array<u8, 11>;

struct Triggers {
  TriggerPayload left{};
  TriggerPayload right{};

  friend constexpr bool operator==(const Triggers&, const Triggers&) = default;
};

[[nodiscard]] constexpr TriggerPayload effect_off() noexcept {
  TriggerPayload out{};
  out[0] = 0x05u;
  return out;
}

inline constexpr std::array<u8, 3> kLightbarDefault{0x00u, 0x00u, 0x40u};

/// Switches, trigger levels, and light bar state.
[[nodiscard]] bool parse_flag(std::optional<std::string_view> raw) noexcept;
[[nodiscard]] bool hooks_enabled() noexcept;
[[nodiscard]] bool enabled() noexcept;
[[nodiscard]] bool hid_preferred() noexcept;
[[nodiscard]] ps5_trigger::Intensity trigger_intensity() noexcept;
void set_live_trigger_intensity(std::string_view spec);

[[nodiscard]] Triggers triggers();
[[nodiscard]] Triggers resolve_trigger_transition(Triggers sent, Triggers wanted) noexcept;
void set_levels(float left, float right);

[[nodiscard]] std::optional<std::array<u8, 3>> parse_lightbar_color(std::string_view spec) noexcept;
[[nodiscard]] std::optional<std::array<u8, 3>> configured_lightbar();
void set_live_lightbar(std::optional<std::string_view> spec);
[[nodiscard]] std::optional<std::array<u8, 3>> lightbar();

/// HID input/output report codecs.
[[nodiscard]] std::optional<PadState> parse(Sony pad, std::span<const u8> report, bool bluetooth) noexcept;
[[nodiscard]] bool dongle_empty(std::span<const u8> report) noexcept;
[[nodiscard]] std::optional<std::array<u8, 6>> mac_from_pairing(std::span<const u8> pairing) noexcept;
[[nodiscard]] std::optional<std::array<u8, 6>> serial_mac(std::string_view serial) noexcept;
[[nodiscard]] u32 crc32_bt(u8 seed_byte, std::span<const u8> data) noexcept;

[[nodiscard]] std::vector<u8> rumble_report_with_lightbar(
    Sony pad,
    bool bluetooth,
    usize length,
    u16 low,
    u16 high,
    Triggers triggers,
    std::optional<std::array<u8, 3>> lightbar_rgb);

[[nodiscard]] std::vector<u8> release_report(
    Sony pad,
    bool bluetooth,
    usize length,
    bool reset_lightbar);

/// Windows HID backend (`playstation_win.cpp`) and composite routing.
[[nodiscard]] bool is_sony_hid_path(std::wstring_view path) noexcept;
[[nodiscard]] std::unique_ptr<Source> make_composite_source(
    std::unique_ptr<Source> xinput,
    std::unique_ptr<Source> sony,
    bool prefer_hid);
[[nodiscard]] bool present() noexcept;
void rumble(usize slot, u16 low, u16 high);
void stop_rumble();
[[nodiscard]] std::unique_ptr<Source> start_hid_only_source();

}  // namespace larp::hle::gameinput::playstation
