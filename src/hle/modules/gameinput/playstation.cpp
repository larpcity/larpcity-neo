#include "larp/hle/modules/gameinput/playstation.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <mutex>

#include "larp/core/platform.h"

namespace larp::hle::gameinput::playstation {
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

std::optional<std::string> env_utf8(const char* name) {
#if defined(_WIN32)
  const char* v = std::getenv(name);
  if (v == nullptr) return std::nullopt;
  return std::string(v);
#else
  const char* v = std::getenv(name);
  if (v == nullptr) return std::nullopt;
  return std::string(v);
#endif
}

u32 hat_bits(u8 byte0) noexcept {
  switch (byte0 & 0x0Fu) {
    case 0: return UP;
    case 1: return UP | RIGHT;
    case 2: return RIGHT;
    case 3: return RIGHT | DOWN;
    case 4: return DOWN;
    case 5: return DOWN | LEFT;
    case 6: return LEFT;
    case 7: return LEFT | UP;
    default: return 0u;
  }
}

struct ButtonBit {
  usize byte;
  u8 mask;
  u32 bit;
};

inline constexpr std::array<ButtonBit, 11> kButtons = {{
    {0, 0x10u, X},               // Square
    {0, 0x20u, A},               // Cross
    {0, 0x40u, B},               // Circle
    {0, 0x80u, Y},               // Triangle
    {1, 0x01u, LEFT_SHOULDER},   // L1
    {1, 0x02u, RIGHT_SHOULDER},  // R1
    {1, 0x10u, VIEW},            // Create / Share
    {1, 0x20u, MENU},            // Options
    {1, 0x40u, LEFT_STICK},      // L3
    {1, 0x80u, RIGHT_STICK},     // R3
    {2, 0x02u, VIEW},            // Touchpad click
}};

struct Offsets {
  usize sticks;
  usize triggers;
  usize buttons;
};

std::optional<Offsets> report_offsets(Sony pad, u8 report_id, bool bluetooth) noexcept {
  if (pad == Sony::DualSense) {
    if (report_id == 0x01u && !bluetooth) return Offsets{1, 5, 8};
    if (report_id == 0x31u && bluetooth) return Offsets{2, 6, 9};
    if (report_id == 0x01u && bluetooth) return Offsets{1, 8, 5};
    return std::nullopt;
  }
  if (report_id == 0x01u) return Offsets{1, 8, 5};
  if (report_id == 0x11u) return Offsets{3, 10, 7};
  return std::nullopt;
}

TriggerPayload zone_effect(u8 mode, u8 strength_0_to_7, u8 frequency) noexcept {
  TriggerPayload out{};
  out[0] = mode;
  out[1] = 0xFFu;
  out[2] = 0x03u;
  const u32 f = static_cast<u32>(strength_0_to_7 & 7u);
  u32 packed = 0;
  for (u32 i = 0; i < 10; ++i) packed |= f << (3u * i);
  out[3] = static_cast<u8>(packed & 0xFFu);
  out[4] = static_cast<u8>((packed >> 8) & 0xFFu);
  out[5] = static_cast<u8>((packed >> 16) & 0xFFu);
  out[6] = static_cast<u8>((packed >> 24) & 0xFFu);
  out[9] = frequency;
  return out;
}

TriggerPayload vibration_for_mode(float level, bool wall) noexcept {
  if (!(level > 0.0f)) return {};
  const float clamped = std::clamp(level, 0.0f, 1.0f);
  const u8 force = static_cast<u8>(std::lround(clamped * 7.0f));
  if (force == 0) return {};
  if (wall) return zone_effect(0x21u, force, 0u);
  const u8 freq = static_cast<u8>(std::lround(28.0f + clamped * 52.0f));
  return zone_effect(0x26u, force, freq);
}

bool trigger_rumble_wall() noexcept {
  static const bool wall = [] {
    const auto v = env_utf8("LARP_DS_TRIGGER_RUMBLE");
    return v.has_value() && eq_ascii_icase(trim_ascii(*v), "wall");
  }();
  return wall;
}

std::mutex& state_mutex() {
  static std::mutex mu;
  return mu;
}

Triggers& levels_state() {
  static Triggers t{};
  return t;
}

std::optional<std::optional<std::array<u8, 3>>>& live_lightbar_state() {
  static std::optional<std::optional<std::array<u8, 3>>> lb;
  return lb;
}

std::optional<std::array<u8, 3>>& title_lightbar_state() {
  static std::optional<std::array<u8, 3>> lb;
  return lb;
}

std::atomic<bool>& live_intensity_set() {
  static std::atomic<bool> set{false};
  return set;
}

std::atomic<u8>& live_intensity_raw() {
  static std::atomic<u8> raw{0};
  return raw;
}

std::optional<u8> hex_byte(std::string_view s) noexcept {
  if (s.size() != 2) return std::nullopt;
  auto dig = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  const int hi = dig(s[0]);
  const int lo = dig(s[1]);
  if (hi < 0 || lo < 0) return std::nullopt;
  return static_cast<u8>((hi << 4) | lo);
}

}  // namespace

std::optional<Sony> sony_of(u16 vendor, u16 product) noexcept {
  if (vendor != kSonyVendorId) return std::nullopt;
  switch (product) {
    case 0x05C4u:
    case 0x09CCu:
    case kDs4DongleProductId:
      return Sony::DualShock4;
    case 0x0CE6u:
    case 0x0DF2u:
      return Sony::DualSense;
    default:
      return std::nullopt;
  }
}

std::string_view sony_name(Sony pad) noexcept {
  return pad == Sony::DualShock4 ? "DualShock 4" : "DualSense";
}

u8 full_reports_feature(Sony pad) noexcept { return pad == Sony::DualShock4 ? 0x02u : 0x05u; }
u8 pairing_feature(Sony pad) noexcept { return pad == Sony::DualShock4 ? 0x12u : 0x09u; }

bool parse_flag(std::optional<std::string_view> raw) noexcept {
  if (!raw.has_value()) return true;
  const std::string_view v = trim_ascii(*raw);
  return !(v == "0" || eq_ascii_icase(v, "false") || eq_ascii_icase(v, "off") || eq_ascii_icase(v, "no"));
}

bool hooks_enabled() noexcept {
  static const bool on = [] {
    const auto v = env_utf8("LARP_DS_TRIGGERS");
    return parse_flag(v.has_value() ? std::optional<std::string_view>(*v) : std::nullopt);
  }();
  return on;
}

bool enabled() noexcept { return hooks_enabled() && present(); }

bool hid_preferred() noexcept {
  static const bool on = [] {
    const auto v = env_utf8("LARP_PAD_HID");
    if (!v.has_value()) return false;
    const std::string_view s = trim_ascii(*v);
    return s == "1" || eq_ascii_icase(s, "true") || eq_ascii_icase(s, "on") || eq_ascii_icase(s, "yes");
  }();
  return on;
}

ps5_trigger::Intensity trigger_intensity() noexcept {
  if (live_intensity_set().load(std::memory_order_acquire))
    return ps5_trigger::intensity_from_raw(live_intensity_raw().load(std::memory_order_relaxed));
  static const ps5_trigger::Intensity env_val = [] {
    const auto v = env_utf8("LARP_DS_TRIGGER_STRENGTH");
    return ps5_trigger::parse_intensity(v.has_value() ? std::optional<std::string_view>(*v) : std::nullopt);
  }();
  return env_val;
}

void set_live_trigger_intensity(std::string_view spec) {
  const auto parsed = ps5_trigger::parse_intensity(spec);
  live_intensity_raw().store(static_cast<u8>(parsed), std::memory_order_relaxed);
  live_intensity_set().store(true, std::memory_order_release);
}

Triggers triggers() {
  std::lock_guard lock(state_mutex());
  const ps5_trigger::Intensity intensity = trigger_intensity();
  const Triggers t = levels_state();
  return Triggers{
      .left = ps5_trigger::scale_encoded(t.left, intensity),
      .right = ps5_trigger::scale_encoded(t.right, intensity),
  };
}

Triggers resolve_trigger_transition(Triggers sent, Triggers wanted) noexcept {
  auto step = [](TriggerPayload prev, TriggerPayload next) noexcept -> TriggerPayload {
    if (next[0] != 0) return next;
    if (prev[0] != 0 && prev[0] != 0x05u) return effect_off();
    return {};
  };
  return Triggers{.left = step(sent.left, wanted.left), .right = step(sent.right, wanted.right)};
}

void set_levels(float left, float right) {
  const bool wall = trigger_rumble_wall();
  std::lock_guard lock(state_mutex());
  levels_state() = Triggers{
      .left = vibration_for_mode(left, wall),
      .right = vibration_for_mode(right, wall),
  };
}

std::optional<std::array<u8, 3>> parse_lightbar_color(std::string_view spec) noexcept {
  std::string_view s = trim_ascii(spec);
  if (s.empty()) return std::nullopt;
  if (eq_ascii_icase(s, "off") || s == "0" || eq_ascii_icase(s, "none")) return std::array<u8, 3>{0, 0, 0};
  if (eq_ascii_icase(s, "default")) return kLightbarDefault;
  if (s.front() == '#') s.remove_prefix(1);
  if (s.size() == 6) {
    const auto r = hex_byte(s.substr(0, 2));
    const auto g = hex_byte(s.substr(2, 2));
    const auto b = hex_byte(s.substr(4, 2));
    if (r && g && b) return std::array<u8, 3>{*r, *g, *b};
  }
  return std::nullopt;
}

std::optional<std::array<u8, 3>> configured_lightbar() {
  static const std::optional<std::array<u8, 3>> env_lb = []() -> std::optional<std::array<u8, 3>> {
    const auto v = env_utf8("LARP_DS_LIGHTBAR");
    if (!v.has_value()) return std::nullopt;
    return parse_lightbar_color(*v);
  }();
  return env_lb;
}

void set_live_lightbar(std::optional<std::string_view> spec) {
  std::optional<std::array<u8, 3>> parsed;
  if (spec.has_value()) {
    const std::string_view s = trim_ascii(*spec);
    if (!s.empty() && !eq_ascii_icase(s, "dynamic")) parsed = parse_lightbar_color(s);
  }
  std::lock_guard lock(state_mutex());
  if (!parsed.has_value() && !title_lightbar_state().has_value()) title_lightbar_state() = kLightbarDefault;
  live_lightbar_state() = parsed;
}

std::optional<std::array<u8, 3>> lightbar() {
  std::lock_guard lock(state_mutex());
  if (live_lightbar_state().has_value()) {
    if (live_lightbar_state()->has_value()) return *live_lightbar_state();
    return title_lightbar_state();
  }
  if (auto cfg = configured_lightbar()) return cfg;
  return title_lightbar_state();
}

std::optional<PadState> parse(Sony pad, std::span<const u8> report, bool bluetooth) noexcept {
  if (report.empty()) return std::nullopt;
  const auto off = report_offsets(pad, report[0], bluetooth);
  if (!off.has_value()) return std::nullopt;
  if (report.size() < off->sticks + 4 || report.size() < off->triggers + 2 || report.size() < off->buttons + 3)
    return std::nullopt;

  const u8* bytes = report.data() + off->buttons;
  u32 buttons = hat_bits(bytes[0]);
  for (const auto& b : kButtons) {
    if ((bytes[b.byte] & b.mask) != 0) buttons |= b.bit;
  }

  auto axis = [](u8 v) noexcept -> float {
    return std::clamp((static_cast<float>(v) - 127.5f) / 127.5f, -1.0f, 1.0f);
  };

  PadState state{};
  state.buttons = buttons;
  state.left_trigger = static_cast<float>(report[off->triggers]) / 255.0f;
  state.right_trigger = static_cast<float>(report[off->triggers + 1]) / 255.0f;
  state.left_x = axis(report[off->sticks]);
  state.left_y = -axis(report[off->sticks + 1]);
  state.right_x = axis(report[off->sticks + 2]);
  state.right_y = -axis(report[off->sticks + 3]);
  return state;
}

bool dongle_empty(std::span<const u8> report) noexcept {
  return report.size() >= 64 && report[0] == 0x01u && (report[31] & 0x04u) != 0;
}

std::optional<std::array<u8, 6>> mac_from_pairing(std::span<const u8> pairing) noexcept {
  if (pairing.size() < 7) return std::nullopt;
  std::array<u8, 6> mac{};
  bool non_zero = false;
  for (usize i = 0; i < 6; ++i) {
    mac[i] = pairing[1 + i];
    non_zero = non_zero || mac[i] != 0;
  }
  if (!non_zero) return std::nullopt;
  return mac;
}

std::optional<std::array<u8, 6>> serial_mac(std::string_view serial) noexcept {
  std::array<u8, 12> digits{};
  usize count = 0;
  for (char c : serial) {
    if (c == ':' || c == '-') continue;
    int d = -1;
    if (c >= '0' && c <= '9') d = c - '0';
    else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
    else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
    if (d < 0 || count >= 12) return std::nullopt;
    digits[count++] = static_cast<u8>(d);
  }
  if (count != 12) return std::nullopt;
  std::array<u8, 6> mac{};
  bool non_zero = false;
  for (usize i = 0; i < 6; ++i) {
    const u8 byte = static_cast<u8>((digits[i * 2] << 4) | digits[i * 2 + 1]);
    mac[5 - i] = byte;
    non_zero = non_zero || byte != 0;
  }
  if (!non_zero) return std::nullopt;
  return mac;
}

u32 crc32_bt(u8 seed_byte, std::span<const u8> data) noexcept {
  auto step = [](u32 crc, u8 byte) noexcept -> u32 {
    crc ^= static_cast<u32>(byte);
    for (int i = 0; i < 8; ++i) {
      const u32 mask = (crc & 1u) != 0 ? 0xEDB88320u : 0u;
      crc = (crc >> 1) ^ mask;
    }
    return crc;
  };
  u32 crc = step(0xFFFFFFFFu, seed_byte);
  for (u8 b : data) crc = step(crc, b);
  return ~crc;
}

std::vector<u8> rumble_report_with_lightbar(
    Sony pad,
    bool bluetooth,
    usize length,
    u16 low,
    u16 high,
    Triggers trig,
    std::optional<std::array<u8, 3>> lightbar_rgb) {
  const u8 low8 = static_cast<u8>(low >> 8);
  const u8 high8 = static_cast<u8>(high >> 8);
  const usize min_usb = (pad == Sony::DualSense && lightbar_rgb.has_value()) ? 48 : 32;
  std::vector<u8> r(bluetooth ? 78 : std::max(length, min_usb), 0u);

  usize common = 1;
  if (pad == Sony::DualSense && !bluetooth) {
    r[0] = 0x02u;
    common = 1;
  } else if (pad == Sony::DualSense && bluetooth) {
    r[0] = 0x31u;
    r[1] = 0x00u;
    r[2] = 0x10u;
    common = 3;
  } else if (pad == Sony::DualShock4 && !bluetooth) {
    r[0] = 0x05u;
    common = 1;
  } else {
    r[0] = 0x11u;
    r[1] = 0xC0u;
    common = 3;
  }

  r[common] = (pad == Sony::DualSense) ? 0x03u : 0x01u;
  const usize motors = (pad == Sony::DualSense) ? (common + 2) : (common + 3);
  r[motors] = high8;
  r[motors + 1] = low8;

  if (pad == Sony::DualSense) {
    if (trig.right[0] != 0) {
      r[common] |= 0x04u;
      std::copy(trig.right.begin(), trig.right.end(), r.begin() + static_cast<std::ptrdiff_t>(common + 10));
    }
    if (trig.left[0] != 0) {
      r[common] |= 0x08u;
      std::copy(trig.left.begin(), trig.left.end(), r.begin() + static_cast<std::ptrdiff_t>(common + 21));
    }
    if (lightbar_rgb.has_value() && r.size() > common + 46) {
      r[common + 1] |= 0x04u;
      r[common + 38] |= 0x02u;
      r[common + 41] = 0x02u;
      r[common + 44] = (*lightbar_rgb)[0];
      r[common + 45] = (*lightbar_rgb)[1];
      r[common + 46] = (*lightbar_rgb)[2];
    }
  } else if (lightbar_rgb.has_value() && r.size() > common + 7) {
    r[common] |= 0x02u;
    r[common + 5] = (*lightbar_rgb)[0];
    r[common + 6] = (*lightbar_rgb)[1];
    r[common + 7] = (*lightbar_rgb)[2];
  }

  if (bluetooth) {
    const u32 crc = crc32_bt(0xA2u, std::span<const u8>(r.data(), 74));
    r[74] = static_cast<u8>(crc & 0xFFu);
    r[75] = static_cast<u8>((crc >> 8) & 0xFFu);
    r[76] = static_cast<u8>((crc >> 16) & 0xFFu);
    r[77] = static_cast<u8>((crc >> 24) & 0xFFu);
    if (length > 78) r.resize(length, 0u);
  }
  return r;
}

std::vector<u8> release_report(Sony pad, bool bluetooth, usize length, bool reset_lightbar) {
  return rumble_report_with_lightbar(
      pad, bluetooth, length, 0, 0,
      Triggers{.left = effect_off(), .right = effect_off()},
      reset_lightbar ? std::optional<std::array<u8, 3>>(kLightbarDefault) : std::nullopt);
}

namespace {

bool contains_ascii_icase(std::wstring_view haystack, std::wstring_view needle) noexcept {
  if (needle.empty()) return true;
  if (haystack.size() < needle.size()) return false;
  auto lower_ascii = [](wchar_t ch) noexcept -> wchar_t {
    return (ch >= L'A' && ch <= L'Z') ? static_cast<wchar_t>(ch + (L'a' - L'A')) : ch;
  };
  for (usize i = 0; i <= haystack.size() - needle.size(); ++i) {
    bool match = true;
    for (usize j = 0; j < needle.size(); ++j) {
      if (lower_ascii(haystack[i + j]) != lower_ascii(needle[j])) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

enum class SlotOwner : u8 {
  None,
  XInput,
  Hid,
};

struct SlotEntry {
  SlotOwner owner = SlotOwner::None;
  usize backend_slot = 0;
};

struct SlotTable {
  std::mutex mutex;
  std::array<SlotEntry, PADS> entries{};
};

/// Combines XInput (`host::Host`) and native PlayStation HID (`playstation`)
/// into a single shared slot table so multi-pad setups do not collide and
/// rumble reaches only the backend owning the slot.
class CompositeSource final : public Source {
 public:
  CompositeSource(std::unique_ptr<Source> xinput, std::unique_ptr<Source> sony, bool prefer_hid)
      : xinput_(std::move(xinput)), sony_(std::move(sony)), prefer_hid_(prefer_hid) {}

  std::optional<PadState> pad(usize slot) override {
    if (slot >= PADS) return std::nullopt;

    std::array<std::optional<PadState>, PADS> x_pads;
    std::array<std::optional<PadState>, PADS> h_pads;
    for (usize i = 0; i < PADS; ++i) {
      if (xinput_) x_pads[i] = xinput_->pad(i);
      if (sony_) h_pads[i] = sony_->pad(i);
    }

    std::array<std::optional<PadState>, PADS> merged;
    std::array<SlotEntry, PADS> next_entries{};
    usize out = 0;

    auto append_from = [&](const std::array<std::optional<PadState>, PADS>& src, SlotOwner owner) {
      for (usize i = 0; i < PADS && out < PADS; ++i) {
        if (!src[i].has_value()) continue;
        merged[out] = src[i];
        next_entries[out] = SlotEntry{.owner = owner, .backend_slot = i};
        ++out;
      }
    };

    if (prefer_hid_) {
      append_from(h_pads, SlotOwner::Hid);
      append_from(x_pads, SlotOwner::XInput);
    } else {
      append_from(x_pads, SlotOwner::XInput);
      append_from(h_pads, SlotOwner::Hid);
    }

    {
      std::lock_guard lock(table_->mutex);
      table_->entries = next_entries;
    }
    return merged[slot];
  }

  std::vector<KeyState> keys() override {
    return xinput_ ? xinput_->keys() : std::vector<KeyState>{};
  }

  Rumbler rumbler() const override {
    Rumbler xr = xinput_ ? xinput_->rumbler() : Rumbler{};
    Rumbler sr = sony_ ? sony_->rumbler() : Rumbler{};
    return [table = table_, xr = std::move(xr), sr = std::move(sr)](usize slot, u16 low, u16 high) {
      if (slot >= PADS) return;
      SlotEntry entry{};
      {
        std::lock_guard lock(table->mutex);
        entry = table->entries[slot];
      }
      if (entry.owner == SlotOwner::XInput && xr) {
        xr(entry.backend_slot, low, high);
      } else if (entry.owner == SlotOwner::Hid && sr) {
        sr(entry.backend_slot, low, high);
      }
    };
  }

 private:
  std::unique_ptr<Source> xinput_;
  std::unique_ptr<Source> sony_;
  bool prefer_hid_ = false;
  std::shared_ptr<SlotTable> table_ = std::make_shared<SlotTable>();
};

}  // namespace

bool is_sony_hid_path(std::wstring_view path) noexcept {
  return contains_ascii_icase(path, L"vid_054c") || contains_ascii_icase(path, L"vid&0002054c");
}

std::unique_ptr<Source> make_composite_source(
    std::unique_ptr<Source> xinput,
    std::unique_ptr<Source> sony,
    bool prefer_hid) {
  return std::make_unique<CompositeSource>(std::move(xinput), std::move(sony), prefer_hid);
}

}  // namespace larp::hle::gameinput::playstation
