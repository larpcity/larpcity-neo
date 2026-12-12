#include "larp/hle/modules/gameinput/playstation.h"

#include <array>
#include <vector>

#include "larp/hle/modules/gameinput/ps5_trigger.h"
#include "check.h"

namespace {

using namespace larp::hle::gameinput;
using namespace larp::hle::gameinput::playstation;
using namespace larp::hle::gameinput::ps5_trigger;

std::vector<larp::u8> make_dualsense_usb(std::array<larp::u8, 4> sticks,
                                         std::array<larp::u8, 2> triggers_lr,
                                         std::array<larp::u8, 3> buttons) {
  std::vector<larp::u8> r(64, 0u);
  r[0] = 0x01u;
  r[1] = sticks[0];
  r[2] = sticks[1];
  r[3] = sticks[2];
  r[4] = sticks[3];
  r[5] = triggers_lr[0];
  r[6] = triggers_lr[1];
  r[8] = buttons[0];
  r[9] = buttons[1];
  r[10] = buttons[2];
  return r;
}

TEST(ps5_trigger_encodings_and_decoding) {
  CHECK(encode(Trigger::Off()) == (std::array<larp::u8, 11>{0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));

  const auto weapon = encode(Trigger::Weapon(2, 6, 8));
  CHECK(weapon == (std::array<larp::u8, 11>{0x25, 0x44, 0x00, 0x07, 0, 0, 0, 0, 0, 0, 0}));

  const auto vib = encode(Trigger::Vibration(4, 8, 30));
  CHECK(vib[0] == 0x26);
  CHECK(vib[1] == 0xF0);
  CHECK(vib[2] == 0x03);
  CHECK(vib[9] == 30);

  std::array<larp::u8, 16> raw{};
  raw[0] = 2;
  raw[1] = 6;
  raw[2] = 8;
  const auto dec = decode(4, raw);
  REQUIRE(dec.has_value());
  CHECK(*dec == Trigger::Weapon(2, 6, 8));
  CHECK(!decode(0, raw).has_value());
}

TEST(ps5_trigger_intensity_scaling) {
  CHECK(parse_intensity(std::nullopt) == Intensity::Strong);
  CHECK(parse_intensity(" Medium ") == Intensity::Medium);
  CHECK(parse_intensity(" LOW ") == Intensity::Weak);
  CHECK(parse_intensity("off ") == Intensity::Off);

  const auto weapon = encode(Trigger::Weapon(2, 6, 8));
  CHECK(scale_encoded(weapon, Intensity::Strong) == weapon);
  CHECK(scale_encoded(weapon, Intensity::Medium)[3] == 4);
  CHECK(scale_encoded(weapon, Intensity::Weak)[3] == 2);
  CHECK(scale_encoded(weapon, Intensity::Off) == (std::array<larp::u8, 11>{}));
}

TEST(playstation_device_ids_and_usb_parse) {
  CHECK(sony_of(0x054C, 0x0CE6) == Sony::DualSense);
  CHECK(sony_of(0x054C, 0x0DF2) == Sony::DualSense);
  CHECK(sony_of(0x054C, 0x09CC) == Sony::DualShock4);
  CHECK(!sony_of(0x045E, 0x028E).has_value());

  // Cross (0x20) + D-pad Up (hat=0) + L2=255 + R2=128 + Touchpad click (byte2 & 0x02)
  const auto report = make_dualsense_usb({128, 128, 128, 128}, {255, 128}, {0x20, 0x00, 0x02});
  const auto parsed = parse(Sony::DualSense, report, false);
  REQUIRE(parsed.has_value());
  CHECK((parsed->buttons & A) != 0);
  CHECK((parsed->buttons & UP) != 0);
  CHECK((parsed->buttons & VIEW) != 0);
  CHECK(parsed->left_trigger > 0.99f);
  CHECK(parsed->right_trigger > 0.49f && parsed->right_trigger < 0.51f);
}

TEST(playstation_rumble_triggers_lightbar_and_bt_crc) {
  const auto weapon = encode(Trigger::Weapon(2, 6, 8));
  const Triggers tr{.left = effect_off(), .right = weapon};
  const auto usb = rumble_report_with_lightbar(
      Sony::DualSense, false, 48, 0x4000, 0x8000, tr, std::array<larp::u8, 3>{0x10, 0x20, 0x30});
  CHECK(usb.size() == 48);
  CHECK(usb[0] == 0x02);
  CHECK((usb[1] & 0x0F) == 0x0F);  // motors + right + left trigger flags
  CHECK(usb[3] == 0x80);           // high
  CHECK(usb[4] == 0x40);           // low
  CHECK((usb[2] & 0x04) != 0);     // lightbar flag
  CHECK(usb[45] == 0x10);
  CHECK(usb[46] == 0x20);
  CHECK(usb[47] == 0x30);

  const auto bt = rumble_report_with_lightbar(
      Sony::DualSense, true, 78, 0x1200, 0x3400, tr, std::nullopt);
  CHECK(bt.size() == 78);
  CHECK(bt[0] == 0x31);
  const larp::u32 expected_crc = crc32_bt(0xA2, std::span<const larp::u8>(bt.data(), 74));
  const larp::u32 got_crc = static_cast<larp::u32>(bt[74]) | (static_cast<larp::u32>(bt[75]) << 8) |
                            (static_cast<larp::u32>(bt[76]) << 16) | (static_cast<larp::u32>(bt[77]) << 24);
  CHECK(got_crc == expected_crc);

  const auto rel = release_report(Sony::DualSense, false, 48, true);
  CHECK(rel[11] == 0x05);
  CHECK(rel[22] == 0x05);

  const auto trans = resolve_trigger_transition(Triggers{.left = weapon, .right = {}}, Triggers{});
  CHECK(trans.left[0] == 0x05);
  CHECK(trans.right[0] == 0x00);
}

struct FakeRumbleCall {
  larp::usize slot = 0;
  larp::u16 low = 0;
  larp::u16 high = 0;
};

class FakeSource final : public Source {
 public:
  std::array<std::optional<PadState>, PADS> pads;
  std::vector<FakeRumbleCall>* calls = nullptr;

  std::optional<PadState> pad(larp::usize slot) override {
    return (slot < PADS) ? pads[slot] : std::nullopt;
  }

  std::vector<KeyState> keys() override { return {}; }

  Rumbler rumbler() const override {
    return [c = calls](larp::usize slot, larp::u16 low, larp::u16 high) {
      if (c != nullptr) c->push_back(FakeRumbleCall{slot, low, high});
    };
  }
};

TEST(playstation_sony_hid_path_filter) {
  CHECK(is_sony_hid_path(L"\\\\?\\hid#vid_054c&pid_0ce6#7&1234#"));
  CHECK(is_sony_hid_path(L"\\\\?\\HID#VID_054C&PID_0DF2#8&abcd#"));
  CHECK(is_sony_hid_path(L"\\\\?\\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6#"));
  CHECK(!is_sony_hid_path(L"\\\\?\\hid#vid_046d&pid_c539#"));
  CHECK(!is_sony_hid_path(L"\\\\?\\hid#vid_1532&pid_0084#"));
  CHECK(!is_sony_hid_path(L""));
}

TEST(playstation_composite_source_slots_and_rumble_isolation) {
  // Case 1: Xbox on XInput 0 + DualSense on HID 0 (prefer_hid = false).
  // Both must be reachable (slot 0 = Xbox, slot 1 = DualSense) with isolated rumble.
  {
    std::vector<FakeRumbleCall> x_calls;
    std::vector<FakeRumbleCall> h_calls;
    auto xin = std::make_unique<FakeSource>();
    auto hid = std::make_unique<FakeSource>();
    xin->calls = &x_calls;
    hid->calls = &h_calls;
    xin->pads[0] = PadState{.buttons = A};
    hid->pads[0] = PadState{.buttons = B};

    auto comp = make_composite_source(std::move(xin), std::move(hid), false);
    auto rumbler = comp->rumbler();

    const auto p0 = comp->pad(0);
    const auto p1 = comp->pad(1);
    REQUIRE(p0.has_value());
    REQUIRE(p1.has_value());
    CHECK(p0->buttons == A);
    CHECK(p1->buttons == B);
    CHECK(!comp->pad(2).has_value());

    rumbler(0, 100, 200);
    rumbler(1, 300, 400);
    REQUIRE(x_calls.size() == 1);
    REQUIRE(h_calls.size() == 1);
    CHECK(x_calls[0].slot == 0 && x_calls[0].low == 100 && x_calls[0].high == 200);
    CHECK(h_calls[0].slot == 0 && h_calls[0].low == 300 && h_calls[0].high == 400);
  }

  // Case 2: Single DualSense (HID 0, XInput empty) gets slot 0 and only HID rumble.
  {
    std::vector<FakeRumbleCall> x_calls;
    std::vector<FakeRumbleCall> h_calls;
    auto xin = std::make_unique<FakeSource>();
    auto hid = std::make_unique<FakeSource>();
    xin->calls = &x_calls;
    hid->calls = &h_calls;
    hid->pads[0] = PadState{.buttons = X};

    auto comp = make_composite_source(std::move(xin), std::move(hid), false);
    auto rumbler = comp->rumbler();
    const auto p0 = comp->pad(0);
    REQUIRE(p0.has_value());
    CHECK(p0->buttons == X);

    rumbler(0, 500, 600);
    CHECK(x_calls.empty());
    REQUIRE(h_calls.size() == 1);
    CHECK(h_calls[0].slot == 0);
  }

  // Case 3: prefer_hid = true puts DualSense first and routes slot 0 rumble to HID only.
  {
    std::vector<FakeRumbleCall> x_calls;
    std::vector<FakeRumbleCall> h_calls;
    auto xin = std::make_unique<FakeSource>();
    auto hid = std::make_unique<FakeSource>();
    xin->calls = &x_calls;
    hid->calls = &h_calls;
    xin->pads[0] = PadState{.buttons = A};
    hid->pads[0] = PadState{.buttons = B};

    auto comp = make_composite_source(std::move(xin), std::move(hid), true);
    auto rumbler = comp->rumbler();
    REQUIRE(comp->pad(0).has_value());
    REQUIRE(comp->pad(1).has_value());
    CHECK(comp->pad(0)->buttons == B);
    CHECK(comp->pad(1)->buttons == A);

    rumbler(0, 111, 222);
    rumbler(1, 333, 444);
    REQUIRE(h_calls.size() == 1);
    REQUIRE(x_calls.size() == 1);
    CHECK(h_calls[0].slot == 0 && h_calls[0].low == 111);
    CHECK(x_calls[0].slot == 0 && x_calls[0].low == 333);
  }
}

}  // namespace
