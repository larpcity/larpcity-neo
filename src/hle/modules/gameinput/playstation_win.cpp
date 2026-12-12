#include "larp/hle/modules/gameinput/playstation.h"

#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cwctype>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "larp/core/log.h"
#include "larp/core/platform.h"

namespace larp::hle::gameinput::playstation {
namespace {

struct HidAttributes {
  ULONG size;
  USHORT vendor_id;
  USHORT product_id;
  USHORT version_number;
};

struct HidCaps {
  USHORT usage;
  USHORT usage_page;
  USHORT input_report_byte_length;
  USHORT output_report_byte_length;
  USHORT feature_report_byte_length;
  USHORT reserved[17];
  USHORT number_link_collection_nodes;
  USHORT number_input_button_caps;
  USHORT number_input_value_caps;
  USHORT number_input_data_indices;
  USHORT number_output_button_caps;
  USHORT number_output_value_caps;
  USHORT number_output_data_indices;
  USHORT number_feature_button_caps;
  USHORT number_feature_value_caps;
  USHORT number_feature_data_indices;
};

struct SpDeviceInterfaceData {
  DWORD cb_size;
  GUID interface_class_guid;
  DWORD flags;
  ULONG_PTR reserved;
};

using HidDGetHidGuidFn = void(__stdcall*)(GUID*);
using HidDGetAttributesFn = BOOLEAN(__stdcall*)(HANDLE, HidAttributes*);
using HidDGetPreparsedDataFn = BOOLEAN(__stdcall*)(HANDLE, void**);
using HidDFreePreparsedDataFn = BOOLEAN(__stdcall*)(void*);
using HidDGetFeatureFn = BOOLEAN(__stdcall*)(HANDLE, PVOID, ULONG);
using HidPGetCapsFn = LONG(__stdcall*)(void*, HidCaps*);

using SetupDiGetClassDevsWFn = void*(__stdcall*)(const GUID*, PCWSTR, HWND, DWORD);
using SetupDiEnumDeviceInterfacesFn =
    BOOL(__stdcall*)(void*, void*, const GUID*, DWORD, SpDeviceInterfaceData*);
using SetupDiGetDeviceInterfaceDetailWFn =
    BOOL(__stdcall*)(void*, SpDeviceInterfaceData*, void*, DWORD, DWORD*, void*);
using SetupDiDestroyDeviceInfoListFn = BOOL(__stdcall*)(void*);

struct HidApi {
  HMODULE hid = nullptr;
  HMODULE setupapi = nullptr;
  HidDGetHidGuidFn get_hid_guid = nullptr;
  HidDGetAttributesFn get_attributes = nullptr;
  HidDGetPreparsedDataFn get_preparsed_data = nullptr;
  HidDFreePreparsedDataFn free_preparsed_data = nullptr;
  HidDGetFeatureFn get_feature = nullptr;
  HidPGetCapsFn get_caps = nullptr;
  SetupDiGetClassDevsWFn get_class_devs = nullptr;
  SetupDiEnumDeviceInterfacesFn enum_interfaces = nullptr;
  SetupDiGetDeviceInterfaceDetailWFn get_interface_detail = nullptr;
  SetupDiDestroyDeviceInfoListFn destroy_info_list = nullptr;
  bool ok = false;
};

template <typename Fn>
Fn load_fn(HMODULE mod, const char* name) noexcept {
  return reinterpret_cast<Fn>(GetProcAddress(mod, name));
}

const HidApi& hid_api() {
  static const HidApi api = [] {
    HidApi a{};
    a.hid = LoadLibraryW(L"hid.dll");
    a.setupapi = LoadLibraryW(L"setupapi.dll");
    if (a.hid == nullptr || a.setupapi == nullptr) return a;
    a.get_hid_guid = load_fn<HidDGetHidGuidFn>(a.hid, "HidD_GetHidGuid");
    a.get_attributes = load_fn<HidDGetAttributesFn>(a.hid, "HidD_GetAttributes");
    a.get_preparsed_data = load_fn<HidDGetPreparsedDataFn>(a.hid, "HidD_GetPreparsedData");
    a.free_preparsed_data = load_fn<HidDFreePreparsedDataFn>(a.hid, "HidD_FreePreparsedData");
    a.get_feature = load_fn<HidDGetFeatureFn>(a.hid, "HidD_GetFeature");
    a.get_caps = load_fn<HidPGetCapsFn>(a.hid, "HidP_GetCaps");
    a.get_class_devs = load_fn<SetupDiGetClassDevsWFn>(a.setupapi, "SetupDiGetClassDevsW");
    a.enum_interfaces = load_fn<SetupDiEnumDeviceInterfacesFn>(a.setupapi, "SetupDiEnumDeviceInterfaces");
    a.get_interface_detail = load_fn<SetupDiGetDeviceInterfaceDetailWFn>(a.setupapi, "SetupDiGetDeviceInterfaceDetailW");
    a.destroy_info_list = load_fn<SetupDiDestroyDeviceInfoListFn>(a.setupapi, "SetupDiDestroyDeviceInfoList");
    a.ok = a.get_hid_guid && a.get_attributes && a.get_preparsed_data && a.free_preparsed_data && a.get_feature &&
           a.get_caps && a.get_class_devs && a.enum_interfaces && a.get_interface_detail && a.destroy_info_list;
    return a;
  }();
  return api;
}

bool path_has_bthenum(std::wstring_view path) noexcept {
  constexpr std::wstring_view needle = L"BTHENUM";
  if (path.size() < needle.size()) return false;
  for (usize i = 0; i + needle.size() <= path.size(); ++i) {
    bool match = true;
    for (usize j = 0; j < needle.size(); ++j) {
      if (std::towupper(path[i + j]) != needle[j]) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

std::string wide_to_utf8(std::wstring_view w) {
  if (w.empty()) return {};
  const int need = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
  if (need <= 0) return {};
  std::string out(static_cast<usize>(need), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), need, nullptr, nullptr);
  return out;
}

struct DeviceSlot {
  bool active = false;
  std::wstring path;
  Sony pad = Sony::DualSense;
  bool bluetooth = false;
  usize input_len = 64;
  usize output_len = 64;
  HANDLE write_handle = INVALID_HANDLE_VALUE;
  std::shared_ptr<std::atomic<bool>> alive;
  std::optional<PadState> state;
  u32 packet = 0;

  u16 last_low = 0;
  u16 last_high = 0;
  Triggers last_triggers{};
  std::optional<std::array<u8, 3>> last_lightbar;
  bool has_sent = false;
};

std::mutex& slots_mutex() {
  static std::mutex mu;
  return mu;
}

std::array<DeviceSlot, PADS>& device_slots() {
  static std::array<DeviceSlot, PADS> s{};
  return s;
}

std::atomic<usize>& active_count() {
  static std::atomic<usize> n{0};
  return n;
}

void recount_active_locked() {
  usize n = 0;
  for (const auto& s : device_slots()) {
    if (s.active) ++n;
  }
  active_count().store(n, std::memory_order_release);
}

void reader_thread_fn(usize slot_idx, HANDLE read_handle, std::shared_ptr<std::atomic<bool>> alive, Sony pad,
                      bool bluetooth, usize input_len, usize feature_len) {
  thread::set_name("gameinput: sony hid");
  if (bluetooth && feature_len > 0) {
    const auto& api = hid_api();
    std::vector<u8> feat(feature_len, 0u);
    feat[0] = full_reports_feature(pad);
    api.get_feature(read_handle, feat.data(), static_cast<ULONG>(feat.size()));
  }

  std::vector<u8> buf(std::max<usize>(input_len, 64), 0u);
  while (alive->load(std::memory_order_acquire)) {
    DWORD got = 0;
    if (!ReadFile(read_handle, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr) || got == 0) {
      break;
    }
    const std::span<const u8> report(buf.data(), static_cast<usize>(got));
    if (pad == Sony::DualShock4 && dongle_empty(report)) {
      std::lock_guard lock(slots_mutex());
      auto& s = device_slots()[slot_idx];
      if (s.alive == alive && s.state.has_value()) {
        s.state.reset();
        ++s.packet;
      }
      continue;
    }
    if (auto parsed = parse(pad, report, bluetooth)) {
      std::lock_guard lock(slots_mutex());
      auto& s = device_slots()[slot_idx];
      if (s.alive != alive) break;
      if (!s.state.has_value() || !(*s.state == *parsed)) {
        s.state = *parsed;
        ++s.packet;
      }
    }
  }

  CloseHandle(read_handle);
  {
    std::lock_guard lock(slots_mutex());
    auto& s = device_slots()[slot_idx];
    if (s.alive == alive) {
      alive->store(false, std::memory_order_release);
      if (s.write_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(s.write_handle);
        s.write_handle = INVALID_HANDLE_VALUE;
      }
      s.active = false;
      s.path.clear();
      s.state.reset();
      ++s.packet;
      recount_active_locked();
    }
  }
}

void scan_once() {
  const auto& api = hid_api();
  if (!api.ok) return;

  GUID hid_guid{};
  api.get_hid_guid(&hid_guid);
  constexpr DWORD kDigcfPresent = 0x00000002u;
  constexpr DWORD kDigcfDeviceInterface = 0x00000010u;
  void* devs = api.get_class_devs(&hid_guid, nullptr, nullptr, kDigcfPresent | kDigcfDeviceInterface);
  if (devs == INVALID_HANDLE_VALUE || devs == nullptr) return;

  struct Candidate {
    std::wstring path;
    Sony pad = Sony::DualSense;
    u16 vid = 0;
    u16 pid = 0;
    bool bluetooth = false;
    usize input_len = 64;
    usize output_len = 64;
    usize feature_len = 0;
    HANDLE h_read = INVALID_HANDLE_VALUE;
  };
  std::vector<Candidate> found;

  SpDeviceInterfaceData if_data{};
  if_data.cb_size = sizeof(SpDeviceInterfaceData);
  for (DWORD idx = 0; api.enum_interfaces(devs, nullptr, &hid_guid, idx, &if_data); ++idx) {
    DWORD needed = 0;
    api.get_interface_detail(devs, &if_data, nullptr, 0, &needed, nullptr);
    if (needed < sizeof(DWORD) + sizeof(wchar_t)) continue;

    std::vector<u8> detail_buf(needed, 0u);
    DWORD* cb_ptr = reinterpret_cast<DWORD*>(detail_buf.data());
#if defined(_WIN64)
    *cb_ptr = 8;
#else
    *cb_ptr = 6;
#endif
    if (!api.get_interface_detail(devs, &if_data, detail_buf.data(), needed, nullptr, nullptr)) continue;
    const wchar_t* dev_path_w = reinterpret_cast<const wchar_t*>(detail_buf.data() + sizeof(DWORD));
    std::wstring dev_path(dev_path_w);
    if (!is_sony_hid_path(dev_path)) continue;

    {
      std::lock_guard lock(slots_mutex());
      bool already = false;
      for (const auto& s : device_slots()) {
        if (s.active && s.path == dev_path) {
          already = true;
          break;
        }
      }
      if (already) continue;
    }

    HANDLE h_read =
        CreateFileW(dev_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h_read == INVALID_HANDLE_VALUE) continue;

    HidAttributes attrs{};
    attrs.size = sizeof(HidAttributes);
    std::optional<Sony> sony;
    if (api.get_attributes(h_read, &attrs)) sony = sony_of(attrs.vendor_id, attrs.product_id);
    if (!sony.has_value()) {
      CloseHandle(h_read);
      continue;
    }

    void* ppd = nullptr;
    HidCaps caps{};
    bool got_caps = false;
    if (api.get_preparsed_data(h_read, &ppd) && ppd != nullptr) {
      got_caps = api.get_caps(ppd, &caps) >= 0;
      api.free_preparsed_data(ppd);
    }
    if (!got_caps || caps.usage_page != 0x01u || (caps.usage != 0x05u && caps.usage != 0x04u)) {
      CloseHandle(h_read);
      continue;
    }

    const bool bluetooth = (caps.output_report_byte_length > 64) || path_has_bthenum(dev_path);
    found.push_back(Candidate{
        .path = std::move(dev_path),
        .pad = *sony,
        .vid = attrs.vendor_id,
        .pid = attrs.product_id,
        .bluetooth = bluetooth,
        .input_len = caps.input_report_byte_length,
        .output_len = caps.output_report_byte_length,
        .feature_len = caps.feature_report_byte_length,
        .h_read = h_read,
    });
  }
  api.destroy_info_list(devs);

  // Prefer DualSense / DualSense Edge over DualShock 4 so DualSense takes slot 0.
  std::stable_sort(found.begin(), found.end(), [](const Candidate& a, const Candidate& b) noexcept {
    return a.pad == Sony::DualSense && b.pad != Sony::DualSense;
  });

  for (auto& c : found) {
    HANDLE h_write = CreateFileW(c.path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, 0, nullptr);

    std::optional<usize> free_slot;
    auto alive = std::make_shared<std::atomic<bool>>(true);
    {
      std::lock_guard lock(slots_mutex());
      for (usize i = 0; i < PADS; ++i) {
        if (!device_slots()[i].active) {
          free_slot = i;
          auto& s = device_slots()[i];
          s.active = true;
          s.path = c.path;
          s.pad = c.pad;
          s.bluetooth = c.bluetooth;
          s.input_len = c.input_len;
          s.output_len = c.output_len;
          s.write_handle = h_write;
          s.alive = alive;
          s.state.reset();
          s.last_low = 0;
          s.last_high = 0;
          s.last_triggers = {};
          s.last_lightbar.reset();
          s.has_sent = false;
          recount_active_locked();
          break;
        }
      }
    }
    if (!free_slot.has_value()) {
      if (h_write != INVALID_HANDLE_VALUE) CloseHandle(h_write);
      CloseHandle(c.h_read);
      continue;
    }

    LARP_LOG(Info, "gameinput", "PlayStation pad connected",
             log_arg("slot", *free_slot),
             log_arg("pad", sony_name(c.pad)),
             log_arg("vid", c.vid),
             log_arg("pid", c.pid),
             log_arg("transport", c.bluetooth ? "Bluetooth" : "USB"),
             log_arg("path", wide_to_utf8(c.path)));

    std::thread(reader_thread_fn, *free_slot, c.h_read, std::move(alive), c.pad, c.bluetooth,
                c.input_len, c.feature_len)
        .detach();
  }
}

void ensure_scanner_started() {
  static const bool started = [] {
    scan_once();
    std::thread([] {
      thread::set_name("gameinput: sony scan");
      for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(2));
        scan_once();
      }
    }).detach();
    return true;
  }();
  (void)started;
}

class SonyHidSource final : public Source {
 public:
  SonyHidSource() { ensure_scanner_started(); }
  ~SonyHidSource() override { playstation::stop_rumble(); }

  std::optional<PadState> pad(usize slot) override {
    if (slot >= PADS) return std::nullopt;
    std::lock_guard lock(slots_mutex());
    const auto& s = device_slots()[slot];
    if (!s.active || !s.state.has_value()) {
      return std::nullopt;
    }
    return *s.state;
  }

  std::vector<KeyState> keys() override { return {}; }

  Rumbler rumbler() const override {
    return [](usize slot, u16 low, u16 high) { rumble(slot, low, high); };
  }
};

}  // namespace

bool present() noexcept { return active_count().load(std::memory_order_acquire) > 0; }

void rumble(usize slot, u16 low, u16 high) {
  if (slot >= PADS) return;
  const Triggers wanted_triggers = hooks_enabled() ? triggers() : Triggers{};
  const std::optional<std::array<u8, 3>> wanted_lb = hooks_enabled() ? lightbar() : std::nullopt;

  HANDLE h_write = INVALID_HANDLE_VALUE;
  std::vector<u8> report;
  {
    std::lock_guard lock(slots_mutex());
    auto& s = device_slots()[slot];
    if (!s.active || s.write_handle == INVALID_HANDLE_VALUE) return;
    const Triggers next_triggers = resolve_trigger_transition(s.last_triggers, wanted_triggers);
    const bool changed = !s.has_sent || s.last_low != low || s.last_high != high ||
                         !(s.last_triggers == next_triggers) || s.last_lightbar != wanted_lb;
    if (!changed) return;

    h_write = s.write_handle;
    report = rumble_report_with_lightbar(s.pad, s.bluetooth, s.output_len, low, high, next_triggers, wanted_lb);
    s.last_low = low;
    s.last_high = high;
    s.last_triggers = wanted_triggers;
    s.last_lightbar = wanted_lb;
    s.has_sent = true;
  }
  if (h_write != INVALID_HANDLE_VALUE && !report.empty()) {
    DWORD written = 0;
    WriteFile(h_write, report.data(), static_cast<DWORD>(report.size()), &written, nullptr);
  }
}

void stop_rumble() {
  std::lock_guard lock(slots_mutex());
  for (auto& s : device_slots()) {
    if (!s.active || s.write_handle == INVALID_HANDLE_VALUE) continue;
    const bool reset_lb = s.last_lightbar.has_value();
    const std::vector<u8> report = release_report(s.pad, s.bluetooth, s.output_len, reset_lb);
    DWORD written = 0;
    WriteFile(s.write_handle, report.data(), static_cast<DWORD>(report.size()), &written, nullptr);
    s.last_low = 0;
    s.last_high = 0;
    s.last_triggers = {};
    s.has_sent = false;
  }
}

std::unique_ptr<Source> start_hid_only_source() { return std::make_unique<SonyHidSource>(); }

}  // namespace larp::hle::gameinput::playstation
