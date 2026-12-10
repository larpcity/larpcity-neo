// larp-gpu slfg.rs (see slfg.h).
#include "larp/gpu/slfg.h"

#include <windows.h>
// windows.h first.
#include <softpub.h>
#include <wintrust.h>

#include <algorithm>
#include <atomic>
#include <cwctype>
#include <format>
#include <mutex>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/mfg.h"

#pragma comment(lib, "wintrust.lib")

namespace larp::gpu::slfg {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view kModule = "larp_gpu::slfg";
constexpr std::string_view kInterposer = "sl.interposer.dll";
// The project id NGX is given (engine "custom", no NVIDIA application id).
constexpr const char* kProjectId = "4e1b7a3c-52d9-4f60-8c2e-91a7d3b5f04c";
constexpr const char* kEngineVersion = "larp 0.1";
// Frame generation wants viewport 0.
constexpr u32 kViewportFg = 0;
// D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: the state of rest of the
// input copies of dlssfg.
constexpr u32 kInputState = 0x40;
// What Streamline loads from its folder for frame generation, besides the
// interposer.
constexpr std::array<std::string_view, 4> kPlugins{"sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"};

SlfgHooks g_hooks;

void say(Level level, std::string_view text) { log_text(level, kModule, text); }
#define SAY_ONCE(level, text)                         \
  do {                                                \
    static std::once_flag once_;                      \
    std::call_once(once_, [&] { say(level, text); }); \
  } while (false)

std::optional<std::wstring> wide_var(const wchar_t* name) {
  const DWORD n = GetEnvironmentVariableW(name, nullptr, 0);
  if (n == 0) return std::nullopt;
  std::wstring v(n, L'\0');
  v.resize(GetEnvironmentVariableW(name, v.data(), n));
  if (v.empty()) return std::nullopt;
  return v;
}

struct Sl {
  HMODULE module = nullptr;
  abi::SlInit init = nullptr;
  abi::SlIsFeatureSupported is_feature_supported = nullptr;
  abi::SlSetTagForFrame set_tag_for_frame = nullptr;
  abi::SlGetFeatureRequirements get_feature_requirements = nullptr;
  abi::SlGetFeatureVersion get_feature_version = nullptr;
  abi::SlUpgradeInterface upgrade_interface = nullptr;
  abi::SlSetConstants set_constants = nullptr;
  abi::SlGetNativeInterface get_native_interface = nullptr;
  abi::SlGetFeatureFunction get_feature_function = nullptr;
  abi::SlGetNewFrameToken get_new_frame_token = nullptr;
  abi::SlSetD3DDevice set_d3d_device = nullptr;
};

struct Functions {
  abi::SlDlssgSetOptions dlssg_set_options = nullptr;
  abi::SlDlssgGetState dlssg_get_state = nullptr;
  abi::SlReflexSetOptions reflex_set_options = nullptr;
  abi::SlReflexSleep reflex_sleep = nullptr;
  abi::SlPclSetMarker pcl_set_marker = nullptr;
};

// Set once (by init or device_made; tests replace them).
Sl g_sl_store;
std::atomic<const Sl*> g_sl{nullptr};
Functions g_functions_store;
std::atomic<const Functions*> g_functions{nullptr};

std::atomic<bool> g_preferred{false};
// slInit said DLSS-G and Reflex are supported on this adapter.
std::atomic<bool> g_supported{false};
// The device was handed over and the functions found.
std::atomic<bool> g_fg_ready{false};
std::atomic<bool> g_reflex_ready{false};
// Our swap chain is Streamline's proxy.
std::atomic<bool> g_swap_chain_proxied{false};
// Why Streamline is not in, for the menu's status (first said only).
std::mutex g_why_lock;
std::optional<std::string> g_why_not;
void why_not(std::string why) {
  const std::lock_guard held(g_why_lock);
  if (!g_why_not) g_why_not = std::move(why);
}
// The card Streamline's support was checked on.
std::optional<LUID> g_checked_on;
// The proxies (held for the process).
ID3D12Device* g_proxy_device = nullptr;
ID3D12CommandQueue* g_proxy_queue = nullptr;

struct State {
  // Frame generation on, and the frames generated to each it was asked.
  bool on = false;
  u32 generated = 0;
  // The most the card generates natively, as DLSS-G reported (0: not asked).
  u32 native_most = 0;
  // The most the card generates, within DLSS-G and the unlocker (0: not asked).
  u32 most = 0;
  // slDLSSGSetOptions stepped down from a rejected higher count.
  bool stepped_down = false;
  // The input copies tagged last: kept until a later present.
  std::vector<std::shared_ptr<void>> kept;
  // Render, motion-vector and output sizes of the last usable present.
  std::optional<std::array<std::array<u32, 2>, 3>> previous_sizes;
};
std::mutex g_state_lock;
State g_state;
std::atomic<u32> g_fg_per{1};
std::atomic<u32> g_fg_status{0};

std::string version_text(const abi::Version& v) { return std::format("{}.{}.{}", v.major, v.minor, v.build); }

std::optional<fs::path> exe_dir() {
  std::wstring path(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (n == 0) return std::nullopt;
    if (n < path.size()) {
      path.resize(n);
      break;
    }
    path.resize(path.size() * 2);
  }
  return fs::path(path).parent_path();
}

// The usual places of Streamline's folder, in the order they are tried.
std::vector<fs::path> usual_dirs() {
  std::vector<fs::path> candidates;
  if (const auto exe = exe_dir()) {
    candidates.push_back(*exe / "streamline");
    candidates.push_back(*exe / "dlss");
  }
  if (const auto dlss = wide_var(L"LARP_DLSS_PATH")) candidates.emplace_back(*dlss);
  return candidates;
}

bool is_file(const fs::path& p) {
  std::error_code ec;
  return fs::is_regular_file(p, ec);
}

void CALLBACK_log(u32 kind, const char* message) {
  if (message == nullptr) return;
  std::string_view text(message);
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '\t'))
    text.remove_suffix(1);
  // (Every plugin in the folder that was not asked for says so.)
  if (text.find("since it is was not requested by the host") != std::string_view::npos) return;
  static std::atomic<u64> said{0};
  if (kind == abi::kLogError || kind == abi::kLogWarn) {
    // A bound: Streamline repeats itself every frame when unhappy.
    const u64 n = said.fetch_add(1, std::memory_order_relaxed);
    if (n < 200 || n % 1000 == 0) log_text(kind == abi::kLogError ? Level::Error : Level::Warn, "streamline", text);
  } else {
    log_text(Level::Debug, "streamline", text);
  }
}

void log_message(u32 kind, const char* message) { CALLBACK_log(kind, message); }

void present_error(const i32* error) {
  const i32 code = error != nullptr ? *error : 0;
  SAY_ONCE(Level::Warn, std::format("Streamline: DLSS Frame Generation: a present failed hresult={:#x}",
                                    static_cast<u32>(code)));
}

std::string requirements(const Sl& sl, u32 feature) {
  abi::FeatureRequirements r;
  if (sl.get_feature_requirements(feature, &r) != 0) return "?";
  return std::format("OS {} (needs {}), driver {} (needs {}){}{}", version_text(r.os_version_detected),
                     version_text(r.os_version_required), version_text(r.driver_version_detected),
                     version_text(r.driver_version_required),
                     (r.flags & abi::kRequiresHardwareScheduling) != 0 ? ", hardware GPU scheduling" : "",
                     (r.flags & abi::kRequiresVsyncOff) != 0 ? ", v-sync off" : "");
}

std::string narrow(const wchar_t* text, usize len) {
  const int bytes = WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(len), nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<usize>(std::max(bytes, 0)), '\0');
  WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(len), out.data(), bytes, nullptr, nullptr);
  return out;
}

// The card the host device is made on first: the first hardware card of
// DXGI's high-performance order, else DXGI's first card.
std::optional<std::pair<std::string, LUID>> default_adapter() {
  std::vector<std::optional<DXGI_ADAPTER_DESC1>> listed;
  IDXGIFactory6* factory = nullptr;
  if (SUCCEEDED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) {
    // As in create_host_device: the order ends at the first error.
    for (;;) {
      IDXGIAdapter1* adapter = nullptr;
      if (FAILED(factory->EnumAdapterByGpuPreference(static_cast<UINT>(listed.size()),
                                                     DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter))))
        break;
      DXGI_ADAPTER_DESC1 desc{};
      listed.push_back(SUCCEEDED(adapter->GetDesc1(&desc)) ? std::optional(desc) : std::nullopt);
      adapter->Release();
    }
    factory->Release();
  }
  std::optional<DXGI_ADAPTER_DESC1> desc;
  if (const auto at = detail::first_tried(listed)) {
    // A card without a description is tried there too; it has no LUID.
    desc = listed[*at];
    if (!desc) return std::nullopt;
  } else {
    IDXGIFactory1* f1 = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&f1)))) return std::nullopt;
    IDXGIAdapter1* adapter = nullptr;
    if (SUCCEEDED(f1->EnumAdapters1(0, &adapter))) {
      DXGI_ADAPTER_DESC1 d{};
      if (SUCCEEDED(adapter->GetDesc1(&d))) desc = d;
      adapter->Release();
    }
    f1->Release();
    if (!desc) return std::nullopt;
  }
  const usize len = std::wstring_view(desc->Description, std::size(desc->Description)).find(L'\0');
  return std::pair{narrow(desc->Description, len == std::wstring_view::npos ? std::size(desc->Description) : len),
                   desc->AdapterLuid};
}

// The interposer is NVIDIA's, by its Authenticode signature.
std::optional<std::string> verify_signature(const fs::path& path) {
  const std::wstring file = path.wstring();
  WINTRUST_FILE_INFO info{};
  info.cbStruct = sizeof info;
  info.pcwszFilePath = file.c_str();
  WINTRUST_DATA data{};
  data.cbStruct = sizeof data;
  data.dwUIChoice = WTD_UI_NONE;
  data.fdwRevocationChecks = WTD_REVOKE_NONE;
  data.dwUnionChoice = WTD_CHOICE_FILE;
  data.pFile = &info;
  data.dwStateAction = WTD_STATEACTION_VERIFY;
  data.dwProvFlags = WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE;
  GUID action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
  const LONG code = WinVerifyTrust(nullptr, &action, &data);
  data.dwStateAction = WTD_STATEACTION_CLOSE;
  WinVerifyTrust(nullptr, &action, &data);
  if (code == 0) return std::nullopt;
  return std::format("{} is not validly signed ({:#x}; LARP_STREAMLINE_VERIFY=0 skips the check)", path.string(),
                     static_cast<u32>(code));
}

std::optional<std::string> load(const fs::path& path, Sl& sl) {
  // Its own folder and System32 only, never the current folder.
  const HMODULE module =
      LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return std::format("{} did not load (error {})", kInterposer, GetLastError());
  std::optional<std::string> missing;
  const auto get = [&]<typename F>(F& into, const char* name) {
    const FARPROC f = GetProcAddress(module, name);
    if (f == nullptr && !missing) missing = std::format("{} has no {}", kInterposer, name);
    into = reinterpret_cast<F>(reinterpret_cast<void*>(f));
  };
  get(sl.init, "slInit");
  get(sl.is_feature_supported, "slIsFeatureSupported");
  get(sl.set_tag_for_frame, "slSetTagForFrame");
  get(sl.get_feature_requirements, "slGetFeatureRequirements");
  get(sl.get_feature_version, "slGetFeatureVersion");
  get(sl.upgrade_interface, "slUpgradeInterface");
  get(sl.set_constants, "slSetConstants");
  get(sl.get_native_interface, "slGetNativeInterface");
  get(sl.get_feature_function, "slGetFeatureFunction");
  get(sl.get_new_frame_token, "slGetNewFrameToken");
  get(sl.set_d3d_device, "slSetD3DDevice");
  if (missing) {
    FreeLibrary(module);
    return missing;
  }
  sl.module = module;
  return std::nullopt;
}

std::optional<std::string> load_and_init() {
  const std::optional<fs::path> folder = dir();
  if (!folder)
    return std::format("no {} found (LARP_STREAMLINE_DIR, <exe>\\streamline, <exe>\\dlss)", kInterposer);
  std::error_code ec;
  const fs::path path = fs::absolute(*folder / kInterposer, ec);
  if (ec) return ec.message();
  if (!is_file(path)) return std::format("no {} in {}", kInterposer, folder->string());
  if (const auto v = env::var(L"LARP_STREAMLINE_VERIFY"); v && switches::detail::trimmed(*v) == "0") {
    say(Level::Warn, "Streamline: the interposer's signature is not checked (LARP_STREAMLINE_VERIFY=0)");
  } else if (auto bad = verify_signature(path)) {
    return bad;
  }
  if (g_sl.load() != nullptr) return "Streamline was loaded twice";
  if (auto failed = load(path, g_sl_store)) return failed;
  g_sl.store(&g_sl_store);
  const Sl& sl = g_sl_store;
  std::optional<fs::path> dlss_dir = g_hooks.dlss_model_folder != nullptr ? g_hooks.dlss_model_folder() : std::nullopt;
  if (dlss_dir && !fs::is_directory(*dlss_dir, ec)) dlss_dir.reset();
  const std::vector<fs::path> search = detail::plugin_search_paths(*folder, dlss_dir ? &*dlss_dir : nullptr);
  std::vector<std::wstring> wide_dirs;
  for (const auto& p : search) wide_dirs.push_back(p.wstring());
  std::vector<const wchar_t*> paths;
  for (const auto& w : wide_dirs) paths.push_back(w.c_str());
  std::optional<std::wstring> log_dir = wide_var(L"LARP_STREAMLINE_LOG");
  if (log_dir && *log_dir == L"0") log_dir.reset();
  const std::array<u32, 3> features{abi::kFeatureDlssG, abi::kFeatureReflex, abi::kFeaturePcl};
  abi::Preferences preferences;
  preferences.log_level = log_dir ? abi::kLogVerbose : abi::kLogDefault;
  preferences.paths_to_plugins = paths.data();
  preferences.num_paths_to_plugins = static_cast<u32>(paths.size());
  preferences.path_to_logs_and_data = log_dir ? log_dir->c_str() : nullptr;
  preferences.log_message_callback = log_message;
  // No downloads (OTA): only what is in the folder runs.
  preferences.flags = abi::kDisableClStateTracking | abi::kDisableDebugText | abi::kUseManualHooking |
                      abi::kUseDxgiFactoryProxy | abi::kUseFrameBasedResourceTagging;
  preferences.features_to_load = features.data();
  preferences.num_features_to_load = static_cast<u32>(features.size());
  preferences.engine = abi::kEngineCustom;
  preferences.engine_version = kEngineVersion;
  preferences.project_id = kProjectId;
  preferences.render_api = abi::kRenderApiD3d12;
  if (const i32 code = sl.init(&preferences, abi::kSdkVersion); code != 0)
    return std::format("slInit failed: {} ({})", abi::result_name(code), code);
  const auto adapter = default_adapter();
  std::optional<LUID> luid;
  if (adapter) {
    luid = adapter->second;
    g_checked_on = luid;
  }
  const auto supported = [&](u32 feature, std::string_view name) {
    if (!luid) return false;
    abi::AdapterInfo info;
    info.device_luid = reinterpret_cast<const u8*>(&*luid);
    info.device_luid_size = sizeof(LUID);
    const i32 code = sl.is_feature_supported(feature, &info);
    const std::string needs = requirements(sl, feature);
    if (code == abi::kResultOk) {
      say(Level::Info, std::format("Streamline: {} is supported on this GPU requirements={}", name, needs));
      return true;
    }
    say(Level::Warn, std::format("Streamline: {} is not supported here: {} ({}) requirements={}", name,
                                 abi::result_name(code), code, needs));
    return false;
  };
  const bool framegen = supported(abi::kFeatureDlssG, "DLSS Frame Generation");
  const bool reflex = supported(abi::kFeatureReflex, "Reflex");
  say(Level::Info,
      std::format("Streamline loaded (manual hooking, no downloads) library={} adapter={} framegen={} reflex={}",
                  path.string(), adapter ? adapter->first : std::string("?"), framegen, reflex));
  if (!(framegen && reflex))
    return std::string("DLSS Frame Generation or Reflex is not supported on this adapter (see above)");
  g_supported.store(true, std::memory_order_release);
  return std::nullopt;
}

void log_version(const Sl& sl, u32 feature, std::string_view name) {
  abi::FeatureVersion version;
  if (sl.get_feature_version(feature, &version) == 0)
    say(Level::Info, std::format("Streamline: {} loaded streamline={} ngx={}", name, version_text(version.version_sl),
                                 version_text(version.version_ngx)));
}

ID3D12CommandQueue* proxied_queue(const Sl& sl, ID3D12Device* device) {
  void* raw = device;
  // On success `raw` is a new proxy that holds its own reference to the
  // device.
  const i32 code = sl.upgrade_interface(&raw);
  if (code != 0 || raw == nullptr || raw == device) {
    say(Level::Warn, std::format("Streamline: the device was not upgraded: {} ({})", abi::result_name(code), code));
    return nullptr;
  }
  auto* proxy_device = static_cast<ID3D12Device*>(raw);
  D3D12_COMMAND_QUEUE_DESC desc{};
  desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ID3D12CommandQueue* proxy_queue = nullptr;
  if (const HRESULT hr = proxy_device->CreateCommandQueue(&desc, IID_PPV_ARGS(&proxy_queue)); FAILED(hr)) {
    say(Level::Warn, std::format("Streamline: no queue from the device proxy error={:#x}", static_cast<u32>(hr)));
    proxy_device->Release();
    return nullptr;
  }
  void* native = nullptr;
  if (const i32 c = sl.get_native_interface(proxy_queue, &native); c != 0 || native == nullptr) {
    say(Level::Warn, std::format("Streamline: no native queue behind the proxy: {} ({})", abi::result_name(c), c));
    proxy_queue->Release();
    proxy_device->Release();
    return nullptr;
  }
  say(Level::Info, "Streamline: the direct queue was made through the device proxy (frame generation)");
  g_proxy_device = proxy_device;
  g_proxy_queue = proxy_queue;
  // The reference slGetNativeInterface added.
  return static_cast<ID3D12CommandQueue*>(native);
}

std::optional<abi::FrameToken*> frame_token(const Sl& sl, u32 index) {
  abi::FrameToken* token = nullptr;
  if (sl.get_new_frame_token(&token, &index) != 0 || token == nullptr) return std::nullopt;
  return token;
}

void switch_fg(const Functions& functions, State& state, bool on, u32 wanted, std::array<u32, 2> size) {
  const auto set_options = functions.dlssg_set_options;
  if (set_options == nullptr) return;
  const abi::ViewportHandle viewport(kViewportFg);
  on = on && wanted != 0;
  if (on && state.native_most == 0) {
    mfg::try_unlock_loaded_providers();
    abi::DlssgOptions options = abi::DlssgOptions::make(abi::kDlssgOn);
    options.num_back_buffers = buffers();
    options.color_width = size[0];
    options.color_height = size[1];
    abi::DlssgState s;
    const i32 code =
        functions.dlssg_get_state != nullptr ? functions.dlssg_get_state(&viewport, &s, &options) : -1;
    mfg::try_unlock_loaded_providers();
    const u32 native_most = code == 0 ? std::clamp(s.num_frames_to_generate_max, 1u, 5u) : 1;
    state.native_most = native_most;
    state.most = std::clamp(mfg::effective_max_generated(native_most), 1u, 5u);
    say(Level::Info, std::format("Streamline: DLSS Frame Generation: most frames generated to each on this card "
                                 "most={} native_most={} code={}",
                                 state.most, native_most, code));
  } else if (on && state.native_most != 0 && !state.stepped_down) {
    state.most = std::clamp(mfg::effective_max_generated(state.native_most), 1u, 5u);
  }
  const u32 generated = on ? std::min(wanted, std::max(state.most, 1u)) : 0;
  if (on == state.on && generated == state.generated) return;
  if (on) mfg::try_unlock_loaded_providers();
  const auto try_set = [&](bool enable, u32 count) {
    abi::DlssgOptions options = abi::DlssgOptions::make(enable ? abi::kDlssgOn : abi::kDlssgOff);
    options.num_frames_to_generate = std::max(count, 1u);
    options.flags = abi::kDlssgRetainResourcesWhenOff;
    options.num_back_buffers = buffers();
    options.color_width = size[0];
    options.color_height = size[1];
    options.on_error_callback = present_error;
    return set_options(&viewport, &options);
  };
  const bool was_on = state.on;
  const i32 code = try_set(on, generated);
  say(Level::Info, std::format("Streamline: DLSS Frame Generation switched on={} times={} code={} result={}", on,
                               on ? generated + 1 : 1, code, abi::result_name(code)));
  if (code == abi::kResultOk || code == abi::kResultWarnOutOfVram) {
    if (on && !was_on) mfg::try_unlock_loaded_providers();
    state.on = on;
    state.generated = generated;
    if (on && !mfg::gate_patched()) {
      mfg::try_unlock_loaded_providers();
      const u32 unlocked = std::clamp(mfg::effective_max_generated(std::max(state.native_most, 1u)), 1u, 5u);
      if (unlocked > state.most) {
        state.most = unlocked;
        say(Level::Info, std::format("Streamline: DLSS Frame Generation: Ada MFG gate unlocked after provider load "
                                     "most={}",
                                     state.most));
      }
    }
    if (!on) g_fg_per.store(1, std::memory_order_relaxed);
    return;
  }
  if (on && generated > 1) {
    std::vector<u32> fallbacks;
    const u32 native = std::clamp(state.native_most, 1u, 5u);
    if (generated > native) fallbacks.push_back(native);
    const u32 last = fallbacks.empty() ? generated : fallbacks.back();
    if (last > 1) fallbacks.push_back(1);
    for (const u32 fallback : fallbacks) {
      const i32 c = try_set(true, fallback);
      say(Level::Warn, std::format("Streamline: slDLSSGSetOptions stepped down generated frames requested_times={} "
                                   "fallback_times={} code={} result={}",
                                   generated + 1, fallback + 1, c, abi::result_name(c)));
      if (c == abi::kResultOk || c == abi::kResultWarnOutOfVram) {
        state.on = true;
        state.generated = fallback;
        state.most = std::min(state.most, fallback);
        state.stepped_down = true;
        return;
      }
    }
  }
}

}  // namespace

void set_slfg_hooks(const SlfgHooks& hooks) noexcept { g_hooks = hooks; }

bool backend_streamline() {
  static const bool asked = [] {
    const auto v = env::var(L"LARP_FG_BACKEND");
    const bool on = detail::asks_streamline(v ? std::optional<std::string_view>(*v) : std::nullopt);
    if (on) say(Level::Info, "frame generation: Streamline backend asked for (LARP_FG_BACKEND=streamline)");
    return on;
  }();
  return asked || g_preferred.load(std::memory_order_acquire);
}

void prefer() noexcept { g_preferred.store(true, std::memory_order_release); }

bool live() noexcept {
  return g_fg_ready.load(std::memory_order_acquire) && g_swap_chain_proxied.load(std::memory_order_acquire);
}
bool ready() noexcept { return g_fg_ready.load(std::memory_order_acquire); }
bool reflex_ready() noexcept { return g_reflex_ready.load(std::memory_order_acquire); }

u32 buffers() {
  static const u32 n = [] {
    const auto v = env::var(L"LARP_SL_BUFFERS");
    return detail::buffers_from(v ? std::optional<std::string_view>(*v) : std::nullopt);
  }();
  return n;
}

std::optional<fs::path> dir() {
  if (const auto v = wide_var(L"LARP_STREAMLINE_DIR")) return fs::path(*v);
  for (auto& d : usual_dirs())
    if (is_file(d / kInterposer)) return d;
  return std::nullopt;
}

std::variant<fs::path, MissingFile> find_runtime() {
  const std::optional<fs::path> folder = dir();
  if (!folder || !is_file(*folder / kInterposer)) {
    std::vector<fs::path> searched;
    if (const auto v = wide_var(L"LARP_STREAMLINE_DIR"))
      searched.emplace_back(*v);
    else
      searched = usual_dirs();
    return MissingFile{kInterposer, std::move(searched)};
  }
  for (const std::string_view file : kPlugins)
    if (!is_file(*folder / file)) return MissingFile{file, {*folder}};
  return *folder;
}

void init() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (!backend_streamline()) return;
    if (auto why = load_and_init()) {
      say(Level::Warn,
          std::format("Streamline frame generation (LARP_FG_BACKEND=streamline): {}; larp's own present stays", *why));
      why_not(std::move(*why));
    }
  });
}

ID3D12CommandQueue* device_made(ID3D12Device* device) {
  if (!g_supported.load(std::memory_order_acquire) || device == nullptr) return nullptr;
  const LUID made = device->GetAdapterLuid();
  if (auto why = detail::another_card(g_checked_on, made)) {
    g_supported.store(false, std::memory_order_release);
    say(Level::Warn, std::format("Streamline frame generation: {}; larp's own present stays", *why));
    why_not(std::move(*why));
    return nullptr;
  }
  const Sl* sl = g_sl.load();
  if (sl == nullptr) return nullptr;
  if (const i32 code = sl->set_d3d_device(device); code != 0) {
    say(Level::Warn, std::format("Streamline: slSetD3DDevice failed: {} ({}); frame generation through it stays off",
                                 abi::result_name(code), code));
    return nullptr;
  }
  const auto function = [&]<typename F>(F& into, u32 feature, const char* name) {
    void* f = nullptr;
    const i32 code = sl->get_feature_function(feature, name, &f);
    if (code != 0 || f == nullptr) {
      say(Level::Warn, std::format("Streamline: no {} ({}, {})", name, abi::result_name(code), code));
      return;
    }
    into = reinterpret_cast<F>(f);
  };
  Functions& functions = g_functions_store;
  function(functions.dlssg_set_options, abi::kFeatureDlssG, "slDLSSGSetOptions");
  function(functions.dlssg_get_state, abi::kFeatureDlssG, "slDLSSGGetState");
  function(functions.reflex_set_options, abi::kFeatureReflex, "slReflexSetOptions");
  function(functions.reflex_sleep, abi::kFeatureReflex, "slReflexSleep");
  function(functions.pcl_set_marker, abi::kFeaturePcl, "slPCLSetMarker");
  log_version(*sl, abi::kFeatureDlssG, "DLSS Frame Generation");
  log_version(*sl, abi::kFeatureReflex, "Reflex");
  const bool reflex = functions.reflex_set_options != nullptr && functions.reflex_sleep != nullptr &&
                      functions.pcl_set_marker != nullptr;
  const bool have = reflex && functions.dlssg_set_options != nullptr && functions.dlssg_get_state != nullptr;
  g_functions.store(&g_functions_store);
  g_reflex_ready.store(reflex, std::memory_order_release);
  ID3D12CommandQueue* queue = have ? proxied_queue(*sl, device) : nullptr;
  g_fg_ready.store(queue != nullptr, std::memory_order_release);
  if (queue == nullptr)
    say(Level::Warn, "Streamline: DLSS Frame Generation stays off: the device hand-over did not complete");
  return queue;
}

std::optional<std::pair<IDXGIFactory2*, ID3D12CommandQueue*>> swap_chain_factory(IDXGIFactory2* factory) {
  if (!g_fg_ready.load(std::memory_order_acquire) || factory == nullptr) return std::nullopt;
  const Sl* sl = g_sl.load();
  if (sl == nullptr || g_proxy_queue == nullptr) return std::nullopt;
  void* raw = factory;
  // As for the device: a new proxy with its own reference.
  const i32 code = sl->upgrade_interface(&raw);
  if (code != 0 || raw == nullptr || raw == factory) {
    say(Level::Warn,
        std::format("Streamline: the DXGI factory was not upgraded: {} ({})", abi::result_name(code), code));
    g_fg_ready.store(false, std::memory_order_release);
    return std::nullopt;
  }
  g_proxy_queue->AddRef();
  return std::pair{static_cast<IDXGIFactory2*>(raw), g_proxy_queue};
}

void swap_chain_made(bool proxied, HRESULT error) {
  g_swap_chain_proxied.store(proxied, std::memory_order_release);
  if (proxied) {
    say(Level::Info, std::format("Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation runs on its "
                                 "presents buffers={}",
                                 buffers()));
  } else {
    g_fg_ready.store(false, std::memory_order_release);
    say(Level::Warn, std::format("Streamline: the swap chain could not be made through the proxy; made as before, "
                                 "frame generation off error={:#x}",
                                 static_cast<u32>(error)));
  }
}

i32 reflex_set(u32 mode) {
  const Functions* f = g_functions.load();
  if (f == nullptr || f->reflex_set_options == nullptr) return -1;
  abi::ReflexOptions options;
  options.mode = mode;
  return f->reflex_set_options(&options);
}

i32 reflex_sleep(u64 frame) {
  const Sl* sl = g_sl.load();
  const Functions* f = g_functions.load();
  if (sl == nullptr || f == nullptr || f->reflex_sleep == nullptr) return -1;
  const auto token = frame_token(*sl, detail::index(frame));
  return token ? f->reflex_sleep(*token) : -1;
}

i32 pcl_marker(u64 frame, u32 kind) {
  const Sl* sl = g_sl.load();
  const Functions* f = g_functions.load();
  if (sl == nullptr || f == nullptr || f->pcl_set_marker == nullptr) return -1;
  const auto token = frame_token(*sl, detail::index(frame));
  return token ? f->pcl_set_marker(kind, *token) : -1;
}

void before_present(u64 frame, std::array<u32, 2> size) {
  if (!live()) return;
  const Sl* sl = g_sl.load();
  const Functions* functions = g_functions.load();
  if (sl == nullptr || functions == nullptr) return;
  const u32 wanted = g_hooks.asked_count != nullptr ? g_hooks.asked_count() : 0;
  const std::lock_guard held(g_state_lock);
  State& state = g_state;
  std::optional<Inputs> inputs =
      g_hooks.for_streamline != nullptr ? g_hooks.for_streamline(wanted != 0 && frame != 0) : std::nullopt;
  const auto previous_sizes = std::exchange(state.previous_sizes, std::nullopt);
  if (frame == 0) {
    // Reflex is not active: no frame number, no markers, no generation.
    if (wanted != 0)
      SAY_ONCE(Level::Warn, "Streamline: a present without a Reflex frame number (Reflex refused?): frame generation "
                            "needs Reflex");
    switch_fg(*functions, state, false, wanted, size);
    return;
  }
  const auto token = frame_token(*sl, detail::index(frame));
  if (!token) {
    SAY_ONCE(Level::Warn, std::format("Streamline: no frame token frame={}", frame));
    switch_fg(*functions, state, false, wanted, size);
    return;
  }
  const abi::ViewportHandle viewport(kViewportFg);
  std::optional<std::array<std::array<u32, 2>, 3>> sizes;
  if (inputs) sizes = std::array{inputs->render, inputs->vectors_size, size};
  bool tagged = false;
  if (inputs) {
    abi::Constants constants = inputs->constants;
    if (previous_sizes != sizes) constants.reset = abi::kTrue;
    if (const i32 code = sl->set_constants(&constants, *token, &viewport); code != 0) {
      SAY_ONCE(Level::Warn, std::format("Streamline: slSetConstants: {} ({})", abi::result_name(code), code));
    } else {
      abi::Resource depth = abi::Resource::texture(inputs->depth, kInputState);
      abi::Resource vectors = abi::Resource::texture(inputs->vectors, kInputState);
      std::array<abi::ResourceTag, 2> tags{};
      tags[0].resource = &depth;
      tags[0].kind = abi::kBufferDepth;
      tags[0].lifecycle = abi::kValidUntilPresent;
      tags[0].extent = abi::Extent::sized(inputs->render);
      tags[1].resource = &vectors;
      tags[1].kind = abi::kBufferMotionVectors;
      tags[1].lifecycle = abi::kValidUntilPresent;
      tags[1].extent = abi::Extent::sized(inputs->vectors_size);
      // Tags of live textures of ours in their state of rest; the lists that
      // wrote them were submitted before this present.
      if (const i32 tag_code = sl->set_tag_for_frame(*token, &viewport, tags.data(), 2, nullptr); tag_code != 0) {
        SAY_ONCE(Level::Warn,
                 std::format("Streamline: slSetTagForFrame: {} ({})", abi::result_name(tag_code), tag_code));
      } else {
        SAY_ONCE(Level::Info,
                 std::format("Streamline: the first frame with depth and motion vectors tagged render={}x{} "
                             "motion_vectors={}x{} back_buffer={}x{} near={} far={} fov={} depth_inverted={}",
                             inputs->render[0], inputs->render[1], inputs->vectors_size[0], inputs->vectors_size[1],
                             size[0], size[1], constants.camera_near, constants.camera_far, constants.camera_fov,
                             constants.depth_inverted));
        tagged = true;
      }
    }
  }
  if (!tagged && state.on) {
    // A menu, load or rejected input invalidates the previous tags.
    std::array<abi::ResourceTag, 2> tags{};
    tags[0].kind = abi::kBufferDepth;
    tags[1].kind = abi::kBufferMotionVectors;
    for (auto& t : tags) {
      t.lifecycle = abi::kValidUntilPresent;
      t.extent = abi::Extent::sized(size);
    }
    (void)sl->set_tag_for_frame(*token, &viewport, tags.data(), 2, nullptr);
  }
  if (inputs) {
    state.kept.push_back(std::move(inputs->keep));
    if (state.kept.size() > 4) state.kept.erase(state.kept.begin());
  }
  switch_fg(*functions, state, tagged, wanted, size);
  if (tagged && state.on) state.previous_sizes = sizes;
}

void after_present() {
  if (!live()) return;
  const Functions* f = g_functions.load();
  if (f == nullptr || f->dlssg_get_state == nullptr) return;
  {
    const std::lock_guard held(g_state_lock);
    if (!g_state.on) return;
  }
  abi::DlssgState state;
  const abi::ViewportHandle viewport(kViewportFg);
  if (f->dlssg_get_state(&viewport, &state, nullptr) != 0) return;
  g_fg_per.store(std::max(state.num_frames_actually_presented, 1u), std::memory_order_relaxed);
  const u32 before = g_fg_status.exchange(state.status, std::memory_order_relaxed);
  if (state.status != before)
    say(Level::Warn, std::format("Streamline: DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex "
                                 "not seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked) "
                                 "status={:#x}",
                                 state.status));
}

void resizing() {
  if (!live()) return;
  const Functions* f = g_functions.load();
  if (f == nullptr || f->dlssg_set_options == nullptr) return;
  const std::lock_guard held(g_state_lock);
  if (!g_state.on) return;
  const abi::DlssgOptions options = abi::DlssgOptions::make(abi::kDlssgOff);
  const abi::ViewportHandle viewport(kViewportFg);
  (void)f->dlssg_set_options(&viewport, &options);
  g_state.on = false;
  g_state.generated = 0;
  g_state.previous_sizes.reset();
  g_fg_per.store(1, std::memory_order_relaxed);
}

u32 shown_per_frame() noexcept { return live() ? g_fg_per.load(std::memory_order_relaxed) : 1; }

std::optional<std::string> status() {
  if (!backend_streamline()) return std::nullopt;
  {
    const std::lock_guard held(g_why_lock);
    if (g_why_not) return std::format("Streamline: {}.", *g_why_not);
  }
  if (!live()) return std::string("Streamline: not in (see the log).");
  std::string said;
  {
    const std::lock_guard held(g_state_lock);
    said = g_state.on ? std::format("DLSS-G through Streamline: {}x (shown {}x).", g_state.generated + 1,
                                    g_fg_per.load(std::memory_order_relaxed))
                      : std::string("DLSS-G through Streamline: off (on at the next frame with the upscaler's inputs).");
  }
  if (const auto note = mfg::status_note()) said += " " + *note;
  return said;
}

bool detail::asks_streamline(std::optional<std::string_view> value) {
  static constexpr std::array<std::string_view, 3> kBackends{"ngx", "streamline", "sl"};
  const auto backend = switches::word_in("LARP_FG_BACKEND", value, kBackends);
  return backend == "streamline" || backend == "sl";
}

u32 detail::buffers_from(std::optional<std::string_view> value) {
  if (!value) return 4;
  const std::string_view v = switches::detail::trimmed(*value);
  u32 n = 0;
  if (v.empty() || v.size() > 9) return 4;
  for (const char c : v) {
    if (c < '0' || c > '9') return 4;
    n = n * 10 + static_cast<u32>(c - '0');
  }
  return n >= 2 && n <= 8 ? n : 4;
}

std::vector<fs::path> detail::plugin_search_paths(const fs::path& streamline_dir, const fs::path* dlss_dir) {
  std::error_code ec;
  fs::path primary = fs::absolute(streamline_dir, ec);
  if (ec) primary = streamline_dir;
  std::vector<fs::path> dirs{primary};
  if (dlss_dir != nullptr) {
    fs::path secondary = fs::absolute(*dlss_dir, ec);
    if (ec) secondary = *dlss_dir;
    if (!same_path(primary, secondary)) dirs.push_back(std::move(secondary));
  }
  return dirs;
}

bool detail::same_path(const fs::path& a, const fs::path& b) {
  std::error_code ea, eb;
  const fs::path ca = fs::canonical(a, ea);
  const fs::path cb = fs::canonical(b, eb);
  if (!ea && !eb) return ca == cb;
  const auto norm = [](const fs::path& p) {
    std::wstring s = p.wstring();
    while (!s.empty() && (s.back() == L'\\' || s.back() == L'/')) s.pop_back();
    for (auto& c : s) {
      if (c == L'/') c = L'\\';
      if (c >= L'A' && c <= L'Z') c = static_cast<wchar_t>(c - L'A' + L'a');
    }
    return s;
  };
  return norm(a) == norm(b);
}

std::optional<usize> detail::first_tried(std::span<const std::optional<DXGI_ADAPTER_DESC1>> listed) {
  for (usize i = 0; i < listed.size(); ++i)
    if (!listed[i] || (listed[i]->Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) return i;
  return std::nullopt;
}

std::optional<std::string> detail::another_card(std::optional<LUID> checked, LUID made) {
  if (!checked) return std::nullopt;
  if (checked->LowPart == made.LowPart && checked->HighPart == made.HighPart) return std::nullopt;
  return std::string("the device was made on a different card from the one checked");
}

void detail::install_for_test(const Api& api) {
  reset_for_test();
  g_sl_store = Sl{};
  g_sl_store.set_tag_for_frame = api.set_tag_for_frame;
  g_sl_store.set_constants = api.set_constants;
  g_sl_store.get_new_frame_token = api.get_new_frame_token;
  g_sl.store(&g_sl_store);
  g_functions_store = Functions{api.dlssg_set_options, api.dlssg_get_state, api.reflex_set_options, api.reflex_sleep,
                                api.pcl_set_marker};
  g_functions.store(&g_functions_store);
  g_fg_ready.store(true);
  g_reflex_ready.store(true);
  g_swap_chain_proxied.store(true);
}

void detail::reset_for_test() {
  g_sl.store(nullptr);
  g_functions.store(nullptr);
  g_fg_ready.store(false);
  g_reflex_ready.store(false);
  g_swap_chain_proxied.store(false);
  g_supported.store(false);
  g_fg_per.store(1);
  g_fg_status.store(0);
  {
    const std::lock_guard held(g_state_lock);
    g_state = State{};
  }
  const std::lock_guard held(g_why_lock);
  g_why_not.reset();
}

}  // namespace larp::gpu::slfg
