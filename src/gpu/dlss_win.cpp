// larp-gpu dlss.rs, in part: the upscaler's choice and render size, NGX's
// result names, the variables and the queries a DLSS context answers (see
// dlss.h).
#include "larp/gpu/dlss.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <tuple>
#include <mutex>
#include <vector>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/present_hooks.h"

namespace larp::gpu::dlss {
namespace {

constexpr std::string_view kModule = "larp_gpu::dlss";

DlssHooks g_hooks;

// NGX, once prepare made it ready, and the lock its calls go under.
std::atomic<bool> g_ngx_set{false};
Ngx g_ngx;
std::mutex g_ngx_lock;

// Asked for: the default.
constexpr u32 kDefault = ~u32{0};
// What the title is answered with: the scale's bits, the upscaler above
// them; nothing until the title first asks.
constexpr u64 kNotTaken = ~u64{0};
constexpr u32 kUpscalerShift = 32;

// FidelityFX query descriptions (ffx_upscale.h).
constexpr u64 kQueryPhaseCount = 0x0001'0004;
constexpr u64 kQueryJitterOffset = 0x0001'0005;
constexpr u64 kQueryGpuMemory = 0x0001'0008;

std::atomic<u32> g_asked_upscaler{kDefault};
std::atomic<u32> g_asked_scale{0x3F00'0000};  // 0.5
std::atomic<u64> g_taken{kNotTaken};
std::atomic<usize> g_reset_request{0};
std::atomic<bool> g_render_thread{false};
std::atomic<u64> g_forced{0};
// Since the start: features made and released. Evaluations, failed
// evaluations or creations, resets asked, dispatches with nothing recorded,
// dispatches without an exposure texture.
std::atomic<u64> g_created{0}, g_released{0}, g_evaluated{0}, g_failed{0}, g_resets{0}, g_skipped{0},
    g_no_exposure{0};
std::array<std::atomic<u64>, 4> g_queries{};

std::mutex g_why_lock;
// Why DLSS, FSR and DittoSR, by their number less one, cannot answer.
std::array<std::optional<std::string>, 3> g_missing;
// Why neither DLSS nor FSR answers in this run, where neither can.
std::optional<std::string> g_not_used;

bool not_used_set() {
  const std::lock_guard guard(g_why_lock);
  return g_not_used.has_value();
}

// Whether `upscaler` can answer in this run.
bool ready(u32 upscaler) {
  switch (upscaler) {
    case kDlss: return g_ngx_set.load(std::memory_order_acquire);
    case kFsr: return g_hooks.fsr_ready != nullptr && g_hooks.fsr_ready(0);
    case kDitto: return g_hooks.fsr_ready != nullptr && g_hooks.fsr_ready(1);
    default: return true;
  }
}

std::string_view name(u32 upscaler) {
  switch (upscaler) {
    case kDlss: return "DLSS";
    case kFsr: return "FSR";
    case kDitto: return "DittoSR";
    default: return "the title's own";
  }
}

u32 upscaler_of(u64 taken) { return static_cast<u32>(taken >> kUpscalerShift); }

// The upscaler asked for, as it can answer.
u32 asked_upscaler() {
  const u32 asked = g_asked_upscaler.load(std::memory_order_relaxed);
  if (asked == kDefault) {
    for (const u32 u : {kDlss, kFsr})
      if (ready(u)) return u;
    return kOwn;
  }
  return ready(asked) ? asked : kOwn;
}

u64 asked_for() {
  return u64{g_asked_scale.load(std::memory_order_relaxed)} | u64{asked_upscaler()} << kUpscalerShift;
}

// What the title is answered with: at its first question what is asked, from
// then on what its last frame reset took.
u64 taken() {
  const u64 asked = asked_for();
  u64 expected = kNotTaken;
  if (g_taken.compare_exchange_strong(expected, asked, std::memory_order_relaxed)) return asked;
  return expected;
}

std::string text(std::string_view key, std::string_view english) { return std::string(present::text(key, english)); }

std::string format1(std::string_view key, std::string_view english, std::string_view a) {
  const std::string_view args[1] = {a};
  return present::format_template(present::text(key, english), args);
}

template <typename T>
T read(const u8* desc, usize offset) {
  T v{};
  std::memcpy(&v, desc + offset, sizeof v);
  return v;
}

// Rust's `as i32` from f32: saturating, NaN to 0.
i32 to_i32(f64 v) {
  if (std::isnan(v)) return 0;
  return static_cast<i32>(std::clamp(v, -2147483648.0, 2147483647.0));
}

}  // namespace

void set_dlss_hooks(const DlssHooks& hooks) noexcept { g_hooks = hooks; }

bool wanted() {
  static const bool on = [] {
    const auto value = env::var(L"LARP_UPSCALER");
    return detail::wanted_for(value ? std::optional<std::string_view>(*value) : std::nullopt);
  }();
  return on;
}

void ask_upscaler(std::optional<u32> which) noexcept {
  u32 w = kDefault;
  if (which && *which <= kDitto) w = *which;
  g_asked_upscaler.store(w, std::memory_order_relaxed);
}

void missing(u32 upscaler, std::string_view why) {
  if (upscaler < 1 || upscaler > 3) return;
  const std::lock_guard guard(g_why_lock);
  auto& slot = g_missing[upscaler - 1];
  if (!slot) slot = std::string(why);
}

void ask_scale(f64 scale) noexcept {
  g_asked_scale.store(std::bit_cast<u32>(static_cast<f32>(scale)), std::memory_order_relaxed);
}

void reset_hooked(usize request) noexcept { g_reset_request.store(request, std::memory_order_relaxed); }

void render_thread_hooked() noexcept { g_render_thread.store(true, std::memory_order_relaxed); }

void not_used(std::string_view why) {
  const std::lock_guard guard(g_why_lock);
  if (!g_not_used) g_not_used = std::string(why);
}

bool live() {
  return !not_used_set() && g_reset_request.load(std::memory_order_relaxed) != 0 &&
         g_render_thread.load(std::memory_order_relaxed);
}

std::string status() {
  {
    const std::lock_guard guard(g_why_lock);
    if (g_not_used) return format1("status.not_there", "Not there: {0}.", *g_not_used);
  }
  std::vector<std::string> said;
  const u32 asked = g_asked_upscaler.load(std::memory_order_relaxed);
  if ((asked == kDlss || asked == kFsr || asked == kDitto) && !ready(asked)) {
    std::string why;
    {
      const std::lock_guard guard(g_why_lock);
      why = g_missing[asked - 1].value_or(text("status.not_readied", "not readied"));
    }
    const std::string_view args[2] = {name(asked), why};
    said.push_back(present::format_template(present::text("status.upscaler_missing", "{0} not there: {1}."), args));
  }
  const u64 t = g_taken.load(std::memory_order_relaxed);
  if (t != kNotTaken && t != asked_for()) {
    said.push_back(live() ? text("status.waits_frame_reset", "Waits for the title's frame reset.")
                          : text("status.taken_next_start", "Taken at the next start."));
  } else {
    const auto version = [](u8 library) {
      return g_hooks.fsr_version != nullptr ? g_hooks.fsr_version(library) : std::nullopt;
    };
    switch (upscaler_of(t == kNotTaken ? asked_for() : t)) {
      case kDlss: said.push_back(text("status.dlss_answers", "DLSS answers.")); break;
      case kDitto:
        if (const auto v = version(1)) {
          said.push_back(format1("status.ditto_version_answers", "{0} answers.", *v));
        } else {
          said.push_back(text("status.ditto_answers", "DittoSR answers."));
        }
        break;
      case kFsr:
        if (const auto v = version(0)) {
          said.push_back(format1("status.fsr_version_answers", "FSR {0} answers.", *v));
        } else {
          said.push_back(text("status.fsr_answers", "FSR answers."));
        }
        break;
      default: break;
    }
  }
  std::string out;
  for (usize i = 0; i < said.size(); ++i) out += (i == 0 ? "" : " ") + said[i];
  return out;
}

void render_frame_begins() noexcept {
  const usize request = g_reset_request.load(std::memory_order_relaxed);
  const u64 t = g_taken.load(std::memory_order_relaxed);
  if (request != 0 && t != kNotTaken && t != asked_for()) {
    // The title's global in its mapped image, a byte its own code sets to 1
    // and reads on its update and render threads.
    *reinterpret_cast<volatile u8*>(request) = 1;
  }
}

u32 upscaler() {
  const u64 t = g_taken.load(std::memory_order_relaxed);
  return upscaler_of(t == kNotTaken ? asked_for() : t);
}

bool on() { return upscaler() != kOwn; }

void resetting() {
  if (g_hooks.slotfree_frame_reset != nullptr) g_hooks.slotfree_frame_reset();
  const u64 asked = asked_for();
  const u64 was = g_taken.exchange(asked, std::memory_order_relaxed);
  if (was != asked)
    log_text(Level::Info, kModule,
             std::format("upscaler: the settings' choice taken at the title's frame reset upscaler={} scale={}",
                         name(upscaler_of(asked)), std::bit_cast<f32>(static_cast<u32>(asked))));
}

bool answers() { return wanted() && !not_used_set() && upscaler_of(taken()) != kOwn; }

std::pair<i32, i32> render_size(i32 width, i32 height) {
  const f64 scale = std::bit_cast<f32>(static_cast<u32>(taken()));
  const auto side = [&](i32 output) {
    const i32 lines = to_i32(std::floor(f64{static_cast<f64>(output)} * scale / kGrid + 0.5));
    return std::max(std::min(lines, output / kGrid), 1) * kGrid;
  };
  return {side(width), side(height)};
}

void mode_picked(u32 picked, u32 answered) {
  static std::atomic<bool> said{false};
  if (picked != answered && !said.exchange(true, std::memory_order_relaxed))
    log_text(Level::Debug, kModule,
             std::format("upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS "
                         "or FSR picked={} answered={}",
                         picked, answered));
  g_forced.fetch_add(picked != answered ? 1 : 0, std::memory_order_relaxed);
}

std::optional<ResultName> result_name(u32 result) noexcept {
  // From include/nvsdk_ngx_defs.h of NVIDIA/DLSS (commit 9981c63), lines 96
  // to 178, in the header's order.
  static constexpr std::array<ResultName, 19> kNames = {{
      {"Fail", "a failure of no named kind"},
      {"FeatureNotSupported", "not supported by this system, card or graphics API"},
      {"PlatformError",
       "an error in the graphics API, the operating system or a library NGX uses, such as NvAPI"},
      {"FeatureAlreadyExists", "a feature with the same parameters exists already"},
      {"FeatureNotFound", "no feature of this handle was found"},
      {"InvalidParameter", "a parameter had the wrong value or type, or a required one was missing"},
      {"ScratchBufferTooSmall", "a scratch buffer was needed, and none or too small a one was given"},
      {"NotInitialized", "NGX was not initialised"},
      {"UnsupportedInputFormat", "an input buffer has a format that is not supported"},
      {"RWFlagMissing", "an output buffer does not allow unordered access"},
      {"MissingInput", "a required input was not given"},
      {"UnableToInitializeFeature",
       "the feature could not be initialised, likely because its library was not found"},
      {"OutOfDate", "a newer driver or feature library is needed"},
      {"OutOfGPUMemory", "not enough GPU memory"},
      {"UnsupportedFormat", "a buffer has a format that is not supported"},
      {"UnableToWriteToAppDataPath", "NGX has no permission to write to its data folder"},
      {"UnsupportedParameter", "a parameter or its value is not supported by this version"},
      {"Denied", "NVIDIA has restricted the feature for this application"},
      {"NotImplemented", "not implemented in this version of NGX, the driver or the feature library"},
  }};
  if (result < 0xBAD0'0000u || result - 0xBAD0'0000u >= kNames.size()) return std::nullopt;
  return kNames[result - 0xBAD0'0000u];
}

std::string result_text(u32 result) {
  if (const auto named = result_name(result))
    return std::format("{:#x} ({}: {})", result, named->name, named->meaning);
  return std::format("{:#x}", result);
}

std::string init_result_text(std::optional<i32> init_result) {
  return init_result ? result_text(static_cast<u32>(*init_result)) : std::string("not given");
}

std::optional<std::string> model_folder() {
  if (auto named = detail::folder_of(env::var(L"LARP_DLSS_PATH"))) return named;
  std::wstring exe(32768, L'\0');
  const DWORD len = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
  if (len == 0 || len >= exe.size()) return std::nullopt;
  exe.resize(len);
  const std::filesystem::path dir = std::filesystem::path(exe).parent_path() / "dlss";
  std::error_code e;
  if (!std::filesystem::is_directory(dir, e)) return std::nullopt;
  const std::u8string s = dir.u8string();
  return std::string(s.begin(), s.end());
}

u32 answer_query(u8* desc) {
  if (desc == nullptr) return kFfxParameter;
  switch (read<u64>(desc, 0)) {
    case kQueryPhaseCount: {
      g_queries[0].fetch_add(1, std::memory_order_relaxed);
      const u32 render = read<u32>(desc, 0x10), display = read<u32>(desc, 0x14);
      i32* const out = read<i32*>(desc, 0x18);
      if (render == 0 || out == nullptr) return kFfxParameter;
      // As FSR: 8 times the ratio of pixel areas.
      const f32 ratio = static_cast<f32>(display) / static_cast<f32>(render);
      *out = to_i32(8.0f * std::pow(ratio, 2.0f));
      return kFfxOk;
    }
    case kQueryJitterOffset: {
      g_queries[1].fetch_add(1, std::memory_order_relaxed);
      const i32 index = read<i32>(desc, 0x10), count = read<i32>(desc, 0x14);
      f32* const x = read<f32*>(desc, 0x18);
      f32* const y = read<f32*>(desc, 0x20);
      if (count <= 0 || x == nullptr || y == nullptr) return kFfxParameter;
      const i32 i = ((index % count) + count) % count + 1;
      *x = detail::halton(i, 2) - 0.5f;
      *y = detail::halton(i, 3) - 0.5f;
      return kFfxOk;
    }
    case kQueryGpuMemory: {
      g_queries[2].fetch_add(1, std::memory_order_relaxed);
      u8* const out = read<u8*>(desc, 0x10);
      if (out == nullptr) return kFfxParameter;
      // FfxApiEffectMemoryUsage: total, aliasable.
      std::memset(out, 0, 16);
      return kFfxOk;
    }
    default: {
      g_queries[3].fetch_add(1, std::memory_order_relaxed);
      static std::atomic<bool> said{false};
      if (!said.exchange(true, std::memory_order_relaxed))
        log_text(Level::Warn, kModule,
                 std::format("DLSS: a FidelityFX description of a kind not answered (said once) call=query kind={:#x}",
                             read<u64>(desc, 0)));
      return kFfxUnknownDesctype;
    }
  }
}

// ---- NGX ----

namespace {

// FidelityFX descriptions and create flags (ffx_upscale.h).
constexpr u64 kCreateUpscale = 0x0001'0000;
constexpr u64 kDispatchUpscale = 0x0001'0001;
constexpr u32 kFfxHdr = 1u << 0;
constexpr u32 kFfxDisplayResolutionMv = 1u << 1;
constexpr u32 kFfxMvJittered = 1u << 2;
constexpr u32 kFfxDepthInverted = 1u << 3;
constexpr u32 kFfxAutoExposure = 1u << 5;

// NGX constants (nvsdk_ngx_defs.h).
constexpr u32 kNgxVersionApi = 0x15;
constexpr i32 kNgxEngineCustom = 0;
constexpr i32 kNgxFeatureSuperSampling = 1;
constexpr i32 kDlssIsHdr = 1 << 0;
constexpr i32 kDlssMvLowRes = 1 << 1;
constexpr i32 kDlssMvJittered = 1 << 2;
constexpr i32 kDlssDepthInverted = 1 << 3;
constexpr i32 kDlssAutoExposure = 1 << 6;

using LogCallback = void (*)(const char* message, u32 level, i32 feature);

// NVSDK_NGX_FeatureCommonInfo.
struct CommonInfo {
  const wchar_t* const* paths;
  u32 path_count;
  void* internal;
  LogCallback log;
  u32 log_level;
  bool other_sinks_off;
};

using InitProjectId = u32 (*)(const char* project, i32 engine, const char* engine_version, const wchar_t* data_path,
                              void* device, u32 version, const CommonInfo* info);

void once_unknown(std::string_view call, u64 kind) {
  static std::atomic<bool> said{false};
  if (!said.exchange(true, std::memory_order_relaxed))
    log_text(Level::Warn, kModule,
             std::format("DLSS: a FidelityFX description of a kind not answered (said once) call={} kind={:#x}", call,
                         kind));
}

void once_failed(std::string_view what, u32 result) {
  g_failed.fetch_add(1, std::memory_order_relaxed);
  static std::atomic<bool> said{false};
  if (!said.exchange(true, std::memory_order_relaxed))
    log_text(Level::Error, kModule,
             std::format("DLSS: a call failed; the title's upscaled picture is not written (said once; counted) "
                         "what={} result={}",
                         what, result_text(result)));
}

// NGX's own log lines (LARP_DLSS_LOG=1).
void ngx_log(const char* message, u32, i32) {
  if (message == nullptr) return;
  std::string_view text(message);
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '\t'))
    text.remove_suffix(1);
  log_text(Level::Info, kModule, std::format("NGX: the library says: {}", text));
}

std::wstring wide(std::string_view s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  std::wstring w(static_cast<usize>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
  return w;
}

std::string narrow(std::wstring_view w) {
  if (w.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
  std::string s(static_cast<usize>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
  return s;
}

// A text value under HKEY_LOCAL_MACHINE.
std::optional<std::string> registry_text(const wchar_t* key, const wchar_t* value) {
  std::wstring buffer(1024, L'\0');
  DWORD bytes = static_cast<DWORD>(buffer.size() * sizeof(wchar_t));
  if (RegGetValueW(HKEY_LOCAL_MACHINE, key, value, RRF_RT_REG_SZ, nullptr, buffer.data(), &bytes) != ERROR_SUCCESS)
    return std::nullopt;
  buffer.resize(std::wcslen(buffer.c_str()));
  return narrow(buffer);
}

// The folders the registry names for NGX's core, in the order NVIDIA's own
// loader reads them (nvsdk_ngx_loader.h): the driver's keys, then the older
// location, which is the one Wine and Proton set. The loader's first source,
// a query of the adapter for the same path, is not made.
std::vector<std::string> core_folders() {
  static constexpr std::array<std::pair<const wchar_t*, const wchar_t*>, 3> kKeys = {{
      {L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore", L"NGXPath"},
      {L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore", L"NGXPath"},
      {L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath"},
  }};
  std::vector<std::string> out;
  for (const auto& [key, value] : kKeys)
    if (auto text = registry_text(key, value)) out.push_back(std::move(*text));
  return out;
}

// Loads NGX's core: from the registry's folders, else by name.
std::expected<std::pair<HMODULE, std::string>, std::string> load_core() {
  std::vector<std::string> paths;
  for (std::string folder : core_folders()) {
    while (!folder.empty() && folder.back() == '\\') folder.pop_back();
    paths.push_back(folder + "\\_nvngx.dll");
  }
  paths.emplace_back("_nvngx.dll");
  paths.emplace_back("nvngx.dll");
  std::string tried;
  for (const std::string& path : paths) {
    if (HMODULE module = LoadLibraryW(wide(path).c_str())) return std::pair{module, path};
    tried += (tried.empty() ? "" : ", ") + path;
  }
  return std::unexpected(std::format("no NGX core ({})", tried));
}

std::expected<FARPROC, std::string> export_of(HMODULE module, const char* name) {
  if (FARPROC f = GetProcAddress(module, name)) return f;
  return std::unexpected(std::format("the NGX core has no {}", name));
}

// The preset asked (LARP_DLSS_PRESET: a letter or the number), else M; a
// value NGX does not know is said.
u32 preset() {
  const auto value = env::var(L"LARP_DLSS_PRESET");
  detail::PresetRefused refused;
  if (const auto p = detail::parse_preset(value ? std::optional<std::string_view>(*value) : std::nullopt, &refused))
    return *p;
  log_text(Level::Warn, kModule,
           std::format("LARP_DLSS_PRESET=\"{}\" is no preset NGX has (A to O, or 0 to 15): preset M is asked",
                       refused.value));
  return kPresetM;
}

// The table's entry at `index` as a function of type F.
template <typename F>
F slot(const Params* params, usize index) {
  return reinterpret_cast<F>(params->vtable[index]);
}

// A DLSS feature and the parameter map it is evaluated with. Released when
// the last share goes: the context's, and each host list's that evaluated it.
struct Feature {
  void* handle = nullptr;
  Params* params = nullptr;
  detail::History history;
  std::array<u32, 2> render{};
  std::array<u32, 2> output{};
  // Made to find the exposure itself.
  bool auto_exposure = false;

  Feature() = default;
  Feature(const Feature&) = delete;
  Feature& operator=(const Feature&) = delete;
  ~Feature() {
    const Ngx* n = ngx();
    if (n == nullptr) return;
    const auto held = lock();
    // Used by nothing still to run: every list that evaluated it held a share.
    const u32 result = n->release(handle);
    if (!succeeded(result))
      log_text(Level::Warn, kModule,
               std::format("DLSS: a feature could not be released result={}", result_text(result)));
    n->destroy(params);
    g_released.fetch_add(1, std::memory_order_relaxed);
  }
};

// A context the title made.
struct Context {
  u32 flags = 0;
  std::array<u32, 2> max_render{};
  std::array<u32, 2> max_upscale{};
  std::mutex lock;
  std::shared_ptr<Feature> feature;
  // Includes dispatches for which the title's list or inputs were unavailable.
  std::atomic<u64> dispatches{0};
  // What the last feature that could not be made was asked for (render and
  // output size, auto exposure): not tried again while the title asks the same.
  std::optional<std::tuple<std::array<u32, 2>, std::array<u32, 2>, bool>> refused;
  // Made for FSR: the runtime's side; none, for DLSS.
  std::shared_ptr<void> fsr;
};

// Makes a feature on `list` for a render size up to `render` and an output of
// `output`.
std::shared_ptr<Feature> make_feature(const Ngx& n, const Context& ctx, void* list, std::array<u32, 2> render,
                                      std::array<u32, 2> output, bool auto_exposure) {
  Params* params = nullptr;
  const u32 allocated = n.allocate(&params);
  if (!succeeded(allocated) || params == nullptr) {
    once_failed("allocating a parameter map", allocated);
    return nullptr;
  }
  const Map map{params, n.layout};
  const i32 quality =
      detail::perf_quality(static_cast<f32>(render[0]) / static_cast<f32>(std::max(output[0], u32{1})));
  i32 flags = 0;
  if ((ctx.flags & kFfxHdr) != 0) flags |= kDlssIsHdr;
  if ((ctx.flags & kFfxDisplayResolutionMv) == 0) flags |= kDlssMvLowRes;
  if ((ctx.flags & kFfxMvJittered) != 0) flags |= kDlssMvJittered;
  if ((ctx.flags & kFfxDepthInverted) != 0) flags |= kDlssDepthInverted;
  if (auto_exposure) flags |= kDlssAutoExposure;
  map.set_u32("CreationNodeMask", 1);
  map.set_u32("VisibilityNodeMask", 1);
  map.set_u32("Width", render[0]);
  map.set_u32("Height", render[1]);
  map.set_u32("OutWidth", output[0]);
  map.set_u32("OutHeight", output[1]);
  map.set_i32("PerfQualityValue", quality);
  map.set_i32("DLSS.Feature.Create.Flags", flags);
  map.set_i32("DLSS.Enable.Output.Subrects", 0);
  map.set_i32("FreeMemOnReleaseFeature", 1);
  for (const char* hint : {"DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality",
                           "DLSS.Hint.Render.Preset.Balanced", "DLSS.Hint.Render.Preset.Performance",
                           "DLSS.Hint.Render.Preset.UltraPerformance", "DLSS.Hint.Render.Preset.UltraQuality"})
    map.set_u32(hint, n.preset);
  // What the feature takes of the card is in no pool of the account: the
  // system's figures around its making say it.
  const auto memory = [](const char* when) {
    if (g_hooks.log_video_memory != nullptr) g_hooks.log_video_memory(when);
  };
  void* handle = nullptr;
  memory("right before the DLSS feature is made");
  const u32 result = n.create(list, kNgxFeatureSuperSampling, params, &handle);
  memory("right after the DLSS feature is made");
  if (!succeeded(result) || handle == nullptr) {
    n.destroy(params);
    once_failed("creating the feature", result);
    return nullptr;
  }
  g_created.fetch_add(1, std::memory_order_relaxed);
  log_text(Level::Info, kModule,
           std::format("DLSS: feature made render={}x{} output={}x{} perf_quality={} preset={} flags={:#x}", render[0],
                       render[1], output[0], output[1], quality, detail::preset_name(n.preset), flags));
  auto feature = std::make_shared<Feature>();
  feature->handle = handle;
  feature->params = params;
  feature->render = render;
  feature->output = output;
  feature->auto_exposure = auto_exposure;
  return feature;
}

void own(const list::HostList* list, const char* what) {
  if (g_hooks.cardzones_own != nullptr) g_hooks.cardzones_own(list, what);
}

// What a DLSS dispatch hands its list body.
struct Evaluation {
  Context* ctx = nullptr;
  const Ngx* n = nullptr;
  u64 dispatch = 0;
  const u8* desc = nullptr;
  void* title_list = nullptr;
  std::array<void*, 5> named{};  // colour, depth, motion vectors, exposure, output
  std::array<f32, 2> jitter{}, scale{};
  std::array<u32, 2> render{}, upscale{};
  f32 frame_ms = 0, pre_exposure = 0;
  bool reset = false;
  u32 code = kFfxError;
};

void evaluate_body(const list::HostList* list, draw::State& state, void* context) {
  auto& e = *static_cast<Evaluation*>(context);
  Context& ctx = *e.ctx;
  const auto input = [&](void* r) -> ID3D12Resource* {
    return r != nullptr && g_hooks.input_resource != nullptr ? g_hooks.input_resource(list, r) : nullptr;
  };
  ID3D12Resource* const color = input(e.named[0]);
  ID3D12Resource* const depth = input(e.named[1]);
  ID3D12Resource* const vectors = input(e.named[2]);
  ID3D12Resource* const out = e.named[4] != nullptr && g_hooks.output_resource != nullptr
                                  ? g_hooks.output_resource(list, e.named[4])
                                  : nullptr;
  if (color == nullptr || depth == nullptr || vectors == nullptr || out == nullptr) {
    g_skipped.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed))
      log_text(Level::Warn, kModule,
               std::format("DLSS: a dispatch recorded nothing; a resource the title named has no host copy (false), "
                           "and the output keeps what it had (said once; counted) colour={} depth={} "
                           "motion_vectors={} output={}",
                           color != nullptr, depth != nullptr, vectors != nullptr, out != nullptr));
    return;
  }
  ID3D12Resource* const exposure = input(e.named[3]);
  if (exposure == nullptr) g_no_exposure.fetch_add(1, std::memory_order_relaxed);
  void* const raw = g_hooks.host_list_commands != nullptr ? g_hooks.host_list_commands(list) : nullptr;
  const std::array<u32, 2> wanted_render = {std::max(ctx.max_render[0], e.render[0]),
                                            std::max(ctx.max_render[1], e.render[1])};
  // The feature for these sizes, made on this list if it is not yet. NGX's
  // creation records into the list, failed or not: the list's state is NGX's
  // from then on.
  bool made_here = false;
  std::shared_ptr<Feature> feature, old;
  {
    const std::lock_guard guard(ctx.lock);
    // With no exposure texture the feature finds the exposure.
    const bool auto_exposure = (ctx.flags & kFfxAutoExposure) != 0 || exposure == nullptr;
    const Feature* f = ctx.feature.get();
    const bool fits = f != nullptr && f->output == e.upscale && e.render[0] <= f->render[0] &&
                      e.render[1] <= f->render[1] && (f->auto_exposure || !auto_exposure);
    const auto asked = std::tuple{wanted_render, e.upscale, auto_exposure};
    if (fits) {
      feature = ctx.feature;
    } else if (ctx.refused == asked) {
      old = std::exchange(ctx.feature, nullptr);
    } else {
      made_here = true;
      own(list, kCardUpscaling);
      {
        const auto held = lock();
        feature = make_feature(*e.n, ctx, raw, wanted_render, e.upscale, auto_exposure);
      }
      if (feature) {
        ctx.refused.reset();
      } else {
        ctx.refused = asked;
      }
      old = std::exchange(ctx.feature, feature);
    }
  }
  // The context's share of a feature replaced goes outside the lock.
  old.reset();
  if (!feature) {
    if (made_here) {
      // A failed creation may have set heaps, a root signature or a pipeline
      // of NGX's: the title's next draw sets its own.
      state.after_foreign(list);
      own(list, kAfterUpscaler);
    }
    return;
  }
  own(list, "layer: upscaler (DLSS)");
  const Map map{feature->params, e.n->layout};
  own(list, kCardUpscaling);
  u32 result = 0;
  bool reset = false;
  {
    const auto held = lock();
    if (feature->history.skipped(e.dispatch) && !e.reset) {
      // Said for the first few: a release build counts resets nowhere else.
      static std::atomic<u64> said{0};
      if (said.fetch_add(1, std::memory_order_relaxed) < 3)
        log_text(Level::Info, kModule,
                 std::format("DLSS: history restarted, the upscaler did not get the dispatch before this one (said 3 "
                             "times at most) dispatch={}",
                             e.dispatch));
    }
    reset = feature->history.needs_reset(e.dispatch, e.reset);
    map.set_resource("Color", color);
    map.set_resource("Output", out);
    map.set_resource("Depth", depth);
    map.set_resource("MotionVectors", vectors);
    map.set_resource("ExposureTexture", exposure);
    map.set_f32("Jitter.Offset.X", e.jitter[0]);
    map.set_f32("Jitter.Offset.Y", e.jitter[1]);
    map.set_f32("MV.Scale.X", e.scale[0] == 0.0f ? 1.0f : e.scale[0]);
    map.set_f32("MV.Scale.Y", e.scale[1] == 0.0f ? 1.0f : e.scale[1]);
    map.set_i32("Reset", reset ? 1 : 0);
    map.set_f32("Sharpness", 0.0f);
    map.set_u32("DLSS.Render.Subrect.Dimensions.Width", e.render[0]);
    map.set_u32("DLSS.Render.Subrect.Dimensions.Height", e.render[1]);
    map.set_f32("DLSS.Pre.Exposure", e.pre_exposure == 0.0f ? 1.0f : e.pre_exposure);
    map.set_f32("DLSS.Exposure.Scale", 1.0f);
    map.set_f32("FrameTimeDeltaInMsec", e.frame_ms);
    result = e.n->evaluate(raw, feature->handle, map.params, nullptr);
    feature->history.evaluated(e.dispatch, result);
  }
  // NGX left the list in a state of its own.
  state.after_foreign(list);
  // The list's run needs the feature: released only after it.
  if (g_hooks.host_list_hold != nullptr) g_hooks.host_list_hold(list, feature);
  if (succeeded(result)) {
    g_evaluated.fetch_add(1, std::memory_order_relaxed);
    g_resets.fetch_add(reset ? 1 : 0, std::memory_order_relaxed);
    e.code = kFfxOk;
    if (g_hooks.sharpen_record != nullptr) g_hooks.sharpen_record(list, state, out, (ctx.flags & kFfxHdr) != 0);
    // The frame's depth, motion vectors and camera, for the frame generated
    // at its present.
    if (g_hooks.dlssfg_dispatched != nullptr) {
      Dispatched d;
      d.depth = e.named[1];
      d.vectors = e.named[2];
      d.render = e.render;
      d.upscale = e.upscale;
      d.vectors_scale = e.scale;
      d.jitter = e.jitter;
      d.reset = reset;
      d.planes = {read<f32>(e.desc, 0x19C), read<f32>(e.desc, 0x1A0)};
      d.fov = read<f32>(e.desc, 0x1A4);
      d.depth_inverted = (ctx.flags & kFfxDepthInverted) != 0;
      d.vectors_jittered = (ctx.flags & kFfxMvJittered) != 0;
      d.vectors_at_output = (ctx.flags & kFfxDisplayResolutionMv) != 0;
      g_hooks.dlssfg_dispatched(list, e.title_list, d);
    }
  } else {
    once_failed("evaluating", result);
  }
  own(list, kAfterUpscaler);
}

}  // namespace

void Map::set_u32(const char* name, u32 value) const {
  slot<void (*)(Params*, const char*, u32)>(params, layout.set_u32)(params, name, value);
}
void Map::set_i32(const char* name, i32 value) const {
  slot<void (*)(Params*, const char*, i32)>(params, layout.set_i32)(params, name, value);
}
void Map::set_f32(const char* name, f32 value) const {
  slot<void (*)(Params*, const char*, f32)>(params, layout.set_f32)(params, name, value);
}
void Map::set_resource(const char* name, void* value) const {
  // NGX holds no reference to the resource.
  slot<void (*)(Params*, const char*, void*)>(params, layout.set_d3d12)(params, name, value);
}
void Map::set_pointer(const char* name, const void* value) const {
  slot<void (*)(Params*, const char*, const void*)>(params, layout.set_pointer)(params, name, value);
}
std::optional<u64> Map::get(usize index, const char* name) const {
  u64 out = 0;
  const u32 result = slot<u32 (*)(const Params*, const char*, u64*)>(params, index)(params, name, &out);
  if (!succeeded(result)) return std::nullopt;
  return out;
}
std::optional<i32> Map::get_i32(const char* name) const {
  const auto v = get(layout.get_i32, name);
  if (!v) return std::nullopt;
  return static_cast<i32>(static_cast<u32>(*v));
}
std::optional<u32> Map::get_u32(const char* name) const {
  const auto v = get(layout.get_u32, name);
  if (!v) return std::nullopt;
  return static_cast<u32>(*v);
}

const Ngx* ngx() noexcept { return g_ngx_set.load(std::memory_order_acquire) ? &g_ngx : nullptr; }

std::unique_lock<std::mutex> lock() { return std::unique_lock(g_ngx_lock); }

std::optional<Layout> detail::probe(GetParams allocate, DestroyParams destroy) {
  for (const Layout& layout : kLayouts) {
    Params* params = nullptr;
    if (!succeeded(allocate(&params)) || params == nullptr) return std::nullopt;
    const Map map{params, layout};
    map.set_u32("larp.probe.u32", 0x1234'5678);
    map.set_f32("larp.probe.f32", 2.5f);
    const auto f = map.get(layout.get_f32, "larp.probe.f32");
    const bool whole = map.get_u32("larp.probe.u32") == std::optional<u32>(0x1234'5678) && f.has_value() &&
                       static_cast<u32>(*f) == std::bit_cast<u32>(2.5f);
    destroy(params);
    if (whole) return layout;
  }
  return std::nullopt;
}

void detail::install_ngx(std::optional<Ngx> n) {
  if (n) {
    g_ngx = *n;
    g_ngx_set.store(true, std::memory_order_release);
  } else {
    g_ngx_set.store(false, std::memory_order_release);
  }
}

detail::Counts detail::counts() noexcept {
  const auto r = [](const std::atomic<u64>& v) { return v.load(std::memory_order_relaxed); };
  return {r(g_created), r(g_released), r(g_forced),  r(g_evaluated),
          r(g_failed),  r(g_resets),   r(g_skipped), r(g_no_exposure)};
}

std::expected<std::string, std::string> prepare() {
  const auto hooks = present::present_hooks();
  ID3D12Device* const device = hooks.host_device != nullptr ? hooks.host_device() : nullptr;
  if (device == nullptr) return std::unexpected(std::string("no host D3D12 device"));
  auto core = load_core();
  if (!core) return std::unexpected(core.error());
  const auto [module, core_path] = *core;
  static constexpr std::array<const char*, 7> kExports = {
      "NVSDK_NGX_D3D12_Init_ProjectID",     "NVSDK_NGX_D3D12_GetCapabilityParameters",
      "NVSDK_NGX_D3D12_AllocateParameters", "NVSDK_NGX_D3D12_DestroyParameters",
      "NVSDK_NGX_D3D12_CreateFeature",      "NVSDK_NGX_D3D12_EvaluateFeature",
      "NVSDK_NGX_D3D12_ReleaseFeature"};
  std::array<FARPROC, 7> f{};
  for (usize i = 0; i < f.size(); ++i) {
    auto e = export_of(module, kExports[i]);
    if (!e) return std::unexpected(e.error());
    f[i] = *e;
  }
  const auto init = reinterpret_cast<InitProjectId>(f[0]);
  Ngx n;
  n.capability = reinterpret_cast<GetParams>(f[1]);
  n.allocate = reinterpret_cast<GetParams>(f[2]);
  n.destroy = reinterpret_cast<DestroyParams>(f[3]);
  n.create = reinterpret_cast<CreateFeature>(f[4]);
  n.evaluate = reinterpret_cast<EvaluateFeature>(f[5]);
  n.release = reinterpret_cast<ReleaseFeature>(f[6]);
  // The model's folder, searched after the program's own. Kept for the run:
  // NGX may look in the folder after init returns.
  const std::optional<std::string> model = model_folder();
  static std::wstring model_wide;
  static const wchar_t* paths[1] = {nullptr};
  static CommonInfo info{};
  if (model) {
    model_wide = wide(*model);
    paths[0] = model_wide.c_str();
  }
  const auto log_value = env::var(L"LARP_DLSS_LOG");
  const bool log = log_value && *log_value == "1";
  info = CommonInfo{model ? paths : nullptr, model ? 1u : 0u, nullptr, log ? &ngx_log : nullptr, log ? 1u : 0u, false};
  // NGX writes its own files (logs) under this folder.
  std::error_code ec;
  const std::wstring data = std::filesystem::temp_directory_path(ec).wstring();
  // A project identifier of ours (GUID form), engine "custom".
  constexpr const char* kProject = "6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
  const u32 result = init(kProject, kNgxEngineCustom, "1.0", data.c_str(), device, kNgxVersionApi, &info);
  if (!succeeded(result))
    return std::unexpected(std::format("NGX init refused ({}; core {})", result_text(result), core_path));
  const auto layout = detail::probe(n.allocate, n.destroy);
  if (!layout) return std::unexpected(std::string("NGX's parameter maps have neither known layout"));
  n.layout = *layout;
  Params* caps = nullptr;
  const u32 got = n.capability(&caps);
  if (!succeeded(got) || caps == nullptr)
    return std::unexpected(std::format("NGX gave no capability parameters ({})", result_text(got)));
  const Map map{caps, n.layout};
  const auto available = map.get_i32("SuperSampling.Available");
  const auto old_driver = map.get_i32("SuperSampling.NeedsUpdatedDriver");
  const auto init_result = map.get_i32("SuperSampling.FeatureInitResult");
  n.destroy(caps);
  if (old_driver && *old_driver != 0) return std::unexpected(std::string("DLSS needs a newer driver"));
  if (available != std::optional<i32>(1))
    return std::unexpected(std::format(
        "DLSS is not available (SuperSampling.Available {}, FeatureInitResult {}; model folder {})",
        available ? std::format("Some({})", *available) : std::string("None"), init_result_text(init_result),
        model.value_or("none: LARP_DLSS_PATH unset")));
  n.preset = preset();
  const auto jitter = env::var(L"LARP_DLSS_JITTER");
  n.negate_jitter = detail::parse_negate_jitter(jitter ? std::optional<std::string_view>(*jitter) : std::nullopt);
  if (!g_ngx_set.load(std::memory_order_acquire)) detail::install_ngx(n);
  return std::format("NGX core {}, model folder {}, preset {}, parameter maps with {}{}", core_path,
                     model.value_or("none (the program's own)"), detail::preset_name(n.preset), n.layout.name,
                     n.negate_jitter ? ", jitter negated (LARP_DLSS_JITTER=negate)" : "");
}

u32 create_context(void** context, const u8* desc, const void*) {
  if (context == nullptr || desc == nullptr) return kFfxParameter;
  if (read<u64>(desc, 0) != kCreateUpscale) {
    once_unknown("create", read<u64>(desc, 0));
    return kFfxUnknownDesctype;
  }
  u32 upscaler = upscaler_of(taken());
  if (upscaler == kOwn) {
    // The title took the FidelityFX path itself: the default.
    upscaler = kDlss;
    for (const u32 u : {kDlss, kFsr, kDitto})
      if (ready(u)) {
        upscaler = u;
        break;
      }
  }
  auto ctx = std::make_unique<Context>();
  u32 code = kFfxOk;
  if (upscaler == kFsr || upscaler == kDitto) {
    if (g_hooks.fsr_create != nullptr) {
      auto [fsr, made] = g_hooks.fsr_create(upscaler == kDitto ? 1 : 0, desc);
      ctx->fsr = std::move(fsr);
      code = made;
    } else {
      code = kFfxError;
    }
    // A context of the FSR kind, whatever the runtime answered.
    if (!ctx->fsr) ctx->fsr = std::make_shared<int>(0);
  }
  ctx->flags = read<u32>(desc, 0x10);
  ctx->max_render = {read<u32>(desc, 0x14), read<u32>(desc, 0x18)};
  ctx->max_upscale = {read<u32>(desc, 0x1C), read<u32>(desc, 0x20)};
  log_text(Level::Info, kModule,
           std::format("upscaler: the title made its FidelityFX context upscaler={} flags={:#x} hdr={} "
                       "depth_inverted={} auto_exposure={} max_render={}x{} max_upscale={}x{}",
                       name(upscaler), ctx->flags, (ctx->flags & kFfxHdr) != 0, (ctx->flags & kFfxDepthInverted) != 0,
                       (ctx->flags & kFfxAutoExposure) != 0, ctx->max_render[0], ctx->max_render[1],
                       ctx->max_upscale[0], ctx->max_upscale[1]));
  // Written whatever the runtime answered: the title does not test the result.
  *context = ctx.release();
  return code;
}

u32 destroy_context(void** context, const void*) {
  if (context == nullptr || *context == nullptr) return kFfxParameter;
  delete static_cast<Context*>(*context);
  *context = nullptr;
  log_text(Level::Debug, kModule, "upscaler: the title destroyed its FidelityFX context");
  return kFfxOk;
}

u32 query(void** context, u8* desc) {
  if (desc == nullptr) return kFfxParameter;
  const auto* ctx = context != nullptr ? static_cast<const Context*>(*context) : nullptr;
  if (ctx != nullptr && ctx->fsr && g_hooks.fsr_query != nullptr) {
    if (const auto code = g_hooks.fsr_query(ctx->fsr.get(), desc)) {
      const u64 kind = read<u64>(desc, 0);
      const usize i = kind == kQueryPhaseCount ? 0 : kind == kQueryJitterOffset ? 1 : 2;
      g_queries[i].fetch_add(1, std::memory_order_relaxed);
      return *code;
    }
  }
  return answer_query(desc);
}

u32 dispatch(void** context, const u8* desc) {
  if (context == nullptr || desc == nullptr) return kFfxParameter;
  if (read<u64>(desc, 0) != kDispatchUpscale) {
    once_unknown("dispatch", read<u64>(desc, 0));
    return kFfxUnknownDesctype;
  }
  auto* ctx = static_cast<Context*>(*context);
  if (ctx == nullptr) return kFfxParameter;
  const Ngx* n = ngx();
  Evaluation e;
  e.ctx = ctx;
  e.n = n;
  e.desc = desc;
  e.title_list = read<void*>(desc, 0x10);
  // FfxApiResource: the resource first, 0x30 bytes each.
  static constexpr std::array<usize, 5> kNamed = {0x18, 0x48, 0x78, 0xA8, 0x138};
  for (usize i = 0; i < kNamed.size(); ++i) e.named[i] = read<void*>(desc, kNamed[i]);
  e.jitter = {read<f32>(desc, 0x168), read<f32>(desc, 0x16C)};
  if (!ctx->fsr && n != nullptr && n->negate_jitter) e.jitter = {-e.jitter[0], -e.jitter[1]};
  e.scale = {read<f32>(desc, 0x170), read<f32>(desc, 0x174)};
  e.render = {read<u32>(desc, 0x178), read<u32>(desc, 0x17C)};
  e.upscale = {read<u32>(desc, 0x180), read<u32>(desc, 0x184)};
  e.frame_ms = read<f32>(desc, 0x190);
  e.pre_exposure = read<f32>(desc, 0x194);
  e.reset = read<u8>(desc, 0x198) != 0;
  const u32 dispatch_flags = read<u32>(desc, 0x1AC);
  if (dispatch_flags != 0 && !ctx->fsr) {
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed))
      log_text(Level::Warn, kModule,
               std::format("DLSS: a dispatch has FidelityFX flags DLSS has no input for (said once) flags={:#x}",
                           dispatch_flags));
  }
  {
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed))
      log_text(Level::Debug, kModule,
               std::format("upscaler: the title's first upscaler dispatch render={}x{} upscale={}x{} jitter={} {} "
                           "motion_scale={} {} frame_ms={} pre_exposure={} reset={} exposure_given={} upscaler={}",
                           e.render[0], e.render[1], e.upscale[0], e.upscale[1], e.jitter[0], e.jitter[1], e.scale[0],
                           e.scale[1], e.frame_ms, e.pre_exposure, e.reset, e.named[3] != nullptr,
                           ctx->fsr ? "FSR" : "DLSS"));
  }
  if (ctx->fsr)
    return g_hooks.fsr_dispatch != nullptr ? g_hooks.fsr_dispatch(ctx->fsr.get(), ctx->flags, desc, e.title_list)
                                           : kFfxError;
  if (n == nullptr) return kFfxError;
  e.dispatch = ctx->dispatches.fetch_add(1, std::memory_order_relaxed) + 1;
  const bool ran = g_hooks.with_state != nullptr && g_hooks.with_state(e.title_list, evaluate_body, &e);
  if (!ran) {
    g_skipped.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed))
      log_text(Level::Warn, kModule,
               std::format("DLSS: a dispatch recorded nothing; the list the title named has no host list, and the "
                           "output keeps what it had (said once; counted) list={:#x}",
                           reinterpret_cast<usize>(e.title_list)));
  }
  return e.code;
}

namespace detail {

bool wanted_for(std::optional<std::string_view> value) {
  if (!value) return true;
  std::string v(switches::detail::trimmed(*value));
  std::ranges::transform(v, v.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; });
  return !(v == "off" || v == "0");
}

std::optional<u32> parse_preset(std::optional<std::string_view> value, PresetRefused* refused) {
  const std::string_view v = switches::detail::trimmed(value.value_or(""));
  if (v.empty()) return kPresetM;
  std::string_view digits = v;
  if (digits.size() > 1 && digits[0] == '+' && digits[1] != '+' && digits[1] != '-') digits.remove_prefix(1);
  u32 n = 0;
  const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), n);
  const bool number = !digits.empty() && digits[0] != '-' && ec != std::errc::invalid_argument &&
                      end == digits.data() + digits.size();
  if (number) {
    if (ec == std::errc() && n <= 15) return n;
  } else if (v.size() == 1) {
    char c = v[0];
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 32);
    if (c >= 'A' && c <= 'O') return static_cast<u32>(c - 'A') + 1;
  }
  if (refused != nullptr) refused->value = std::string(v);
  return std::nullopt;
}

std::string preset_name(u32 preset) {
  if (preset >= 1 && preset <= 15) return std::string(1, static_cast<char>('A' + preset - 1));
  return std::to_string(preset);
}

bool parse_negate_jitter(std::optional<std::string_view> value) {
  static constexpr std::string_view kWords[1] = {"negate"};
  return switches::word_in("LARP_DLSS_JITTER", value, kWords).has_value();
}

std::optional<std::string> folder_of(std::optional<std::string> value) {
  if (!value || switches::detail::trimmed(*value).empty()) return std::nullopt;
  return value;
}

f32 halton(i32 index, i32 base) noexcept {
  f32 f = 1.0f, result = 0.0f;
  i32 current = index;
  while (current > 0) {
    f /= static_cast<f32>(base);
    result += f * static_cast<f32>(current % base);
    current = static_cast<i32>(std::floor(static_cast<f32>(current) / static_cast<f32>(base)));
  }
  return result;
}

i32 perf_quality(f32 ratio) noexcept {
  if (ratio >= 0.98f) return 5;  // DLAA
  if (ratio >= 0.65f) return 2;  // MaxQuality (0.667)
  if (ratio >= 0.57f) return 1;  // Balanced (0.58)
  if (ratio >= 0.49f) return 0;  // MaxPerf (0.5)
  return 3;                      // UltraPerformance (0.333)
}

std::array<u64, 4> queries() noexcept {
  std::array<u64, 4> out{};
  for (usize i = 0; i < 4; ++i) out[i] = g_queries[i].load(std::memory_order_relaxed);
  return out;
}

void reset_for_test() noexcept {
  g_asked_upscaler.store(kDefault, std::memory_order_relaxed);
  g_asked_scale.store(0x3F00'0000, std::memory_order_relaxed);
  g_taken.store(kNotTaken, std::memory_order_relaxed);
  g_reset_request.store(0, std::memory_order_relaxed);
  g_render_thread.store(false, std::memory_order_relaxed);
  const std::lock_guard guard(g_why_lock);
  g_missing = {};
  g_not_used.reset();
}

}  // namespace detail

}  // namespace larp::gpu::dlss
