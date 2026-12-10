// larp-gpu fsr.rs: AMD FSR (and DittoSR) in place of the title's FidelityFX
// upscaler (see fsr.h).
#include "larp/gpu/fsr.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>
#include <vector>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/draw.h"

namespace larp::gpu::fsr {

struct Runtime {
  // The runtime that made it.
  ffx::Library library = ffx::Library::Amd;
  // One caller at a time.
  std::mutex lock;
  ffx::Context context = nullptr;

  Runtime(ffx::Library library, ffx::Context context) : library(library), context(context) {}
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  ~Runtime();
};

namespace {

constexpr std::string_view kModule = "larp_gpu::fsr";

FsrHooks g_hooks;

std::atomic<u64> g_created{0}, g_destroyed{0}, g_refused{0}, g_evaluated{0}, g_failed{0}, g_skipped{0};

// Each runtime's answer, at the first ask.
std::mutex g_prepared_lock;
std::array<std::optional<std::expected<std::string, std::string>>, 2> g_prepared;

// The version the last context made runs, as the runtime names it.
std::mutex g_running_lock;
std::array<std::optional<std::string>, 2> g_running;

usize index(ffx::Library library) { return static_cast<usize>(library); }

std::optional<std::string> env_text(const wchar_t* name) {
  auto value = env::var(name);
  if (!value) return std::nullopt;
  return std::string(*value);
}

bool without_auto_exposure() {
  static const bool v = [] {
    const auto value = env_text(L"LARP_FSR_AUTO_EXPOSURE");
    return detail::parse_without_auto_exposure(value ? std::optional<std::string_view>(*value) : std::nullopt);
  }();
  return v;
}

std::optional<f32> pre_exposure_override() {
  static const std::optional<f32> v = [] {
    const auto value = env_text(L"LARP_FSR_PRE_EXPOSURE");
    return detail::parse_pre_exposure(value ? std::optional<std::string_view>(*value) : std::nullopt);
  }();
  return v;
}

// An f32 as Rust's Debug writes it (1.0, 0.25).
std::string rust_f32(f32 v) {
  std::string s = std::format("{}", v);
  if (std::isfinite(v) && s.find_first_of(".e") == std::string::npos) s += ".0";
  return s;
}

std::string utf8(const wchar_t* text, usize len) {
  if (len == 0) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(len), nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<usize>(std::max(n, 0)), '\0');
  WideCharToMultiByte(CP_UTF8, 0, text, static_cast<int>(len), out.data(), n, nullptr, nullptr);
  return out;
}

// The runtime's messages, the first 50.
void __cdecl message(u32 kind, const wchar_t* text) {
  static std::atomic<u64> said{0};
  if (text == nullptr || said.fetch_add(1, std::memory_order_relaxed) >= 50) return;
  std::string t = utf8(text, std::wcslen(text));
  while (!t.empty() && (t.back() == ' ' || t.back() == '\t' || t.back() == '\r' || t.back() == '\n')) t.pop_back();
  log_text(Level::Warn, kModule,
           std::format("upscaler: the FidelityFX runtime says: {} kind={}", t, kind == 0 ? "error" : "warning"));
}

void once_failed(std::string_view what, u32 result) {
  g_failed.fetch_add(1, std::memory_order_relaxed);
  static std::atomic<bool> said{false};
  if (!said.exchange(true, std::memory_order_relaxed))
    log_text(Level::Error, kModule,
             std::format("upscaler (FidelityFX): a call failed; the title's upscaled picture is not written (said "
                         "once; counted) what={} result={}",
                         what, result));
}

void own(const list::HostList* host_list, const char* what) {
  if (g_hooks.cardzones_own != nullptr) g_hooks.cardzones_own(host_list, what);
}

void transition(const list::HostList* host_list, usize resource, u32 before, u32 after) {
  if (g_hooks.title_transition != nullptr) {
    g_hooks.title_transition(host_list, resource, 0xffffffffu, before, after);
  } else {
    barriers::title_transition(host_list, resource, 0xffffffffu, before, after);
  }
}

}  // namespace

Runtime::~Runtime() {
  if (const ffx::Api* const api = ffx::api(library)) {
    // A context the runtime made, used by nothing still to run.
    const u32 result = api->destroy(&context, nullptr);
    if (result != ffx::kOk)
      log_text(Level::Warn, kModule,
               std::format("upscaler: a FidelityFX context could not be destroyed result={} upscaler={}", result,
                           ffx::name(library)));
    g_destroyed.fetch_add(1, std::memory_order_relaxed);
  }
}

void set_fsr_hooks(const FsrHooks& hooks) noexcept { g_hooks = hooks; }

std::expected<std::string, std::string> prepare(ffx::Library library) {
  const std::lock_guard guard(g_prepared_lock);
  auto& slot = g_prepared[index(library)];
  if (!slot) {
    slot = [&]() -> std::expected<std::string, std::string> {
      auto line = ffx::prepare(library);
      if (!line) return line;
      if (ffx::versions(library, ffx::kCreateUpscale).empty())
        return std::unexpected(
            std::format("the FidelityFX runtime offers no upscaler on this device ({})", *line));
      return line;
    }();
  }
  return *slot;
}

bool ready(ffx::Library library) {
  const std::lock_guard guard(g_prepared_lock);
  const auto& slot = g_prepared[index(library)];
  return slot && slot->has_value();
}

std::optional<std::string> version(ffx::Library library) {
  {
    const std::lock_guard guard(g_running_lock);
    if (g_running[index(library)]) return g_running[index(library)];
  }
  if (!ready(library)) return std::nullopt;
  auto versions = ffx::versions(library, ffx::kCreateUpscale);
  if (versions.empty()) return std::nullopt;
  return std::move(versions.front().second);
}

std::pair<Context, u32> create(ffx::Library library, const u8* desc) {
  const std::string_view name = ffx::name(library);
  CreateUpscale title;
  std::memcpy(&title, desc, sizeof title);
  const auto refused = [&](std::string_view why, u32 result) {
    g_refused.fetch_add(1, std::memory_order_relaxed);
    log_text(Level::Error, kModule,
             std::format("{}: the title's upscaler context was not made: {}; its dispatches record nothing and the "
                         "output keeps what it had result={}",
                         name, why, result));
    return std::pair<Context, u32>{Context{}, result == ffx::kOk ? ffx::kError : result};
  };
  const ffx::Api* const api = ffx::api(library);
  if (api == nullptr) return refused("no FidelityFX runtime", ffx::kError);
  auto backend = ffx::backend();
  if (!backend) return refused("no host device", ffx::kError);
  const std::optional<u32> headers = detail::title_version(desc);
  UpscaleVersion version_desc;
  version_desc.header.kind = ffx::kCreateUpscaleVersion;
  version_desc.version = headers.value_or(0);
  if (headers) backend->header.next = &version_desc.header;
  CreateUpscale make;
  make.header = ffx::Header{ffx::kCreateUpscale, &backend->header};
  make.flags = library == ffx::Library::Amd && without_auto_exposure() ? title.flags & ~kAutoExposure : title.flags;
  make.max_render = title.max_render;
  make.max_upscale = title.max_upscale;
  make.message = message;
  ffx::Context context = nullptr;
  // (What the context takes of the card is in no pool of the account: the
  // system's figures around its making say it.)
  const auto memory = [](const char* when) {
    if (g_hooks.log_video_memory != nullptr) g_hooks.log_video_memory(when);
  };
  memory("right before the upscaler's FidelityFX context is made");
  const u32 result = api->create(&context, &make.header, nullptr);
  memory("right after the upscaler's FidelityFX context is made");
  if (result != ffx::kOk || context == nullptr) return refused("the runtime refused it", result);
  g_created.fetch_add(1, std::memory_order_relaxed);
  std::optional<std::string> running = ffx::provider(library, &context);
  const std::optional<f32> pre = library == ffx::Library::Amd ? pre_exposure_override() : std::nullopt;
  log_text(Level::Info, kModule,
           std::format("{}: the title's upscaler context made flags={:#x} title_flags={:#x} auto_exposure={} "
                       "pre_exposure={} max_render={}x{} max_upscale={}x{} headers={} runs={}",
                       name, make.flags, title.flags, (make.flags & kAutoExposure) != 0,
                       pre ? std::format("Some({})", rust_f32(*pre)) : std::string("None"), title.max_render[0],
                       title.max_render[1], title.max_upscale[0], title.max_upscale[1],
                       headers ? std::format("{}.{}.{}", *headers >> 22, (*headers >> 12) & 0x3FF, *headers & 0xFFF)
                               : std::string("none"),
                       running ? *running : std::string("?")));
  {
    const std::lock_guard guard(g_running_lock);
    g_running[index(library)] = std::move(running);
  }
  return {Context{std::make_shared<Runtime>(library, context)}, ffx::kOk};
}

std::optional<u32> query(const Context& ctx, u8* desc) {
  Runtime* const runtime = ctx.runtime.get();
  if (runtime == nullptr) return std::nullopt;
  const ffx::Api* const api = ffx::api(runtime->library);
  if (api == nullptr) return std::nullopt;
  ffx::Header header;
  std::memcpy(&header, desc, sizeof header);
  usize size = 0;
  switch (header.kind) {
    case ffx::kQueryUpscaleJitterPhaseCount: size = 0x20; break;
    case ffx::kQueryUpscaleJitterOffset: size = 0x28; break;
    case ffx::kQueryUpscaleGpuMemory: size = 0x18; break;
    default: return std::nullopt;
  }
  std::array<u64, 5> copy{};
  std::memcpy(copy.data(), desc, size);
  copy[1] = 0;
  const std::lock_guard guard(runtime->lock);
  return api->query(&runtime->context, reinterpret_cast<ffx::Header*>(copy.data()));
}

const char* card_name(ffx::Library library) noexcept {
  return library == ffx::Library::Amd ? "layer: FSR upscaling" : "layer: DittoSR upscaling";
}

namespace {

struct DispatchWork {
  const Context* ctx = nullptr;
  u32 ctx_flags = 0;
  DispatchUpscale title;
  void* title_list = nullptr;
  const ffx::Api* api = nullptr;
  u32 code = ffx::kError;
  bool ran = false;
};

void dispatch_body(const list::HostList* list, draw::State& state, void* context) {
  auto& w = *static_cast<DispatchWork*>(context);
  w.ran = true;
  const std::shared_ptr<Runtime>& runtime = w.ctx->runtime;
  const DispatchUpscale& title = w.title;
  // Time the dispatch as its own zone in the LARP_CARD_TIMES sums.
  own(list, "layer: upscaler (FSR)");
  std::array<void*, 7> named{};
  for (usize i = 0; i < 7; ++i) named[i] = title.resources[i].resource;
  // Each resource stated as the title states it, where that holds the
  // runtime's use; else moved for the dispatch.
  const auto needs = [](usize i) { return i == kOutput ? ffx::kStateUnorderedAccess : ffx::kStateComputeRead; };
  struct Moved {
    usize i;
    u32 from, to;
  };
  std::vector<Moved> moved;
  for (usize i = 0; i < 7; ++i) {
    if (named[i] == nullptr || g_hooks.host_side == nullptr || !g_hooks.host_side(named[i])) continue;
    if ((title.resources[i].state & needs(i)) != 0) continue;
    moved.push_back({i, detail::legacy_state(title.resources[i].state), detail::legacy_state(needs(i))});
  }
  for (const Moved& m : moved) transition(list, reinterpret_cast<usize>(named[m.i]), m.from, m.to);
  std::array<ID3D12Resource*, 7> host{};
  for (usize i = 0; i < 7; ++i) {
    const auto find = i == kOutput ? g_hooks.output_resource : g_hooks.input_resource;
    host[i] = find != nullptr ? find(list, named[i]) : nullptr;
  }
  std::vector<usize> missing;
  for (const usize i : {kRequired[0], kRequired[1], kRequired[2], kOutput})
    if (host[i] == nullptr) missing.push_back(i);
  std::optional<u32> result;
  if (missing.empty()) {
    DispatchUpscale d = title;
    d.header.next = nullptr;
    d.command_list = g_hooks.host_list_commands != nullptr ? g_hooks.host_list_commands(list) : nullptr;
    for (usize i = 0; i < 7; ++i) {
      const bool was_moved = std::ranges::any_of(moved, [&](const Moved& m) { return m.i == i; });
      const u32 stated = was_moved ? needs(i) : title.resources[i].state;
      d.resources[i] = host[i] != nullptr ? ffx::resource(host[i], stated) : ffx::Resource{};
    }
    own(list, card_name(runtime->library));
    const f32 sharpness = g_hooks.sharpen_strength != nullptr ? g_hooks.sharpen_strength() : 0.0f;
    d.sharpen = sharpness > 0.0f ? 1 : 0;
    d.sharpness = sharpness;
    if (runtime->library == ffx::Library::Amd)
      if (const auto pre = pre_exposure_override()) d.pre_exposure = *pre;
    const std::lock_guard guard(runtime->lock);
    result = w.api->dispatch(&runtime->context, &d.header);
  } else {
    g_skipped.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<bool> said{false};
    if (!said.exchange(true, std::memory_order_relaxed)) {
      std::string list_text = "[";
      for (usize k = 0; k < missing.size(); ++k) list_text += std::format("{}{}", k == 0 ? "" : ", ", missing[k]);
      list_text += "]";
      log_text(Level::Warn, kModule,
               std::format("upscaler (FidelityFX): a dispatch recorded nothing; a resource the title named (by its "
                           "place: colour 0, depth 1, motion vectors 2, output 6) has no host copy, and the output "
                           "keeps what it had (said once; counted) missing={}",
                           list_text));
    }
  }
  for (const Moved& m : moved) transition(list, reinterpret_cast<usize>(named[m.i]), m.to, m.from);
  if (!result) return;
  // The runtime left the list in a state of its own.
  state.after_foreign(list);
  // The list's run needs the context: destroyed only after it.
  if (g_hooks.host_list_hold != nullptr) g_hooks.host_list_hold(list, runtime);
  if (*result != ffx::kOk) {
    once_failed("dispatching", *result);
    own(list, kAfterUpscaler);
    return;
  }
  g_evaluated.fetch_add(1, std::memory_order_relaxed);
  w.code = ffx::kOk;
  // The frame's depth, motion vectors and camera, for the frame generated at
  // its present.
  if (g_hooks.dlssfg_dispatched != nullptr) {
    Dispatched what;
    what.depth = named[1];
    what.vectors = named[2];
    what.render = title.render;
    what.upscale = title.upscale;
    what.vectors_scale = title.vectors_scale;
    what.jitter = title.jitter;
    what.reset = title.reset != 0;
    what.planes = title.planes;
    what.fov = title.fov;
    what.depth_inverted = (w.ctx_flags & kDepthInverted) != 0;
    what.vectors_jittered = (w.ctx_flags & kMvJittered) != 0;
    what.vectors_at_output = (w.ctx_flags & kDisplayResolutionMv) != 0;
    g_hooks.dlssfg_dispatched(list, w.title_list, what);
  }
  own(list, kAfterUpscaler);
}

}  // namespace

u32 dispatch(const Context& ctx, u32 ctx_flags, const u8* desc, void* title_list) {
  DispatchWork w;
  w.ctx = &ctx;
  w.ctx_flags = ctx_flags;
  std::memcpy(&w.title, desc, sizeof w.title);
  w.title_list = title_list;
  if (ctx.runtime == nullptr) {
    g_skipped.fetch_add(1, std::memory_order_relaxed);
    return ffx::kError;
  }
  w.api = ffx::api(ctx.runtime->library);
  if (w.api == nullptr) return ffx::kError;
  if (g_hooks.with_state != nullptr) g_hooks.with_state(title_list, dispatch_body, &w);
  if (!w.ran) g_skipped.fetch_add(1, std::memory_order_relaxed);
  return w.code;
}

namespace detail {

bool parse_without_auto_exposure(std::optional<std::string_view> value) {
  if (!value) return false;
  std::string v(switches::detail::trimmed(*value));
  std::ranges::transform(v, v.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; });
  return v == "0" || v == "off" || v == "false" || v == "no";
}

std::optional<f32> parse_pre_exposure(std::optional<std::string_view> value) {
  if (!value) return std::nullopt;
  std::string_view v = switches::detail::trimmed(*value);
  // Rust's f32 parse takes one leading '+'.
  if (v.size() > 1 && v[0] == '+' && v[1] != '+' && v[1] != '-') v.remove_prefix(1);
  if (v.empty()) return std::nullopt;
  f32 out = 0;
  const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), out, std::chars_format::general);
  if (ec != std::errc() || end != v.data() + v.size()) return std::nullopt;
  if (!std::isfinite(out) || !(out > 0.0f)) return std::nullopt;
  return out;
}

u32 legacy_state(u32 state) noexcept {
  constexpr std::array<std::pair<u32, u32>, 9> kMap = {{
      {ffx::kStateUnorderedAccess, 0x8},
      {ffx::kStateComputeRead, 0x40},
      {1u << 3, 0x80},   // pixel read
      {1u << 4, 0x800},  // copy source
      {1u << 5, 0x400},  // copy destination
      {1u << 6, 0x200},  // indirect argument
      {1u << 8, 0x4},    // render target
      {1u << 9, 0x10},   // depth attachment
      {1u << 0, 0},      // common
  }};
  u32 out = 0;
  for (const auto& [bit, legacy] : kMap)
    if ((state & bit) != 0) out |= legacy;
  return out;
}

std::optional<u32> title_version(const u8* desc) {
  ffx::Header header;
  std::memcpy(&header, desc, sizeof header);
  const ffx::Header* next = header.next;
  // (The title chains two: its console backend's and the version.)
  for (int k = 0; k < 8; ++k) {
    if (next == nullptr) return std::nullopt;
    ffx::Header at;
    std::memcpy(&at, next, sizeof at);
    if (at.kind == ffx::kCreateUpscaleVersion) {
      UpscaleVersion v;
      std::memcpy(&v, next, sizeof v);
      return v.version;
    }
    next = at.next;
  }
  return std::nullopt;
}

Counts counts() noexcept {
  const auto r = std::memory_order_relaxed;
  return {g_created.load(r),   g_destroyed.load(r), g_refused.load(r),
          g_evaluated.load(r), g_failed.load(r),    g_skipped.load(r)};
}

}  // namespace detail

}  // namespace larp::gpu::fsr
