// DLSS or FSR in place of the title's upscaler (dlss.rs, in part): the
// Rust's own tests (the off switch, NGX's result names, the blank folder
// variable), the preset and jitter variables, the choice taken at the frame
// reset and the request raised, the render size, the settings line and the
// queries a DLSS context answers; NGX's parameter maps, the contexts and
// the evaluation, on a fake NGX core.
#include <array>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>
#include <bit>
#include <cmath>
#include <cstring>
#include <set>
#include <string>

#include "check.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/draw.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace dlss = larp::gpu::dlss;

namespace {

bool g_fsr = false, g_ditto = false;
int g_slotfree = 0;

// A fake NGX core: parameter maps whose table holds plain functions in
// either overload layout, and features that record what they were made and
// evaluated with.
struct Fake : dlss::Params {
  std::map<std::string, u32> u32s;
  std::map<std::string, i32> i32s;
  std::map<std::string, f32> f32s;
  std::map<std::string, void*> res;
};
Fake* fake(const dlss::Params* p) { return static_cast<Fake*>(const_cast<dlss::Params*>(p)); }

constexpr u32 kNgxOk = 1, kNgxFail = 0xBAD0'0000;

void set_u32(dlss::Params* p, const char* n, u32 v) { fake(p)->u32s[n] = v; }
void set_i32(dlss::Params* p, const char* n, i32 v) { fake(p)->i32s[n] = v; }
void set_f32(dlss::Params* p, const char* n, f32 v) { fake(p)->f32s[n] = v; }
void set_res(dlss::Params* p, const char* n, void* v) { fake(p)->res[n] = v; }
template <typename T>
u32 get_from(const std::map<std::string, T>& m, const char* n, u64* out) {
  const auto it = m.find(n);
  if (it == m.end()) return kNgxFail;
  std::memcpy(out, &it->second, sizeof(T));
  return kNgxOk;
}
u32 get_u32(const dlss::Params* p, const char* n, u64* out) { return get_from(fake(p)->u32s, n, out); }
u32 get_i32(const dlss::Params* p, const char* n, u64* out) { return get_from(fake(p)->i32s, n, out); }
u32 get_f32(const dlss::Params* p, const char* n, u64* out) { return get_from(fake(p)->f32s, n, out); }
u32 nope() { return kNgxFail; }

template <typename F>
usize fn(F f) {
  return reinterpret_cast<usize>(f);
}
// Set: pointer, D3D12, D3D11, i32, u32, f64, f32, u64; Get the same; Reset.
const std::array<usize, 17> kReverse = {fn(&set_res), fn(&set_res), fn(&nope),    fn(&set_i32), fn(&set_u32), fn(&nope),
                                        fn(&set_f32), fn(&nope),    fn(&nope),    fn(&nope),    fn(&nope),    fn(&get_i32),
                                        fn(&get_u32), fn(&nope),    fn(&get_f32), fn(&nope),    fn(&nope)};
// Set: u64, f32, f64, u32, i32, D3D11, D3D12, pointer; Get the same; Reset.
const std::array<usize, 17> kDeclared = {fn(&nope),    fn(&set_f32), fn(&nope), fn(&set_u32), fn(&set_i32), fn(&nope),
                                         fn(&set_res), fn(&set_res), fn(&nope), fn(&get_f32), fn(&nope),    fn(&get_u32),
                                         fn(&get_i32), fn(&nope),    fn(&nope), fn(&nope),    fn(&nope)};
const std::array<usize, 17> kBroken = [] {
  std::array<usize, 17> t{};
  t.fill(fn(&nope));
  return t;
}();

const usize* g_table = kReverse.data();
int g_maps = 0, g_releases = 0, g_creates = 0;
u32 g_create_result = kNgxOk, g_evaluate_result = kNgxOk;
struct Made {
  void* list;
  Fake params;
};
std::vector<Made> g_made, g_evaluated;

u32 allocate(dlss::Params** out) {
  auto* f = new Fake;
  f->vtable = g_table;
  ++g_maps;
  *out = f;
  return kNgxOk;
}
u32 destroy(dlss::Params* p) {
  delete fake(p);
  --g_maps;
  return kNgxOk;
}
u32 create(void* list, i32 feature, dlss::Params* params, void** handle) {
  ++g_creates;
  if (feature != 1 || g_create_result != kNgxOk) return g_create_result == kNgxOk ? kNgxFail : g_create_result;
  g_made.push_back({list, *fake(params)});
  *handle = new int(0);
  return kNgxOk;
}
u32 evaluate(void* list, const void*, const dlss::Params* params, const void*) {
  g_evaluated.push_back({list, *fake(params)});
  return g_evaluate_result;
}
u32 release(void* handle) {
  delete static_cast<int*>(handle);
  ++g_releases;
  return kNgxOk;
}

void set_ngx(bool on, bool negate_jitter = false) {
  if (!on) {
    dlss::detail::install_ngx(std::nullopt);
    return;
  }
  dlss::Ngx n;
  n.capability = &allocate;
  n.allocate = &allocate;
  n.destroy = &destroy;
  n.create = &create;
  n.evaluate = &evaluate;
  n.release = &release;
  n.layout = dlss::kLayouts[0];
  n.negate_jitter = negate_jitter;
  dlss::detail::install_ngx(n);
}


void install() {
  dlss::detail::reset_for_test();
  g_fsr = g_ditto = false;
  set_ngx(false);
  g_slotfree = 0;
  dlss::DlssHooks h;
  h.fsr_ready = [](u8 library) { return library == 0 ? g_fsr : g_ditto; };
  h.fsr_version = [](u8 library) -> std::optional<std::string> {
    if (library == 0) return std::string("3.1.4");
    return std::nullopt;
  };
  h.slotfree_frame_reset = [] { ++g_slotfree; };
  dlss::set_dlss_hooks(h);
}

constexpr std::array<std::string_view, 19> kNames = {
    "Fail",           "FeatureNotSupported",    "PlatformError", "FeatureAlreadyExists",
    "FeatureNotFound", "InvalidParameter",      "ScratchBufferTooSmall", "NotInitialized",
    "UnsupportedInputFormat", "RWFlagMissing",  "MissingInput",  "UnableToInitializeFeature",
    "OutOfDate",      "OutOfGPUMemory",         "UnsupportedFormat", "UnableToWriteToAppDataPath",
    "UnsupportedParameter", "Denied",           "NotImplemented"};

}  // namespace

TEST(gpu_dlss_upscaler_off_by_text_or_number_is_unhooked) {
  CHK(dlss::detail::wanted_for(std::nullopt));
  for (const std::string_view off : {"off", " OFF ", "0", " 0 "}) CHK(!dlss::detail::wanted_for(off));
  for (const std::string_view on : {"dlss", "fsr", "dittosr", "1", "2", "3", ""}) CHK(dlss::detail::wanted_for(on));
}

TEST(gpu_dlss_every_failure_of_the_header_has_its_name_and_a_meaning_of_its_own) {
  std::set<std::string_view> meanings;
  for (u32 at = 0; at < kNames.size(); ++at) {
    const u32 result = 0xBAD0'0000u + at;
    CHK(!dlss::succeeded(result));
    const auto named = dlss::result_name(result);
    CHK(named && named->name == kNames[at]);
    if (named) {
      CHK(!named->meaning.empty());
      meanings.insert(named->meaning);
    }
  }
  CHK(meanings.size() == kNames.size());
  CHK(dlss::succeeded(1) && dlss::succeeded(0));
}

TEST(gpu_dlss_results_are_shown_with_their_name_or_as_their_number) {
  CHK(dlss::result_text(0xBAD0'0005) ==
      "0xbad00005 (InvalidParameter: a parameter had the wrong value or type, or a required one was missing)");
  CHK(dlss::result_text(0xBAD0'0000) == "0xbad00000 (Fail: a failure of no named kind)");
  CHK(dlss::result_text(0xBAD0'0012).starts_with("0xbad00012 (NotImplemented: "));
  for (const auto& [result, shown] : std::array<std::pair<u32, std::string_view>, 3>{
           {{0xBAD0'0013, "0xbad00013"}, {1, "0x1"}, {0x8007'000E, "0x8007000e"}}}) {
    CHK(!dlss::result_name(result));
    CHK(dlss::result_text(result) == shown);
  }
  CHK(dlss::init_result_text(static_cast<i32>(0xBAD0'000Bu)).starts_with("0xbad0000b (UnableToInitializeFeature: "));
  CHK(dlss::init_result_text(1) == "0x1");
  CHK(dlss::init_result_text(std::nullopt) == "not given");
}

TEST(gpu_dlss_a_variable_that_is_unset_empty_or_blank_names_no_folder) {
  for (const auto& v : {std::optional<std::string>{}, std::optional<std::string>(""), std::optional<std::string>("  "),
                        std::optional<std::string>("\t")})
    CHK(!dlss::detail::folder_of(v));
  CHK(dlss::detail::folder_of(std::string("C:\\Larp\\bin\\dlss")) == std::optional<std::string>("C:\\Larp\\bin\\dlss"));
}

TEST(gpu_dlss_preset_by_letter_or_number) {
  dlss::detail::PresetRefused refused;
  CHK(dlss::detail::parse_preset(std::nullopt, &refused) == dlss::kPresetM);
  CHK(dlss::detail::parse_preset("  ", &refused) == dlss::kPresetM);
  CHK(dlss::detail::parse_preset("a", &refused) == 1u);
  CHK(dlss::detail::parse_preset(" K ", &refused) == 11u);
  CHK(dlss::detail::parse_preset("O", &refused) == 15u);
  CHK(dlss::detail::parse_preset("0", &refused) == 0u);
  CHK(dlss::detail::parse_preset("15", &refused) == 15u);
  CHK(dlss::detail::parse_preset("+3", &refused) == 3u);
  for (const std::string_view bad : {"16", "P", "-1", "MM", "1.5", "99999999999"}) {
    refused.value.clear();
    CHK(!dlss::detail::parse_preset(bad, &refused));
    CHK(refused.value == bad);
  }
  CHK(dlss::detail::preset_name(13) == "M");
  CHK(dlss::detail::preset_name(1) == "A");
  CHK(dlss::detail::preset_name(0) == "0");
  CHK(dlss::detail::parse_negate_jitter("negate") && dlss::detail::parse_negate_jitter(" NEGATE "));
  CHK(!dlss::detail::parse_negate_jitter(std::nullopt) && !dlss::detail::parse_negate_jitter("flip"));
}

TEST(gpu_dlss_the_choice_is_taken_at_the_frame_reset_and_the_request_raised_until_then) {
  install();
  set_ngx(true);
  // Before the title asks: the default, DLSS where it is ready.
  CHK(dlss::upscaler() == dlss::kDlss && dlss::on());
  CHK(dlss::render_size(3840, 2160) == std::pair<i32, i32>{1920, 1088});
  // The title has asked: what is asked later waits for its reset.
  dlss::ask_upscaler(dlss::kOwn);
  CHK(dlss::upscaler() == dlss::kDlss);
  u8 request = 0;
  dlss::render_frame_begins();
  CHK(request == 0);
  dlss::reset_hooked(reinterpret_cast<usize>(&request));
  dlss::render_thread_hooked();
  CHK(dlss::live());
  dlss::render_frame_begins();
  CHK(request == 1);
  CHK(dlss::status() == "Waits for the title's frame reset.");
  dlss::resetting();
  CHK(g_slotfree == 1);
  CHK(dlss::upscaler() == dlss::kOwn && !dlss::on() && !dlss::answers());
  request = 0;
  dlss::render_frame_begins();
  CHK(request == 0);
  CHK(dlss::status().empty());
  // A scale asked: the grid's nearest line, not past the output's.
  dlss::ask_upscaler(std::nullopt);
  dlss::ask_scale(2.0 / 3.0);
  dlss::resetting();
  CHK(dlss::render_size(3840, 2160) == std::pair<i32, i32>{2560, 1440});
  CHK(dlss::render_size(1920, 1080) == std::pair<i32, i32>{1280, 720});
  dlss::ask_scale(1.0);
  dlss::resetting();
  CHK(dlss::render_size(1000, 30) == std::pair<i32, i32>{992, 16});
  dlss::ask_scale(0.0);
  dlss::resetting();
  CHK(dlss::render_size(1920, 1080) == std::pair<i32, i32>{16, 16});
  dlss::detail::reset_for_test();
}

TEST(gpu_dlss_an_upscaler_not_ready_is_not_answered_and_the_status_says_why) {
  install();
  // Neither ready: the title's own.
  CHK(dlss::upscaler() == dlss::kOwn);
  g_fsr = true;
  CHK(dlss::upscaler() == dlss::kFsr);
  CHK(dlss::status() == "FSR 3.1.4 answers.");
  dlss::ask_upscaler(dlss::kDlss);
  CHK(dlss::upscaler() == dlss::kOwn);
  CHK(dlss::status() == "DLSS not there: not readied.");
  dlss::missing(dlss::kDlss, "no NVIDIA card");
  dlss::missing(dlss::kDlss, "later reason");
  CHK(dlss::status() == "DLSS not there: no NVIDIA card.");
  set_ngx(true);
  CHK(dlss::status() == "DLSS answers.");
  g_ditto = true;
  dlss::ask_upscaler(dlss::kDitto);
  CHK(dlss::status() == "DittoSR answers.");
  // Unknown numbers: the default.
  dlss::ask_upscaler(7);
  CHK(dlss::upscaler() == dlss::kDlss);
  // Taken, then changed with no reset hooked: at the next start.
  CHK(dlss::answers() == dlss::wanted());
  set_ngx(false);
  CHK(dlss::status() == "Taken at the next start.");
  dlss::not_used("no host device");
  CHK(dlss::status() == "Not there: no host device.");
  CHK(!dlss::answers() && !dlss::live());
  dlss::mode_picked(1, 2);
  dlss::detail::reset_for_test();
}

TEST(gpu_dlss_jitter_and_phase_count_are_answered_as_fsr_answers_them) {
  CHK(dlss::detail::halton(1, 2) == 0.5f);
  CHK(dlss::detail::halton(2, 2) == 0.25f);
  CHK(dlss::detail::halton(3, 2) == 0.75f);
  CHK(std::abs(dlss::detail::halton(1, 3) - 1.0f / 3.0f) < 1e-6f);
  CHK(std::abs(dlss::detail::halton(5, 3) - 7.0f / 9.0f) < 1e-6f);
  CHK(dlss::detail::halton(0, 2) == 0.0f);
  CHK(dlss::detail::perf_quality(1.0f) == 5 && dlss::detail::perf_quality(0.667f) == 2 &&
      dlss::detail::perf_quality(0.58f) == 1 && dlss::detail::perf_quality(0.5f) == 0 &&
      dlss::detail::perf_quality(0.333f) == 3);

  const auto before = dlss::detail::queries();
  alignas(8) std::array<u8, 0x28> desc{};
  const auto put = [&](usize at, auto v) { std::memcpy(desc.data() + at, &v, sizeof v); };
  // Phase count: 8 times the ratio of areas.
  i32 count = 0;
  put(0, u64{0x0001'0004});
  put(0x10, u32{1920});
  put(0x14, u32{3840});
  put(0x18, &count);
  CHK(dlss::answer_query(desc.data()) == dlss::kFfxOk);
  CHK(count == 32);
  put(0x10, u32{0});
  CHK(dlss::answer_query(desc.data()) == dlss::kFfxParameter);
  // Jitter: the index wraps, Halton(2, 3) less a half.
  f32 x = 9, y = 9;
  desc = {};
  put(0, u64{0x0001'0005});
  put(0x10, i32{-1});
  put(0x14, i32{32});
  put(0x18, &x);
  put(0x20, &y);
  CHK(dlss::answer_query(desc.data()) == dlss::kFfxOk);
  CHK(x == dlss::detail::halton(32, 2) - 0.5f && y == dlss::detail::halton(32, 3) - 0.5f);
  put(0x10, i32{0});
  CHK(dlss::answer_query(desc.data()) == dlss::kFfxOk);
  CHK(x == 0.0f && std::abs(y + 1.0f / 6.0f) < 1e-6f);
  put(0x14, i32{0});
  CHK(dlss::answer_query(desc.data()) == dlss::kFfxParameter);
  // Memory: none.
  std::array<u64, 2> memory = {7, 7};
  desc = {};
  put(0, u64{0x0001'0008});
  put(0x10, memory.data());
  CHK(dlss::answer_query(desc.data()) == dlss::kFfxOk);
  CHK(memory == std::array<u64, 2>{0, 0});
  // Other kinds and no description.
  put(0, u64{0x0002'0000});
  CHK(dlss::answer_query(desc.data()) == dlss::kFfxUnknownDesctype);
  CHK(dlss::answer_query(nullptr) == dlss::kFfxParameter);
  const auto after = dlss::detail::queries();
  CHK(after[0] - before[0] == 2 && after[1] - before[1] == 3 && after[2] - before[2] == 1 &&
      after[3] - before[3] == 1);
}

// ---- NGX, the contexts and the evaluation ----

namespace {

int g_title_list = 0, g_host_list = 0, g_commands = 0;
std::array<int, 5> g_named{};  // the title's colour, depth, vectors, exposure, output
std::array<int, 5> g_host{};   // their host copies
std::vector<std::string> g_zones, g_memory;
std::vector<std::shared_ptr<void>> g_held;
std::optional<dlss::Dispatched> g_told;
std::vector<std::pair<void*, bool>> g_sharpened;
std::vector<std::tuple<const void*, u32, void*>> g_fsr_dispatched;
std::vector<u8> g_fsr_created;
bool g_fsr_query = false;
bool g_no_output = false;

ID3D12Resource* host_of(const gpu::list::HostList*, void* r) {
  for (usize i = 0; i < 5; ++i)
    if (r == &g_named[i]) {
      if (i == 4 && g_no_output) return nullptr;
      return reinterpret_cast<ID3D12Resource*>(&g_host[i]);
    }
  return nullptr;
}

void install_list_hooks() {
  dlss::DlssHooks h;
  h.fsr_ready = [](u8 library) { return library == 0 ? g_fsr : g_ditto; };
  h.fsr_create = [](u8 library, const u8*) -> std::pair<std::shared_ptr<void>, u32> {
    g_fsr_created.push_back(library);
    return {std::make_shared<int>(library), 0};
  };
  h.fsr_query = [](const void*, u8*) -> std::optional<u32> {
    if (!g_fsr_query) return std::nullopt;
    return 0;
  };
  h.fsr_dispatch = [](const void* fsr, u32 flags, const u8*, void* title_list) -> u32 {
    g_fsr_dispatched.emplace_back(fsr, flags, title_list);
    return 0;
  };
  h.with_state = [](void* title_list, dlss::ListBody body, void* context) {
    if (title_list != &g_title_list) return false;
    gpu::draw::State state;
    body(reinterpret_cast<const gpu::list::HostList*>(&g_host_list), state, context);
    return true;
  };
  h.input_resource = &host_of;
  h.output_resource = &host_of;
  h.host_list_commands = [](const gpu::list::HostList*) {
    return reinterpret_cast<ID3D12GraphicsCommandList*>(&g_commands);
  };
  h.host_list_hold = [](const gpu::list::HostList*, std::shared_ptr<void> held) { g_held.push_back(std::move(held)); };
  h.cardzones_own = [](const gpu::list::HostList*, const char* what) { g_zones.emplace_back(what); };
  h.log_video_memory = [](const char* when) { g_memory.emplace_back(when); };
  h.sharpen_record = [](const gpu::list::HostList*, gpu::draw::State&, ID3D12Resource* out, bool hdr) {
    g_sharpened.emplace_back(out, hdr);
  };
  h.dlssfg_dispatched = [](const gpu::list::HostList*, void* title_list, const dlss::Dispatched& what) {
    if (title_list == &g_title_list) g_told = what;
  };
  dlss::set_dlss_hooks(h);
}

void start() {
  dlss::detail::reset_for_test();
  g_fsr = g_ditto = false;
  g_table = kReverse.data();
  g_create_result = g_evaluate_result = kNgxOk;
  g_made.clear();
  g_evaluated.clear();
  g_zones.clear();
  g_memory.clear();
  g_held.clear();
  g_told.reset();
  g_sharpened.clear();
  g_fsr_dispatched.clear();
  g_fsr_created.clear();
  g_fsr_query = false;
  g_no_output = false;
  install_list_hooks();
}

struct Desc {
  alignas(8) std::array<u8, 0x1B0> bytes{};
  template <typename T>
  Desc& put(usize at, T v) {
    std::memcpy(bytes.data() + at, &v, sizeof v);
    return *this;
  }
  u8* data() { return bytes.data(); }
};

Desc create_desc(u32 flags, std::array<u32, 2> render, std::array<u32, 2> upscale) {
  Desc d;
  d.put(0, u64{0x0001'0000}).put(0x10, flags).put(0x14, render[0]).put(0x18, render[1]);
  d.put(0x1C, upscale[0]).put(0x20, upscale[1]);
  return d;
}

Desc dispatch_desc(std::array<u32, 2> render, std::array<u32, 2> upscale, bool reset = false,
                   void* title_list = &g_title_list, bool exposure = false) {
  Desc d;
  d.put(0, u64{0x0001'0001}).put(0x10, title_list);
  d.put(0x18, static_cast<void*>(&g_named[0])).put(0x48, static_cast<void*>(&g_named[1]));
  d.put(0x78, static_cast<void*>(&g_named[2])).put(0x138, static_cast<void*>(&g_named[4]));
  if (exposure) d.put(0xA8, static_cast<void*>(&g_named[3]));
  d.put(0x168, 0.25f).put(0x16C, -0.25f).put(0x170, 0.0f).put(0x174, 2.0f);
  d.put(0x178, render[0]).put(0x17C, render[1]).put(0x180, upscale[0]).put(0x184, upscale[1]);
  d.put(0x190, 16.5f).put(0x194, 0.0f).put(0x198, u8{reset ? u8{1} : u8{0}});
  d.put(0x19C, 0.1f).put(0x1A0, 1000.0f).put(0x1A4, 1.2f);
  return d;
}

}  // namespace

TEST(gpu_dlss_the_parameter_maps_layout_is_found_by_a_probe) {
  for (const auto& [table, want] : std::array<std::pair<const usize*, std::optional<std::string_view>>, 3>{
           {{kReverse.data(), "overloads in reverse order"},
            {kDeclared.data(), "overloads in declared order"},
            {kBroken.data(), std::nullopt}}}) {
    g_table = table;
    const auto layout = dlss::detail::probe(&allocate, &destroy);
    CHK((layout ? std::optional<std::string_view>(layout->name) : std::nullopt) == want);
    CHK(g_maps == 0);
  }
  g_table = kDeclared.data();
  dlss::Params* p = nullptr;
  allocate(&p);
  const dlss::Map map{p, dlss::kLayouts[1]};
  map.set_i32("a", -5);
  map.set_u32("b", 0xFFFF'FFFFu);
  CHK(map.get_i32("a") == std::optional<i32>(-5));
  CHK(map.get_u32("b") == std::optional<u32>(0xFFFF'FFFFu));
  CHK(!map.get_u32("a") && !map.get_i32("c"));
  destroy(p);
  g_table = kReverse.data();
}

TEST(gpu_dlss_a_missed_dispatch_resets_history_once) {
  dlss::detail::History history;
  CHK(history.needs_reset(1, false));
  history.evaluated(1, kNgxOk);
  CHK(!history.needs_reset(2, false));
  // Dispatch 2 has no host list or input, so NGX never sees it.
  CHK(history.needs_reset(3, false));
  history.evaluated(3, kNgxOk);
  CHK(!history.needs_reset(4, false));
}

TEST(gpu_dlss_a_failed_camera_cut_is_retried_on_the_next_evaluation) {
  dlss::detail::History history;
  history.evaluated(1, kNgxOk);
  CHK(history.needs_reset(2, true));
  history.evaluated(2, kNgxFail);
  CHK(history.needs_reset(3, false));
  history.evaluated(3, kNgxFail);
  CHK(history.needs_reset(4, false));
  history.evaluated(4, kNgxOk);
  CHK(!history.needs_reset(5, false));
  CHK(dlss::detail::History{}.needs_reset(5, false));
}

TEST(gpu_dlss_only_a_history_a_dispatch_does_not_follow_counts_as_skipped) {
  dlss::detail::History history;
  CHK(!history.skipped(1));
  history.evaluated(1, kNgxOk);
  CHK(!history.skipped(2));
  CHK(history.skipped(3));
  history.evaluated(3, kNgxFail);
  CHK(!history.skipped(4));
}

TEST(gpu_dlss_a_dlss_context_evaluates_on_the_titles_list) {
  start();
  set_ngx(true);
  const auto before = dlss::detail::counts();
  void* ctx = nullptr;
  // Not a create description; nothing to write to.
  Desc wrong = create_desc(0, {1, 1}, {1, 1});
  wrong.put(0, u64{0x0001'0001});
  CHK(dlss::create_context(&ctx, wrong.data(), nullptr) == dlss::kFfxUnknownDesctype && ctx == nullptr);
  CHK(dlss::create_context(nullptr, wrong.data(), nullptr) == dlss::kFfxParameter);
  // HDR, jittered vectors, inverted depth; render sizes up to 1280x720.
  Desc made = create_desc(0xD, {1280, 720}, {2560, 1440});
  REQUIRE(dlss::create_context(&ctx, made.data(), nullptr) == dlss::kFfxOk);
  REQUIRE(ctx != nullptr);
  // A query on it: answered here.
  i32 phases = 0;
  Desc q;
  q.put(0, u64{0x0001'0004}).put(0x10, u32{1280}).put(0x14, u32{2560}).put(0x18, &phases);
  CHK(dlss::query(&ctx, q.data()) == dlss::kFfxOk && phases == 32);

  // The first dispatch: the feature made for the context's largest render
  // size, then evaluated with a reset (no history).
  Desc first = dispatch_desc({1152, 648}, {2560, 1440});
  CHK(dlss::dispatch(&ctx, first.data()) == dlss::kFfxOk);
  REQUIRE(g_made.size() == 1 && g_evaluated.size() == 1);
  const Fake& c = g_made[0].params;
  CHK(g_made[0].list == &g_commands);
  CHK(c.u32s.at("Width") == 1280 && c.u32s.at("Height") == 720 && c.u32s.at("OutWidth") == 2560 &&
      c.u32s.at("OutHeight") == 1440);
  CHK(c.i32s.at("PerfQualityValue") == 0);
  // HDR, vectors at the render size, jittered, inverted depth, auto exposure.
  CHK(c.i32s.at("DLSS.Feature.Create.Flags") == 0x4F);
  CHK(c.u32s.at("DLSS.Hint.Render.Preset.DLAA") == dlss::kPresetM &&
      c.u32s.at("DLSS.Hint.Render.Preset.UltraQuality") == dlss::kPresetM);
  CHK(c.i32s.at("FreeMemOnReleaseFeature") == 1);
  const Fake& v = g_evaluated[0].params;
  CHK(g_evaluated[0].list == &g_commands);
  CHK(v.res.at("Color") == &g_host[0] && v.res.at("Depth") == &g_host[1] && v.res.at("MotionVectors") == &g_host[2] &&
      v.res.at("Output") == &g_host[4] && v.res.at("ExposureTexture") == nullptr);
  CHK(v.i32s.at("Reset") == 1);
  CHK(v.f32s.at("Jitter.Offset.X") == 0.25f && v.f32s.at("Jitter.Offset.Y") == -0.25f);
  CHK(v.f32s.at("MV.Scale.X") == 1.0f && v.f32s.at("MV.Scale.Y") == 2.0f);
  CHK(v.f32s.at("DLSS.Pre.Exposure") == 1.0f && v.f32s.at("FrameTimeDeltaInMsec") == 16.5f);
  CHK(v.u32s.at("DLSS.Render.Subrect.Dimensions.Width") == 1152);
  CHK(g_zones == std::vector<std::string>{dlss::kCardUpscaling, "layer: upscaler (DLSS)", dlss::kCardUpscaling,
                                          dlss::kAfterUpscaler});
  CHK(g_memory.size() == 2);
  CHK(g_held.size() == 1);
  CHK(g_sharpened == std::vector<std::pair<void*, bool>>{{&g_host[4], true}});
  REQUIRE(g_told.has_value());
  CHK(g_told->depth == &g_named[1] && g_told->vectors == &g_named[2] && g_told->reset);
  CHK(g_told->render == std::array<u32, 2>{1152, 648} && g_told->upscale == std::array<u32, 2>{2560, 1440});
  CHK(g_told->planes == std::array<f32, 2>{0.1f, 1000.0f} && g_told->fov == 1.2f);
  CHK(g_told->depth_inverted && g_told->vectors_jittered && !g_told->vectors_at_output);

  // The next: the same feature, its history followed.
  CHK(dlss::dispatch(&ctx, first.data()) == dlss::kFfxOk);
  CHK(g_made.size() == 1 && g_evaluated.back().params.i32s.at("Reset") == 0);
  // The title's camera cut.
  Desc cut = dispatch_desc({1152, 648}, {2560, 1440}, true);
  CHK(dlss::dispatch(&ctx, cut.data()) == dlss::kFfxOk && g_evaluated.back().params.i32s.at("Reset") == 1);
  // A dispatch on a list with no host list: nothing; the next resets.
  Desc lost = dispatch_desc({1152, 648}, {2560, 1440}, false, &g_commands);
  CHK(dlss::dispatch(&ctx, lost.data()) == dlss::kFfxError);
  const usize evaluations = g_evaluated.size();
  CHK(dlss::dispatch(&ctx, first.data()) == dlss::kFfxOk);
  CHK(g_evaluated.size() == evaluations + 1 && g_evaluated.back().params.i32s.at("Reset") == 1);
  // No host output: nothing recorded.
  g_no_output = true;
  CHK(dlss::dispatch(&ctx, first.data()) == dlss::kFfxError && g_evaluated.size() == evaluations + 1);
  g_no_output = false;
  // An exposure texture asks for no auto exposure: the feature made with
  // auto exposure still fits.
  Desc exposed = dispatch_desc({1152, 648}, {2560, 1440}, false, &g_title_list, true);
  CHK(dlss::dispatch(&ctx, exposed.data()) == dlss::kFfxOk && g_made.size() == 1);
  CHK(g_evaluated.back().params.res.at("ExposureTexture") == &g_host[3]);

  // Another output size: a feature of its own; the old one released once the
  // lists that evaluated it have run.
  Desc bigger = dispatch_desc({1920, 1080}, {3840, 2160});
  const int releases = g_releases;
  CHK(dlss::dispatch(&ctx, bigger.data()) == dlss::kFfxOk);
  REQUIRE(g_made.size() == 2);
  CHK(g_made[1].params.u32s.at("Width") == 1920 && g_made[1].params.i32s.at("PerfQualityValue") == 0);
  CHK(g_releases == releases);
  g_held.clear();
  CHK(g_releases == releases + 1);

  // A feature that cannot be made: not asked again while the title asks the
  // same.
  g_create_result = 0xBAD0'000D;
  Desc refused = dispatch_desc({1280, 720}, {1920, 1080});
  const int creates = g_creates;
  CHK(dlss::dispatch(&ctx, refused.data()) == dlss::kFfxError);
  CHK(dlss::dispatch(&ctx, refused.data()) == dlss::kFfxError);
  CHK(g_creates == creates + 1);
  CHK(g_zones.back() == dlss::kAfterUpscaler);
  g_create_result = kNgxOk;
  // A failed evaluation: counted, not held back from the list's hold.
  g_evaluate_result = 0xBAD0'0005;
  CHK(dlss::dispatch(&ctx, bigger.data()) == dlss::kFfxError);
  g_evaluate_result = kNgxOk;
  CHK(dlss::dispatch(&ctx, bigger.data()) == dlss::kFfxOk && g_evaluated.back().params.i32s.at("Reset") == 1);

  const auto after = dlss::detail::counts();
  CHK(after.created - before.created == 3);  // the 1440p, the 2160p and the remade 2160p
  CHK(after.failed - before.failed == 2);
  CHK(after.skipped - before.skipped == 2);
  CHK(after.evaluated - before.evaluated == 7);
  CHK(after.resets - before.resets == 6);

  g_held.clear();
  CHK(dlss::destroy_context(&ctx, nullptr) == dlss::kFfxOk && ctx == nullptr);
  CHK(dlss::destroy_context(&ctx, nullptr) == dlss::kFfxParameter);
  CHK(g_maps == 0);
  CHK(dlss::detail::counts().released - before.released == 3);
  set_ngx(false);
}

TEST(gpu_dlss_jitter_is_negated_where_asked_and_no_ngx_evaluates_nothing) {
  start();
  set_ngx(true, true);
  void* ctx = nullptr;
  Desc made = create_desc(0, {1280, 720}, {2560, 1440});
  REQUIRE(dlss::create_context(&ctx, made.data(), nullptr) == dlss::kFfxOk);
  Desc d = dispatch_desc({1280, 720}, {2560, 1440});
  CHK(dlss::dispatch(&ctx, d.data()) == dlss::kFfxOk);
  REQUIRE(!g_made.empty());
  CHK(g_made.back().params.i32s.at("DLSS.Feature.Create.Flags") == 0x42);  // low-res vectors, auto exposure
  CHK(g_made.back().params.i32s.at("PerfQualityValue") == 0);
  CHK(g_evaluated.back().params.f32s.at("Jitter.Offset.X") == -0.25f);
  CHK(g_evaluated.back().params.f32s.at("Jitter.Offset.Y") == 0.25f);
  CHK(g_sharpened.back().second == false);
  g_held.clear();
  CHK(dlss::destroy_context(&ctx, nullptr) == dlss::kFfxOk);
  CHK(g_maps == 0);
  // With NGX gone, a DLSS context's dispatch is an error.
  set_ngx(false);
  REQUIRE(dlss::create_context(&ctx, made.data(), nullptr) == dlss::kFfxOk);
  const usize evaluated = g_evaluated.size();
  CHK(dlss::dispatch(&ctx, d.data()) == dlss::kFfxError && g_evaluated.size() == evaluated);
  CHK(dlss::destroy_context(&ctx, nullptr) == dlss::kFfxOk);
}

TEST(gpu_dlss_an_fsr_context_is_the_runtimes) {
  start();
  g_fsr = true;
  void* ctx = nullptr;
  Desc made = create_desc(0x21, {1280, 720}, {2560, 1440});
  REQUIRE(dlss::create_context(&ctx, made.data(), nullptr) == dlss::kFfxOk);
  CHK(g_fsr_created == std::vector<u8>{0});
  // Queries: the runtime's where it answers, else answered here.
  const auto before = dlss::detail::queries();
  i32 phases = 0;
  Desc q;
  q.put(0, u64{0x0001'0004}).put(0x10, u32{1280}).put(0x14, u32{2560}).put(0x18, &phases);
  g_fsr_query = true;
  CHK(dlss::query(&ctx, q.data()) == 0 && phases == 0);
  g_fsr_query = false;
  CHK(dlss::query(&ctx, q.data()) == dlss::kFfxOk && phases == 32);
  CHK(dlss::detail::queries()[0] - before[0] == 2);
  // The dispatch: the runtime's, with the context's flags.
  Desc d = dispatch_desc({1280, 720}, {2560, 1440});
  CHK(dlss::dispatch(&ctx, d.data()) == 0);
  REQUIRE(g_fsr_dispatched.size() == 1);
  CHK(std::get<1>(g_fsr_dispatched[0]) == 0x21 && std::get<2>(g_fsr_dispatched[0]) == &g_title_list);
  CHK(*static_cast<const int*>(std::get<0>(g_fsr_dispatched[0])) == 0);
  CHK(g_evaluated.empty());
  CHK(dlss::destroy_context(&ctx, nullptr) == dlss::kFfxOk);
  // DittoSR asked: its library.
  g_ditto = true;
  dlss::ask_upscaler(dlss::kDitto);
  dlss::resetting();
  REQUIRE(dlss::create_context(&ctx, made.data(), nullptr) == dlss::kFfxOk);
  CHK(g_fsr_created == std::vector<u8>{0, 1});
  CHK(dlss::destroy_context(&ctx, nullptr) == dlss::kFfxOk);
  // With no FSR runtime to make it, the context is still FSR's, and errs.
  dlss::DlssHooks bare;
  bare.fsr_ready = [](u8) { return true; };
  dlss::set_dlss_hooks(bare);
  CHK(dlss::create_context(&ctx, made.data(), nullptr) == dlss::kFfxError);
  REQUIRE(ctx != nullptr);
  CHK(dlss::dispatch(&ctx, d.data()) == dlss::kFfxError);
  CHK(dlss::destroy_context(&ctx, nullptr) == dlss::kFfxOk);
  dlss::detail::reset_for_test();
}
