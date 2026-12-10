// slfg.rs part 1: the Rust's tests (LARP_FG_BACKEND's names, the plugin folders slInit is given, the card checked and
// the card the device was made on), the Streamline result names, the frame index, and one run on stand-in Streamline
// exports: init (folder, load, slInit, support), device_made (the device handed over, the queue made through the
// proxy), swap_chain_factory, swap_chain_made and Reflex; the calls table put back and the process state forgotten.
// shader_replace.h first: windows.h (through host_device.h) defines `interface`, a name it uses.
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/slfg.h"

#include <map>
#include <string>
#include <vector>

#include "check.h"

using namespace larp;
namespace sl = larp::gpu::slfg;
namespace abi = larp::gpu::slfg::abi;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_seen;
std::map<void*, int> g_refs;
usize g_next = 0x100;
i32 g_reflex_said = 0;

void* made() {
  void* p = reinterpret_cast<void*>((g_next++) << 4);
  g_refs[p] = 1;
  return p;
}

i32 t_init(const abi::Preferences* p, u64 sdk) {
  g_seen.push_back("init " + std::to_string(p->num_paths_to_plugins) + " " + std::to_string(p->num_features_to_load) +
                   (sdk == abi::kSdkVersion ? " sdk" : " ?"));
  p->log_message_callback(abi::kLogWarn, "plugin 'sl.nis' since it is was not requested by the host");
  p->log_message_callback(abi::kLogError, "real trouble  \n");
  return 0;
}
i32 t_supported(u32 feature, const abi::AdapterInfo* info) {
  const auto* luid = reinterpret_cast<const sl::Luid*>(info->device_luid);
  g_seen.push_back("supported " + std::to_string(feature) + " " + std::to_string(luid->low_part));
  return 0;
}
i32 t_requirements(u32, abi::FeatureRequirements* r) {
  r->os_version_detected = abi::Version{10, 0, 22631};
  r->flags = abi::kRequiresHardwareScheduling;
  return 0;
}
i32 t_version(u32, abi::FeatureVersion* v) {
  v->version_sl = abi::Version{2, 7, 0};
  return 0;
}
i32 t_upgrade(void** raw) {
  g_seen.push_back("upgrade");
  *raw = made();
  return 0;
}
i32 t_native(void*, void** native) {
  *native = made();
  return 0;
}
i32 t_set_options(const abi::ReflexOptions* o) {
  g_reflex_said = static_cast<i32>(o->mode) + 40;
  return 0;
}
i32 t_sleep(const abi::FrameToken* token) { return static_cast<i32>(reinterpret_cast<usize>(token)); }
i32 t_marker(u32 kind, const abi::FrameToken*) { return static_cast<i32>(kind) + 100; }
i32 t_never() { return 0; }
i32 t_function(u32, const char* name, void** out) {
  const std::string n = name;
  *out = n == "slReflexSetOptions" ? reinterpret_cast<void*>(&t_set_options)
         : n == "slReflexSleep"    ? reinterpret_cast<void*>(&t_sleep)
         : n == "slPCLSetMarker"   ? reinterpret_cast<void*>(&t_marker)
                                   : reinterpret_cast<void*>(&t_never);
  return 0;
}
i32 t_token(abi::FrameToken** token, const u32* index) {
  *token = reinterpret_cast<abi::FrameToken*>(static_cast<usize>(*index) * 2);
  return 0;
}
i32 t_set_device(void*) {
  g_seen.push_back("device");
  return 0;
}

sl::SlfgCalls stand_ins() {
  sl::SlfgCalls c;
  c.env = [](std::string_view name) -> std::optional<std::string> {
    if (name == "LARP_FG_BACKEND") return std::string(" SL ");
    if (name == "LARP_STREAMLINE_DIR") return std::string("C:\\sl");
    if (name == "LARP_STREAMLINE_VERIFY") return std::string("0");
    if (name == "LARP_SL_BUFFERS") return std::string("3");
    return std::nullopt;
  };
  c.is_file = [](const std::string&) { return true; };
  c.is_dir = [](const std::string&) { return false; };
  c.load_library = [](const std::u16string& file) -> std::expected<void*, std::string> {
    g_seen.push_back(std::u16string_view(file).starts_with(u"C:\\sl\\sl.interposer.dll") ? "load" : "load ?");
    return reinterpret_cast<void*>(0x5000);
  };
  c.get_proc = [](void*, const char* name) -> void* {
    const std::string n = name;
    if (n == "slInit") return reinterpret_cast<void*>(&t_init);
    if (n == "slIsFeatureSupported") return reinterpret_cast<void*>(&t_supported);
    if (n == "slGetFeatureRequirements") return reinterpret_cast<void*>(&t_requirements);
    if (n == "slGetFeatureVersion") return reinterpret_cast<void*>(&t_version);
    if (n == "slUpgradeInterface") return reinterpret_cast<void*>(&t_upgrade);
    if (n == "slGetNativeInterface") return reinterpret_cast<void*>(&t_native);
    if (n == "slGetFeatureFunction") return reinterpret_cast<void*>(&t_function);
    if (n == "slGetNewFrameToken") return reinterpret_cast<void*>(&t_token);
    if (n == "slSetD3DDevice") return reinterpret_cast<void*>(&t_set_device);
    return reinterpret_cast<void*>(&t_never);
  };
  c.free_library = [](void*) { g_seen.push_back("free"); };
  c.adapters_by_preference = []() -> std::optional<std::vector<std::optional<sl::AdapterDesc>>> {
    std::vector<std::optional<sl::AdapterDesc>> v;
    v.push_back(sl::AdapterDesc{u"soft", sl::kAdapterFlagSoftware, sl::Luid{9, 0}});
    v.push_back(sl::AdapterDesc{u"card", 0, sl::Luid{7, 0}});
    return v;
  };
  c.adapter_luid = [](ID3D12Device*) { return sl::Luid{7, 0}; };
  c.create_queue = [](void*) -> std::expected<void*, sl::WinError> { return made(); };
  c.add_ref = [](void* o) { ++g_refs[o]; };
  c.release = [](void* o) { --g_refs[o]; };
  c.log = [](int level, std::string_view target, const std::string& text) {
    g_seen.push_back(std::to_string(level) + (target.empty() ? "" : " " + std::string(target)) + " " + text);
  };
  return c;
}

bool contains(const std::string& text) {
  for (const std::string& s : g_seen) {
    if (s.find(text) != std::string::npos) return true;
  }
  return false;
}

}  // namespace

TEST(slfg_backend_variable_asks_streamline_only_by_its_names) {
  const auto asks = [](std::string_view v) { return sl::asks_streamline(v); };
  CK(asks("streamline"));
  CK(asks("sl"));
  CK(asks("SL"));
  CK(asks(" Streamline\r"));
  CK(!sl::asks_streamline(std::nullopt));
  for (const std::string_view v : {"ngx", "NGX", "", "streamlin", "1"}) CK(!asks(v));
}

TEST(slfg_plugin_search_paths_include_a_distinct_dlss_folder_second_and_once) {
  const sl::SlfgCalls before = sl::slfg_calls();
  sl::set_slfg_calls(sl::SlfgCalls{});
  const std::string streamline = "C:\\Larp\\bin\\streamline";
  const std::string dlss = "C:\\Larp\\bin\\dlss";
  const auto paths = sl::detail::plugin_search_paths(streamline, dlss);
  CK(paths.size() == 2);
  CK(sl::detail::same_path(paths[0], streamline));
  CK(sl::detail::same_path(paths[1], dlss));
  CK(sl::detail::plugin_search_paths(streamline, std::string("c:/larp/bin/streamline/")).size() == 1);
  CK(sl::detail::plugin_search_paths(streamline, std::nullopt).size() == 1);
  sl::set_slfg_calls(before);
}

TEST(slfg_streamline_stays_out_when_the_device_is_on_another_card) {
  CK(!sl::detail::another_card(sl::Luid{1, 0}, sl::Luid{1, 0}));
  CK(!sl::detail::another_card(std::nullopt, sl::Luid{1, 0}));
  const auto why = sl::detail::another_card(sl::Luid{2, 0}, sl::Luid{1, 0});
  CK(why && why->find("different card") != std::string::npos);
}

TEST(slfg_the_first_hardware_card_of_the_order_is_checked) {
  const auto card = [](u32 low, bool software) {
    return std::optional(sl::AdapterDesc{u"", software ? sl::kAdapterFlagSoftware : 0, sl::Luid{low, 0}});
  };
  CK(sl::detail::first_tried({card(9, true), card(1, false), card(2, false)}) == 1);
  CK(sl::detail::first_tried({card(9, true), std::nullopt}) == 1);
  CK(!sl::detail::first_tried({card(9, true)}));
  CK(!sl::detail::first_tried({}));
}

TEST(slfg_result_names_and_frame_index) {
  CK(abi::result_name(0) == "ok");
  CK(abi::result_name(32) == "feature not supported");
  CK(abi::result_name(39) == "warning: out of VRAM");
  CK(abi::result_name(26) == "missing constants");
  CK(abi::result_name(-1) == "unknown result");
  CK(abi::result_name(40) == "unknown result");
  CK(sl::detail::index(0) == 1);
  CK(sl::detail::index(0x1'0000'0000ull) == 1);
  CK(sl::detail::index(5) == 5);
}

TEST(slfg_loads_streamline_and_hands_the_device_over) {
  const sl::SlfgCalls before = sl::slfg_calls();
  sl::detail::reset_for_tests();
  sl::set_slfg_calls(stand_ins());
  g_seen.clear();
  CK(sl::backend_streamline());
  CK(sl::buffers() == 3);
  CK(sl::dir() == std::optional<std::string>("C:\\sl"));
  sl::init();
  CK(contains("load"));
  CK(contains("init 1 3 sdk"));
  CK(contains("supported 1000 7"));
  CK(contains("supported 3 7"));
  CK(contains("3 streamline real trouble"));
  CK(!contains("not requested"));
  CK(contains("Streamline loaded (manual hooking, no downloads) library=C:\\sl\\sl.interposer.dll adapter=card "
              "framegen=true reflex=true"));
  CK(!sl::ready() && !sl::live());
  void* device = made();
  void* queue = sl::device_made(static_cast<ID3D12Device*>(device));
  CK(queue != nullptr);
  CK(contains("device"));
  CK(sl::ready() && sl::reflex_ready() && !sl::live());
  void* factory = made();
  const auto proxies = sl::swap_chain_factory(factory);
  CK(proxies && proxies->first != factory && g_refs[proxies->second] == 2);
  sl::swap_chain_made(true, nullptr);
  CK(sl::live());
  CK(contains("buffers=3"));
  CK(sl::reflex_set(1) == 0 && g_reflex_said == 41);
  CK(sl::reflex_sleep(0x1'0000'0007ull) == 14);
  CK(sl::pcl_marker(3, 5) == 105);
  sl::swap_chain_made(false, nullptr);
  CK(!sl::live() && !sl::ready());
  sl::detail::reset_for_tests();
  CK(!sl::reflex_ready() && sl::reflex_set(1) == -1);
  sl::set_slfg_calls(before);
}
