// Frame generation through Streamline (slfg.rs): the Rust's tests (the
// backend's names, the plugin folders, the card checked), and the present's
// flow over fake Streamline functions: constants and tags of the frame's
// inputs, frame generation switched on within what DLSS-G gives and stepped
// down when refused, null tags without inputs, off without a Reflex frame
// number or at a resize; Reflex passed through.
#include <windows.h>

#include <vector>

#include "check.h"
#include "larp/gpu/mfg.h"
#include "larp/gpu/slfg.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace sf = larp::gpu::slfg;
namespace sl = larp::gpu::slfg::abi;
namespace fs = std::filesystem;

TEST(gpu_slfg_backend_variable_asks_streamline_only_by_its_names) {
  const auto asks = [](std::string_view v) { return sf::detail::asks_streamline(v); };
  CHK(asks("streamline") && asks("sl") && asks("SL") && asks(" Streamline\r"));
  CHK(!sf::detail::asks_streamline(std::nullopt));
  for (const std::string_view v : {"ngx", "NGX", "", "streamlin", "1"}) CHK(!asks(v));
}

TEST(gpu_slfg_plugin_search_paths_includes_distinct_dlss_folder_second) {
  const fs::path streamline = LR"(C:\Larp\bin\streamline)";
  const fs::path dlss = LR"(C:\Larp\bin\dlss)";
  const auto paths = sf::detail::plugin_search_paths(streamline, &dlss);
  REQUIRE(paths.size() == 2);
  CHK(sf::detail::same_path(paths[0], streamline) && sf::detail::same_path(paths[1], dlss));
}

TEST(gpu_slfg_plugin_search_paths_deduplicates_same_folder_and_omits_none) {
  const fs::path streamline = LR"(C:\Larp\bin\streamline)";
  const fs::path variant = L"c:/larp/bin/streamline/";
  CHK(sf::detail::plugin_search_paths(streamline, &variant).size() == 1);
  CHK(sf::detail::plugin_search_paths(streamline, nullptr).size() == 1);
}

namespace {
LUID luid(DWORD low) { return LUID{low, 0}; }
DXGI_ADAPTER_DESC1 card(DWORD low, bool software) {
  DXGI_ADAPTER_DESC1 d{};
  d.AdapterLuid = luid(low);
  d.Flags = software ? DXGI_ADAPTER_FLAG_SOFTWARE : 0;
  return d;
}
}  // namespace

// #617: checked on the integrated GPU, device made on the dedicated one.
TEST(gpu_slfg_streamline_stays_out_when_the_device_is_on_another_card) {
  CHK(!sf::detail::another_card(luid(1), luid(1)));
  CHK(!sf::detail::another_card(std::nullopt, luid(1)));
  const auto why = sf::detail::another_card(luid(2), luid(1));
  CHK(why && why->find("different card") != std::string::npos);
}

TEST(gpu_slfg_the_first_hardware_card_of_the_order_is_checked) {
  const std::vector<std::optional<DXGI_ADAPTER_DESC1>> order{card(9, true), card(1, false), card(2, false)};
  CHK(sf::detail::first_tried(order) == 1u);
  // A card without a description is tried, as create_host_device does.
  const std::vector<std::optional<DXGI_ADAPTER_DESC1>> undescribed{card(9, true), std::nullopt};
  CHK(sf::detail::first_tried(undescribed) == 1u);
  const std::vector<std::optional<DXGI_ADAPTER_DESC1>> software{card(9, true)};
  CHK(!sf::detail::first_tried(software) && !sf::detail::first_tried({}));
}

TEST(gpu_slfg_back_buffers_and_frame_numbers) {
  CHK(sf::detail::buffers_from(std::nullopt) == 4 && sf::detail::buffers_from("6") == 6);
  CHK(sf::detail::buffers_from(" 2 ") == 2 && sf::detail::buffers_from("8") == 8);
  CHK(sf::detail::buffers_from("1") == 4 && sf::detail::buffers_from("9") == 4 && sf::detail::buffers_from("x") == 4);
  CHK(sf::detail::index(0) == 1 && sf::detail::index(7) == 7 && sf::detail::index(0x1'0000'0000) == 1);
  CHK(sf::detail::index(0x1'0000'0005) == 5);
}

namespace {

int g_token_storage = 0;
std::vector<u32> g_token_indices;
std::vector<u8> g_constants_reset;
struct TagCall {
  u32 count;
  std::array<void*, 2> natives;
  std::array<u32, 2> kinds;
  std::array<sl::Extent, 2> extents;
};
std::vector<TagCall> g_tags;
struct OptionsCall {
  u32 mode, frames, back_buffers, width;
};
std::vector<OptionsCall> g_options;
i32 g_refuse_over = 99;  // set_options refuses more frames than this
u32 g_max = 5, g_presented = 1, g_status = 0;
u32 g_asked = 0;
bool g_inputs = true;
std::array<u32, 2> g_render{1280, 720};
std::vector<u32> g_reflex;

i32 token(sl::FrameToken** out, const u32* index) {
  g_token_indices.push_back(*index);
  *out = &g_token_storage;
  return 0;
}
i32 constants(const sl::Constants* c, const sl::FrameToken*, const sl::ViewportHandle* v) {
  g_constants_reset.push_back(c->reset);
  return v->value == 0 ? 0 : 1;
}
i32 tag(const sl::FrameToken*, const sl::ViewportHandle*, const sl::ResourceTag* tags, u32 n, void*) {
  TagCall call{n, {}, {}, {}};
  for (u32 i = 0; i < n && i < 2; ++i) {
    call.natives[i] = tags[i].resource != nullptr ? tags[i].resource->native : nullptr;
    call.kinds[i] = tags[i].kind;
    call.extents[i] = tags[i].extent;
  }
  g_tags.push_back(call);
  return 0;
}
i32 set_options(const sl::ViewportHandle*, const sl::DlssgOptions* o) {
  g_options.push_back({o->mode, o->num_frames_to_generate, o->num_back_buffers, o->color_width});
  return o->mode == sl::kDlssgOn && static_cast<i32>(o->num_frames_to_generate) > g_refuse_over ? 32 : 0;
}
i32 get_state(const sl::ViewportHandle*, sl::DlssgState* s, const sl::DlssgOptions*) {
  s->num_frames_to_generate_max = g_max;
  s->num_frames_actually_presented = g_presented;
  s->status = g_status;
  return 0;
}
i32 reflex_options(const sl::ReflexOptions* o) {
  g_reflex.push_back(o->mode);
  return 0;
}
i32 reflex_sleep(const sl::FrameToken* t) { return t == &g_token_storage ? 0 : 1; }
i32 marker(u32 kind, const sl::FrameToken*) {
  g_reflex.push_back(100 + kind);
  return 0;
}

void fresh() {
  sf::detail::Api api;
  api.set_tag_for_frame = tag;
  api.set_constants = constants;
  api.get_new_frame_token = token;
  api.dlssg_set_options = set_options;
  api.dlssg_get_state = get_state;
  api.reflex_set_options = reflex_options;
  api.reflex_sleep = reflex_sleep;
  api.pcl_set_marker = marker;
  sf::detail::install_for_test(api);
  g_token_indices.clear();
  g_constants_reset.clear();
  g_tags.clear();
  g_options.clear();
  g_reflex.clear();
  g_refuse_over = 99;
  g_max = 5;
  g_presented = 1;
  g_status = 0;
  g_asked = 0;
  g_inputs = true;
  g_render = {1280, 720};
  sf::SlfgHooks h;
  h.asked_count = [] { return g_asked; };
  h.for_streamline = [](bool) -> std::optional<sf::Inputs> {
    if (!g_inputs) return std::nullopt;
    sf::Inputs in;
    in.depth = reinterpret_cast<ID3D12Resource*>(0xD0);
    in.vectors = reinterpret_cast<ID3D12Resource*>(0xE0);
    in.render = g_render;
    in.vectors_size = g_render;
    in.keep = std::make_shared<int>(0);
    return in;
  };
  sf::set_slfg_hooks(h);
}

}  // namespace

TEST(gpu_slfg_a_present_tags_the_inputs_and_switches_frame_generation_on) {
  fresh();
  const std::array<u32, 2> back{2560, 1440};
  // Not asked for: tagged, nothing switched.
  sf::before_present(10, back);
  REQUIRE(g_tags.size() == 1);
  CHK(g_tags[0].count == 2 && g_tags[0].natives[0] == reinterpret_cast<void*>(0xD0));
  CHK(g_tags[0].kinds == std::array<u32, 2>{sl::kBufferDepth, sl::kBufferMotionVectors});
  CHK(g_tags[0].extents[0] == sl::Extent::sized({1280, 720}) && g_token_indices == std::vector<u32>{10});
  CHK(g_options.empty() && g_constants_reset == std::vector<u8>{sl::kTrue});
  // Asked for 2 more frames: switched on within what the card gives.
  g_asked = 2;
  sf::before_present(11, back);
  const u32 most = std::clamp(gpu::mfg::effective_max_generated(5), 1u, 5u);
  REQUIRE(g_options.size() == 1);
  CHK(g_options[0].mode == sl::kDlssgOn && g_options[0].frames == std::min(2u, most));
  CHK(g_options[0].back_buffers == sf::buffers() && g_options[0].width == 2560);
  // The sizes were not seen while on before: the history is reset once.
  CHK(g_constants_reset.back() == sl::kTrue);
  sf::before_present(12, back);
  CHK(g_constants_reset.back() == sl::kFalse && g_options.size() == 1);
  // A render size change resets the history again.
  g_render = {1920, 1080};
  sf::before_present(13, back);
  CHK(g_constants_reset.back() == sl::kTrue);
  // What DLSS-G showed.
  g_presented = 3;
  sf::after_present();
  CHK(sf::shown_per_frame() == 3);
  const auto said = sf::status();
  (void)said;  // backend_streamline() reads the environment: not asserted.
  // Without inputs while on: the previous tags are nulled, generation off.
  g_inputs = false;
  sf::before_present(14, back);
  CHK(g_tags.back().natives[0] == nullptr && g_tags.back().extents[0] == sl::Extent::sized(back));
  CHK(g_options.back().mode == sl::kDlssgOff && sf::shown_per_frame() == 1);
  sf::detail::reset_for_test();
}

TEST(gpu_slfg_frame_generation_goes_off_without_a_reflex_frame_and_at_a_resize) {
  fresh();
  g_asked = 1;
  sf::before_present(5, {1920, 1080});
  REQUIRE(!g_options.empty());
  CHK(g_options.back().mode == sl::kDlssgOn && g_options.back().frames == 1);
  // A present without a Reflex frame number: off, no token asked.
  const usize tokens = g_token_indices.size();
  sf::before_present(0, {1920, 1080});
  CHK(g_options.back().mode == sl::kDlssgOff && g_token_indices.size() == tokens);
  // On again, then a resize turns it off.
  sf::before_present(6, {1920, 1080});
  CHK(g_options.back().mode == sl::kDlssgOn);
  const usize before = g_options.size();
  sf::resizing();
  CHK(g_options.size() == before + 1 && g_options.back().mode == sl::kDlssgOff);
  sf::resizing();  // already off
  CHK(g_options.size() == before + 1);
  // Not live: nothing.
  sf::detail::reset_for_test();
  sf::before_present(7, {1920, 1080});
  CHK(g_options.size() == before + 1 && sf::shown_per_frame() == 1);
}

TEST(gpu_slfg_a_refused_count_steps_down_to_one_generated_frame) {
  fresh();
  const u32 most = std::clamp(gpu::mfg::effective_max_generated(5), 1u, 5u);
  if (most < 3) {
    sf::detail::reset_for_test();
    return;  // this card's unlocker state gives fewer: nothing to step down from
  }
  g_asked = 3;
  g_refuse_over = 1;
  sf::before_present(20, {1920, 1080});
  // Asked 3, refused, then 1.
  REQUIRE(g_options.size() == 2);
  CHK(g_options[0].frames == 3 && g_options[1].frames == 1 && g_options[1].mode == sl::kDlssgOn);
  // Stepped down: the next present asks nothing more.
  sf::before_present(21, {1920, 1080});
  CHK(g_options.size() == 2);
  sf::detail::reset_for_test();
}

TEST(gpu_slfg_reflex_goes_through_streamline) {
  sf::detail::reset_for_test();
  CHK(sf::reflex_set(1) == -1 && sf::reflex_sleep(3) == -1 && sf::pcl_marker(3, 0) == -1);
  fresh();
  CHK(sf::reflex_ready() && sf::live() && sf::ready());
  CHK(sf::reflex_set(2) == 0 && sf::reflex_sleep(0) == 0 && sf::pcl_marker(9, sl::kPresentEnd) == 0);
  CHK(g_reflex == std::vector<u32>{2, 100 + sl::kPresentEnd} && g_token_indices == std::vector<u32>{1, 9});
  sf::detail::reset_for_test();
}
