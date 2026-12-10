// host.rs's pure helpers (gpu/host_pure.h): host.rs's tests of the RAM floor,
// the shader-capability and ray-query verdicts and texts, the adapter's
// identity, the merge of released ranges, Blackwell's description and the
// oversized frame generation warning.
#include <cmath>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_pure.h"

using namespace larp;
namespace ho = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {
bool has(std::string_view s, std::string_view part) { return s.find(part) != std::string_view::npos; }
bool close(f64 a, f64 b) { return std::fabs(a - b) < 1e-9; }
using RS = ho::RequiredShaderCaps;
using Range = std::pair<usize, usize>;
}  // namespace

TEST(gpu_host_pure_the_ram_floor_is_a_megabyte_count_with_a_sane_default) {
  CK(ho::host_ram_floor_from(std::nullopt) == 768);
  CK(ho::host_ram_floor_from("512") == 512);
  CK(ho::host_ram_floor_from(" 0 ") == 0);
  CK(ho::host_ram_floor_from("soon") == 768);
}

TEST(gpu_host_pure_the_measured_death_state_is_not_room) {
  CK(!ho::host_ram_ok_for(u64{147} << 20, 768));
  CK(ho::host_ram_ok_for(u64{768} << 20, 768));
  CK(!ho::host_ram_ok_for((u64{768} << 20) - (u64{1} << 20), 768));
}

TEST(gpu_host_pure_unknown_ram_and_a_zero_floor_count_as_room) {
  CK(ho::host_ram_ok_for(std::nullopt, 768));
  CK(ho::host_ram_ok_for(u64{0}, 0));
  CK(ho::host_ram_ok_for(std::nullopt, 0));
}

TEST(gpu_host_pure_required_shader_caps_covers_all_probe_combinations) {
  CK(ho::required_shader_caps(true, true) == RS{});
  CK(ho::required_shader_caps(false, true) == RS{RS::Refused, true, false});
  CK(ho::required_shader_caps(true, false) == RS{RS::Refused, false, true});
  CK(ho::required_shader_caps(false, false) == RS{RS::Refused, true, true});
  CK(ho::required_shader_caps(false, std::nullopt) == RS{RS::Refused, true, false});
  CK(ho::required_shader_caps(std::nullopt, false) == RS{RS::Refused, false, true});
  CK(ho::required_shader_caps(std::nullopt, true) == RS{RS::Unknown, true, false});
  CK(ho::required_shader_caps(true, std::nullopt) == RS{RS::Unknown, false, true});
  CK(ho::required_shader_caps(std::nullopt, std::nullopt) == RS{RS::Unknown, true, true});
}

TEST(gpu_host_pure_shader_caps_refusal_names_missing_caps_and_cards) {
  for (const bool wine : {false, true}) {
    const auto bary_only = ho::shader_caps_refusal(true, false, wine);
    CK(has(bary_only, "SV_Barycentrics") && !has(bary_only, "mesh shaders"));
    const auto mesh_only = ho::shader_caps_refusal(false, true, wine);
    CK(has(mesh_only, "mesh shaders (SM 6.6)") && !has(mesh_only, "SV_Barycentrics"));
    const auto both = ho::shader_caps_refusal(true, true, wine);
    CK(has(both, "SV_Barycentrics") && has(both, "mesh shaders (SM 6.6)"));
    for (const auto* msg : {&bary_only, &mesh_only, &both}) {
      for (const std::string_view part :
           {std::string_view("E_INVALIDARG"), std::string_view("This is a missing GPU capability, not a lost device."),
            std::string_view("not a lost device"), ho::SUPPORTED_GPUS, std::string_view("GTX 10-series"),
            std::string_view("RX 5000"), std::string_view("RDNA 1"), std::string_view("Vega"),
            std::string_view("integrated GPUs")}) {
        CK(has(*msg, part));
      }
      CK(!has(*msg, "LARP_ALLOW_NO_RT"));
      CK(!has(*msg, "nodxr"));
      std::string lower = *msg;
      for (char& ch : lower) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
      }
      CK(!has(lower, "dxr"));
      if (wine) {
        CK(has(*msg, "vkd3d") && has(*msg, "Vulkan"));
      } else {
        CK(!has(*msg, "vkd3d"));
      }
    }
  }
}

TEST(gpu_host_pure_only_a_device_without_ray_tracing_is_refused) {
  CK(ho::ray_queries(0, false) == ho::RayQueries::Refused);
  CK(ho::ray_queries(0, true) == ho::RayQueries::AllowedWithout);
  for (const bool allow : {false, true}) {
    CK(ho::ray_queries(10, allow) == ho::RayQueries::Partial);
    CK(ho::ray_queries(11, allow) == ho::RayQueries::Supported);
    CK(ho::ray_queries(12, allow) == ho::RayQueries::Supported);
    CK(ho::ray_queries(std::nullopt, allow) == ho::RayQueries::Unknown);
  }
}

TEST(gpu_host_pure_the_refusal_names_the_tier_the_cards_and_the_way_round) {
  const auto native = ho::ray_queries_refusal(0, false);
  for (const std::string_view part : {std::string_view("DXR tier 0.0"), std::string_view("tier 1.1"),
                                      std::string_view("RX 5000"), std::string_view("LARP_ALLOW_NO_RT=1"),
                                      std::string_view("not a lost device"), ho::SUPPORTED_GPUS}) {
    CK(has(native, part));
  }
  CK(!has(native, "vkd3d"));
  CK(has(ho::ray_queries_refusal(0, true), "nodxr"));
  CK(has(ho::ray_queries_partial(true), "nodxr") && !has(ho::ray_queries_partial(false), "nodxr"));
}

TEST(gpu_host_pure_tiers_are_written_as_their_version) {
  CK(ho::tier_text(11) == "1.1");
  CK(ho::tier_text(10) == "1.0");
  CK(ho::tier_text(0) == "0.0");
}

TEST(gpu_host_pure_windows_pipeline_identity_uses_device_instance_across_luid_changes) {
  // The LUID is not part of the identity (AdapterDesc does not carry it): an
  // adapter after a restart is the same adapter.
  ho::AdapterDesc desc;
  desc.vendor = 1;
  desc.device = 2;
  const std::vector<u16> a_name = {65, 0}, lower = {97, 0}, other = {66, 0};
  const auto a = ho::adapter_identity(desc, a_name, 1, false);
  const auto restarted = ho::adapter_identity(desc, a_name, 1, false);
  const auto recased = ho::adapter_identity(desc, lower, 1, false);
  const auto other_adapter = ho::adapter_identity(desc, other, 1, false);
  REQUIRE(a && restarted && recased && other_adapter);
  CK(a->adapter == restarted->adapter);
  CK(a->adapter == recased->adapter);
  CK(a->adapter != other_adapter->adapter);
  const std::vector<u16> zero = {0}, unterminated = {65};
  CK(!ho::adapter_identity(desc, zero, 1, false));
  CK(!ho::adapter_identity(desc, unterminated, 1, false));
  CK(!ho::adapter_identity(desc, a_name, 0, false));
}

TEST(gpu_host_pure_headless_adapters_are_named_by_their_description) {
  ho::AdapterDesc desc;
  desc.vendor = 0x10de;
  desc.device = 0x1f0b;
  desc.description[0] = 78;
  desc.description[1] = 86;
  desc.description[2] = 73;
  desc.description[3] = 0;
  const auto [fallback, used] = ho::adapter_identity_name(desc, std::nullopt);
  const std::vector<u16> expected = {'d', 'e', 's', 'c', ':', 'N', 'V', 'I', 0};
  CK(used);
  CK(fallback == expected);
  const std::vector<u16> empty = {0, 0}, unterminated = {65}, path = {65, 0};
  const auto [empty_path, used2] = ho::adapter_identity_name(desc, std::span<const u16>(empty));
  CK(used2 && empty_path == fallback);
  const auto [unterminated_path, used3] = ho::adapter_identity_name(desc, std::span<const u16>(unterminated));
  CK(used3 && unterminated_path == fallback);
  const auto [display_name, used4] = ho::adapter_identity_name(desc, std::span<const u16>(path));
  CK(!used4 && display_name == path);

  const auto identity = ho::adapter_identity(desc, fallback, 1, false);
  const auto [restarted_name, r_used] = ho::adapter_identity_name(desc, std::nullopt);
  (void)r_used;
  const auto restarted = ho::adapter_identity(desc, restarted_name, 1, false);
  REQUIRE(identity && restarted);
  CK(identity->adapter == restarted->adapter);
  desc.description[0] = 110;
  const auto [recased_name, c_used] = ho::adapter_identity_name(desc, std::nullopt);
  (void)c_used;
  const auto recased = ho::adapter_identity(desc, recased_name, 1, false);
  REQUIRE(recased.has_value());
  CK(identity->adapter == recased->adapter);
  ho::AdapterDesc other = desc;
  other.vendor = 0x10de;
  other.device = 0x1f02;
  const auto [other_name, o_used] = ho::adapter_identity_name(other, std::nullopt);
  (void)o_used;
  const auto other_identity = ho::adapter_identity(other, other_name, 1, false);
  REQUIRE(other_identity.has_value());
  CK(identity->adapter != other_identity->adapter);
}

TEST(gpu_host_pure_duplicate_ranges_keep_the_borrowed_slice) {
  const std::vector<Range> back = {{4, 8}, {12, 16}};
  const std::vector<Range> closed = {{4, 8}, {12, 16}};
  ho::ReleaseRanges merged(back);
  std::vector<Range> duplicates;
  ho::merge_release_ranges(merged, closed, [&](Range r) { duplicates.push_back(r); });
  CK(!merged.is_owned());
  CK(std::vector<Range>(merged.view().begin(), merged.view().end()) == back);
  CK(duplicates == closed);
}

TEST(gpu_host_pure_new_ranges_clone_only_when_the_merge_is_needed) {
  const std::vector<Range> back = {{4, 8}, {12, 16}};
  const std::vector<Range> closed = {{4, 8}, {20, 24}};
  ho::ReleaseRanges merged(back);
  std::vector<Range> duplicates;
  ho::merge_release_ranges(merged, closed, [&](Range r) { duplicates.push_back(r); });
  CK(merged.is_owned());
  CK(std::vector<Range>(merged.view().begin(), merged.view().end()) == std::vector<Range>{{4, 8}, {12, 16}, {20, 24}});
  CK(duplicates == std::vector<Range>{{4, 8}});
}

TEST(gpu_host_pure_is_nvidia_blackwell_description_distinguishes_blackwell_from_ada_and_ampere) {
  for (const char* blackwell : {"NVIDIA GeForce RTX 5060 Laptop GPU", "NVIDIA GeForce RTX 5070 Ti",
                                "NVIDIA GeForce RTX 5080", "NVIDIA GeForce RTX 5090",
                                "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"}) {
    CK(ho::is_nvidia_blackwell_description(blackwell));
  }
  for (const char* other : {"NVIDIA GeForce RTX 4070 Ti SUPER", "NVIDIA GeForce RTX 4060 Ti",
                            "NVIDIA GeForce RTX 3070 Ti", "Quadro RTX 5000", "NVIDIA RTX 5000 Ada Generation"}) {
    CK(!ho::is_nvidia_blackwell_description(other));
  }
}

TEST(gpu_host_pure_an_output_larger_than_its_window_names_the_downscale) {
  const auto d = ho::downscaled({3840, 2160}, {2560, 1440});
  REQUIRE(d.has_value());
  CK(close(d->kept_width, 2.0 / 3.0) && close(d->kept_height, 2.0 / 3.0) && close(d->surplus, 5.0 / 9.0));
  const auto said = ho::oversized_generation_warning({3840, 2160}, {2560, 1440});
  REQUIRE(said.has_value());
  CK(said->starts_with("frame generation is making 3840x2160 frames shown in a 2560x1440 window, which scales them "
                       "down (to 67% of their width and 67% of their height): 56% of each generated frame's pixels"));
  CK(has(*said, "LARP_RESOLUTION=2560x1440"));
  const auto q = ho::downscaled({3840, 2160}, {1920, 1080});
  REQUIRE(q.has_value());
  CK(close(q->surplus, 0.75));
}

TEST(gpu_host_pure_a_stretched_window_scales_down_only_one_axis) {
  const auto d = ho::downscaled({3840, 2160}, {5120, 1440});
  REQUIRE(d.has_value());
  CK(close(d->kept_width, 1.0) && close(d->kept_height, 2.0 / 3.0) && close(d->surplus, 1.0 / 3.0));
  const auto said = ho::oversized_generation_warning({3840, 2160}, {5120, 1440});
  REQUIRE(said.has_value());
  CK(has(*said, "(to 100% of their width and 67% of their height): 33%"));
  const auto e = ho::downscaled({5120, 1440}, {3440, 1440});
  REQUIRE(e.has_value());
  CK(close(e->kept_width, 3440.0 / 5120.0) && close(e->kept_height, 1.0));
}

TEST(gpu_host_pure_an_output_that_fits_its_window_or_an_unknown_size_says_nothing) {
  CK(!ho::downscaled({2560, 1440}, {2560, 1440}));
  CK(!ho::downscaled({2560, 1440}, {3840, 2160}));
  CK(!ho::downscaled({3840, 2160}, {0, 0}));
  CK(!ho::oversized_generation_warning({1920, 1080}, {2560, 1440}));
}
