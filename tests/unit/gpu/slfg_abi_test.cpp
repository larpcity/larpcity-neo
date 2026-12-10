// Streamline's C ABI (slfg/abi.rs): the offsets the SDK asserts, the fields
// it does not laid out as the headers' C++ would, the SDK version and the
// result names.
#include <cstddef>

#include "check.h"
#include "larp/gpu/slfg_abi.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace sl = larp::gpu::slfg::abi;

// The offsets `sl.api/sl.cpp` asserts (they may only grow at the end).
static_assert(sizeof(sl::BaseStructure) == 32);
static_assert(offsetof(sl::Preferences, render_api) == 136);
static_assert(offsetof(sl::ResourceTag, extent) == 48);
static_assert(offsetof(sl::Resource, internal_flags) == 104);
static_assert(offsetof(sl::Resource, reserved) == 106);
static_assert(offsetof(sl::Constants, motion_vectors_jittered) == 450);
static_assert(offsetof(sl::FeatureVersion, version_ngx) == 44);
static_assert(offsetof(sl::FeatureRequirements, vk_num_optical_flow_queues_required) == 176);
static_assert(offsetof(sl::AdapterInfo, vk_physical_device) == 48);

// Fields the SDK does not assert, laid out as the headers' C++ would.
static_assert(offsetof(sl::Constants, jitter_offset) == 352);
static_assert(offsetof(sl::Constants, camera_near) == 424);
static_assert(offsetof(sl::Constants, depth_inverted) == 444);
static_assert(offsetof(sl::Constants, min_relative_linear_depth_object_separation) == 452);
static_assert(sizeof(sl::Constants) == 456);
static_assert(sizeof(sl::ViewportHandle) == 40);
static_assert(offsetof(sl::DlssOptions, color_buffers_hdr) == 56);
static_assert(offsetof(sl::DlssOptions, dlaa_preset) == 60);
static_assert(offsetof(sl::DlssOptions, use_auto_exposure) == 84);
static_assert(sizeof(sl::DlssOptions) == 88);
static_assert(offsetof(sl::DlssOptimalSettings, render_height_max) == 56);
static_assert(offsetof(sl::DlssgOptions, on_error_callback) == 96);
static_assert(offsetof(sl::DlssgOptions, queue_parallelism_mode) == 108);
static_assert(offsetof(sl::DlssgOptions, dynamic_target_frame_rate) == 116);
static_assert(sizeof(sl::DlssgOptions) == 120);
static_assert(offsetof(sl::DlssgState, num_frames_actually_presented) == 48);
static_assert(offsetof(sl::DlssgState, inputs_processing_completion_fence) == 64);
static_assert(offsetof(sl::DlssgState, is_dynamic_mfg_supported) == 80);
static_assert(offsetof(sl::ReflexOptions, virtual_key) == 42);
static_assert(sizeof(sl::ReflexOptions) == 48);
static_assert(offsetof(sl::ReflexReport, gpu_active_render_time_us) == 144);
static_assert(sizeof(sl::ReflexReport) == 152);
static_assert(offsetof(sl::ReflexReport2, cross_adapter_copy_time_us) == 40);
static_assert(sizeof(sl::ReflexReport2) == 48);
static_assert(offsetof(sl::ReflexState, frame_report) == 40);
static_assert(offsetof(sl::ReflexState, flash_indicator_driver_controlled) == 9768);
static_assert(offsetof(sl::ReflexState, frame_report2) == 9776);
static_assert(sizeof(sl::ReflexState) == 12848);
static_assert(sizeof(sl::Resource) == 112);
static_assert(sizeof(sl::ResourceTag) == 64);

TEST(gpu_slfg_abi_the_sdk_version_is_2_14_16) {
  CHK(sl::kSdkVersion >> 48 == 2 && ((sl::kSdkVersion >> 32) & 0xffff) == 14);
  CHK(((sl::kSdkVersion >> 16) & 0xffff) == 16 && (sl::kSdkVersion & 0xffff) == 0xfedc);
  CHK(sl::result_name(sl::kResultOk) == "ok");
  CHK(sl::result_name(sl::kResultDriverOutOfDate) == "driver out of date");
  CHK(sl::result_name(sl::kResultOsOutOfDate) == "OS out of date");
  CHK(sl::result_name(sl::kResultOsDisabledHws) == "OS hardware scheduling disabled");
  CHK(sl::result_name(sl::kResultNoSupportedAdapterFound) == "no supported adapter found");
  CHK(sl::result_name(sl::kResultAdapterNotSupported) == "adapter not supported");
  CHK(sl::result_name(26) == "missing constants");
  CHK(sl::result_name(sl::kResultFeatureNotSupported) == "feature not supported");
  CHK(sl::result_name(sl::kResultWarnOutOfVram) == "warning: out of VRAM");
  CHK(sl::result_name(-1) == "unknown result" && sl::result_name(40) == "unknown result");
}

TEST(gpu_slfg_abi_structures_start_with_their_header_and_the_headers_defaults) {
  const sl::DlssOptions o = sl::DlssOptions::make(sl::kDlssMaxQuality, {3840, 2160}, 6);
  CHK(o.base.kind == sl::kDlssOptions && o.base.version == 3 && o.base.next == nullptr);
  CHK(o.mode == sl::kDlssMaxQuality && o.output_width == 3840 && o.output_height == 2160);
  CHK(o.pre_exposure == 1.0f && o.exposure_scale == 1.0f && o.color_buffers_hdr == sl::kTrue);
  CHK(o.dlaa_preset == 6 && o.ultra_quality_preset == 6 && o.use_auto_exposure == sl::kFalse);
  const sl::DlssgOptions g = sl::DlssgOptions::make(sl::kDlssgOn);
  CHK(g.base.kind == sl::kDlssgOptions && g.base.version == 5 && g.num_frames_to_generate == 1);
  CHK(g.reserved15 == sl::kInvalid && g.on_error_callback == nullptr);
  const sl::Resource r = sl::Resource::texture(reinterpret_cast<void*>(0x1234), 0x80);
  CHK(r.base.kind == sl::kResource && r.kind == sl::kResourceTex2d && r.state == 0x80 && r.width == 0);
  CHK(sl::ViewportHandle(7).value == 7 && sl::ViewportHandle().base.kind == sl::kViewportHandle);
  CHK(sl::Extent::sized({1920, 1080}) == sl::Extent{0, 0, 1920, 1080});
  CHK(sl::DlssgState{}.base.version == 4 && sl::ReflexState{}.base.version == 2);
  CHK(sl::ReflexState{}.frame_report[63].base.kind == sl::kReflexReport);
  CHK(sl::Constants{}.base.version == 2 && sl::FeatureRequirements{}.base.version == 2);
  CHK(sl::boolean(true) == sl::kTrue && sl::boolean(false) == sl::kFalse);
  CHK(!(sl::kDlssOptions == sl::kDlssgOptions));
}
