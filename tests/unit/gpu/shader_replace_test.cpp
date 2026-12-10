// Our own compiled shaders in place of the translator's (shader_replace.rs):
// the Rust's own tests (the folders looked for, the sets named, the hash and
// file names, the NVIDIA shadow policy, the environment's values, the warning
// of a folder with nothing usable), the `.views` and `.interface` files, and
// a folder of containers built here read, applied and refused.
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_shader.h"
#include "larp/gpu/shader_replace.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/shader.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace sr = larp::gpu::shader_replace;
namespace fs = std::filesystem;
using sr::detail::NvidiaShadowPolicy;

namespace {

fs::path unique_dir(std::string_view what) {
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  return fs::temp_directory_path() / std::format("larp-shader-replace-{}-{}", what, now);
}

void write(const fs::path& p, std::string_view text) {
  std::ofstream(p, std::ios::binary).write(text.data(), static_cast<std::streamsize>(text.size()));
}
void write(const fs::path& p, const std::vector<u8>& bytes) {
  std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()),
                                           static_cast<std::streamsize>(bytes.size()));
}

// A container of a `kind` program (DXIL program kind: 0 pixel, 5 compute)
// binding `bindings`: a DXIL part of a header and four bytes of bitcode
// magic, and PSV0.
std::vector<u8> container(u16 kind, std::vector<shader::emit::container::Binding> bindings, bool rts0 = false) {
  std::vector<u8> dxil;
  const auto put = [&](u32 v) {
    for (int i = 0; i < 4; ++i) dxil.push_back(static_cast<u8>(v >> (8 * i)));
  };
  put((u32{kind} << 16) | 0x66);  // SM 6.6
  put(8);                         // 32 bytes
  dxil.insert(dxil.end(), {'D', 'X', 'I', 'L'});
  put(0x106);
  put(16);  // bitcode from byte 24
  put(8);
  dxil.insert(dxil.end(), {0x42, 0x43, 0xC0, 0xDE, 0, 0, 0, 0});
  shader::emit::container::Psv psv;
  psv.stage = kind == 5 ? 5 : 0;
  psv.bindings = bindings;
  psv.threads = {64, 1, 1};
  const std::vector<u8> psv_bytes = shader::emit::container::psv(psv);
  const std::vector<u8> root = {2, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 0, 0, 0, 0};
  std::vector<shader::emit::container::Part> parts = {{{'D', 'X', 'I', 'L'}, dxil}, {{'P', 'S', 'V', '0'}, psv_bytes}};
  if (rts0) parts.push_back({{'R', 'T', 'S', '0'}, root});
  return shader::emit::container::build(parts);
}

gpu::HostShader translated() {
  gpu::HostShader h;
  h.stage = shader::HwStage::Cs;
  h.dxil = {1, 2, 3};
  h.user_data = {{0, 1, shader::RootType::Table, 0}, {1, 2, shader::RootType::Constants, 0}};
  h.root_uavs = {3};
  h.half_views = {{1, 8}};
  h.half_accesses = 4;
  h.lds_meetings = {2, 1};
  return h;
}

}  // namespace

TEST(gpu_shader_replace_folder_is_looked_for_beside_the_exe_then_in_both_build_tree_layouts) {
  const fs::path repo = "repo", target = repo / "target";
  const fs::path plain = target / "release";
  CHK(sr::detail::candidates(plain) ==
      std::vector<fs::path>{plain / "shader-replace", target / "shader-replace", repo / "shader-replace"});
  const fs::path explicit_target = target / "x86_64-pc-windows-msvc" / "release";
  CHK(sr::detail::candidates(explicit_target) ==
      std::vector<fs::path>{explicit_target / "shader-replace", target / "shader-replace"});
}

TEST(gpu_shader_replace_a_stale_target_triple_folder_does_not_win_over_the_build_output) {
  const fs::path repo = unique_dir("order");
  const fs::path triple = repo / "target" / "x86_64-pc-windows-msvc";
  const fs::path built = repo / "target" / "shader-replace";
  fs::create_directories(triple / "shader-replace");
  fs::create_directories(triple / "release");
  fs::create_directories(built);
  const auto found = sr::detail::first_folder(sr::detail::candidates(triple / "release"));
  fs::remove_all(repo);
  CHK(found == std::optional<fs::path>(built));
}

TEST(gpu_shader_replace_the_sets_that_lose_or_are_never_searched_are_named) {
  const fs::path root = unique_dir("others");
  const fs::path repo = root / "repo", package_bin = root / "Larp" / "bin";
  const fs::path packaged = package_bin / "shader-replace", sibling = root / "Larp" / "shader-replace";
  const fs::path built = repo / "target" / "shader-replace";
  fs::create_directories(packaged);
  fs::create_directories(sibling);
  fs::create_directories(built);
  write(repo / "Cargo.toml", "[workspace]\n");
  const std::vector<fs::path> looked = {packaged, sibling};
  const auto from_checkout = sr::detail::other_sets(packaged, looked, repo);
  const auto from_package = sr::detail::other_sets(packaged, looked, package_bin);
  const auto deduplicated = sr::detail::other_sets(built, {packaged, built}, repo);
  const auto alone = sr::detail::other_sets(packaged, {packaged}, std::nullopt);
  fs::remove_all(root);
  CHK(from_checkout == std::vector<fs::path>{sibling, built});
  CHK(from_package == std::vector<fs::path>{sibling});
  CHK(deduplicated == std::vector<fs::path>{packaged});
  CHK(alone.empty());
}

TEST(gpu_shader_replace_no_set_that_exists_is_reported_as_none) {
  const fs::path root = unique_dir("none");
  fs::create_directories(root);
  const std::vector<fs::path> looked = {root / "bin" / "shader-replace", root / "target" / "shader-replace"};
  const auto taken = sr::detail::first_folder(looked);
  const auto others = sr::detail::other_sets(root, looked, root);
  fs::remove_all(root);
  CHK(!taken);
  CHK(others.empty());
}

TEST(gpu_shader_replace_hash_and_file_names) {
  CHK(sr::detail::parse_hash("191ecaed66eea3b1") == std::optional<u64>(0x191ecaed66eea3b1ull));
  CHK(!sr::detail::parse_hash("191ECAED66EEA3B1"));
  CHK(!sr::detail::parse_hash("191ecaed66eea3"));
  CHK(!sr::detail::parse_hash("191ecaed66eea3bZ"));
  const auto k = sr::detail::key("191ecaed66eea3b1.compute.dxil", ".dxil");
  REQUIRE(k.has_value());
  CHK(k->first == "191ecaed66eea3b1" && k->second == "compute");
  CHK(!sr::detail::key("191ECAED66EEA3B1.compute.dxil", ".dxil"));
  CHK(!sr::detail::key("191ecaed66eea3b1.geometry.dxil", ".dxil"));
  CHK(!sr::detail::key("191ecaed66eea3b1.compute.views", ".dxil"));
  CHK(sr::stage_name(shader::HwStage::Ms) == std::optional<std::string_view>("mesh"));
  CHK(!sr::stage_name(shader::HwStage::Gs));
}

TEST(gpu_shader_replace_nvidia_shadow_policy_scopes_the_oom_workaround_to_blackwell) {
  constexpr std::string_view H = "191ecaed66eea3b1";
  const auto p = sr::detail::nvidia_shadow_policy;
  CHK(p(H, "compute", std::nullopt, 61742, false, true) == NvidiaShadowPolicy::UseO3);
  CHK(p(H, "compute", std::nullopt, 61692, false, false) == NvidiaShadowPolicy::UseO3);
  for (const u32 drv : {61656u, 61664u, 61692u, 61714u}) {
    CHK(p(H, "compute", std::nullopt, drv, true, true) == NvidiaShadowPolicy::UseOd);
    CHK(p(H, "compute", std::nullopt, drv, true, false) == NvidiaShadowPolicy::SkipMissingOd);
  }
  CHK(p(H, "compute", std::nullopt, 62147, true, true) == NvidiaShadowPolicy::UseO3);
  CHK(p(H, "compute", std::nullopt, std::nullopt, true, true) == NvidiaShadowPolicy::UseO3);
  CHK(p(H, "compute", "1", 61664, true, true) == NvidiaShadowPolicy::UseO3);
  CHK(p(H, "compute", "o3", 61664, true, true) == NvidiaShadowPolicy::UseO3);
  CHK(p(H, "compute", "od", 61742, false, true) == NvidiaShadowPolicy::UseOd);
  CHK(p(H, "compute", "od", 61742, false, false) == NvidiaShadowPolicy::UseO3);
  CHK(p(H, "compute", "0", 61742, false, true) == NvidiaShadowPolicy::SkipByOverride);
  CHK(p(H, "compute", "off", 62147, true, true) == NvidiaShadowPolicy::SkipByOverride);
  CHK(p(H, "compute", " OD ", 61742, false, true) == NvidiaShadowPolicy::UseOd);
  CHK(p("07c93bfb77fecebb", "compute", "0", 61664, true, true) == NvidiaShadowPolicy::UseO3);
}

TEST(gpu_shader_replace_off_values_and_named_folders) {
  for (const std::string_view v : {"0", "off", "none", "OFF", "Off", " None ", "0 "}) CHK(sr::detail::off_value(v));
  for (const std::string_view v : {"1", "D:\\shaders", "offline"}) CHK(!sr::detail::off_value(v));
  CHK(sr::detail::named_folder("D:\\larp\\shader-replace ") == std::optional<fs::path>("D:\\larp\\shader-replace"));
  CHK(sr::detail::named_folder("D:\\larp\\shader-replace") == std::optional<fs::path>("D:\\larp\\shader-replace"));
  CHK(!sr::detail::named_folder("  "));
}

TEST(gpu_shader_replace_a_folder_of_sources_or_of_nothing_is_warned_about) {
  const std::vector<std::string> sources = {"002e93a6cc2aa355.compute.hlsl", "002e93a6cc2aa355.compute.views"};
  const auto w = sr::detail::nothing_usable(0, sources);
  CHK(w && w->contains("1 HLSL sources") && w->contains("target\\shader-replace"));
  const auto empty = sr::detail::nothing_usable(0, {});
  CHK(empty && empty->contains("no usable replacement in the folder"));
  CHK(!sr::detail::nothing_usable(85, sources));
  const auto upper = sr::detail::nothing_usable(0, {"002E93A6CC2AA355.COMPUTE.HLSL"});
  CHK(upper && upper->contains("1 HLSL sources"));
  // A folder of HLSL sources reads as nothing usable.
  const fs::path dir = unique_dir("sources");
  fs::create_directories(dir);
  for (const char* name : {"002e93a6cc2aa355.compute.hlsl", "02737aba304c298a.compute.HLSL",
                           "002e93a6cc2aa355.compute.views"})
    write(dir / name, "// source, not a container");
  const auto read = sr::detail::use_folder(dir);
  fs::remove_all(dir);
  CHK(read == std::expected<usize, std::string>(0));
}

TEST(gpu_shader_replace_views_and_interface_files) {
  auto v = sr::detail::views("# the shadow walk\n0 3 16\n1 3 24 positions # with positions\r\nheap\n");
  REQUIRE(v.has_value());
  CHK(v->first == std::vector<sr::detail::View>{{0, 3, 16, false}, {1, 3, 24, true}});
  CHK(v->second);
  CHK(sr::detail::views("0 3 16\n")->second == false);
  CHK(sr::detail::views("").error() == "it declares no structure view");
  CHK(sr::detail::views("heap\n").error() == "it declares no structure view");
  CHK(sr::detail::views("0 3\n").error().starts_with("line 1: not three numbers"));
  CHK(sr::detail::views("0 x 16\n").error().starts_with("line 1: not three decimal numbers"));
  CHK(sr::detail::views("4 3 16\n").error().starts_with("line 1: structure view 4: there are 4 (t248..)"));
  CHK(sr::detail::views("0 256 16\n").error().starts_with("line 1: root parameter 256"));
  CHK(sr::detail::views("0 3 12\n").error().starts_with("line 1: dword 12 is not the start of a descriptor"));
  CHK(sr::detail::views("0 3 16\n\n0 4 8\n").error().starts_with("line 3: structure view 0 declared twice"));

  auto f = sr::detail::read_interface(
      "user 12 group-base\nstrides\nsampler 0 0x1 2 0x0x3 ff\nsampler 1 0 0 0 0 compare # shadow\n");
  REQUIRE(f.has_value());
  CHK(f->group_base == std::optional<u32>(12) && f->strides);
  CHK(f->samplers == std::vector<std::pair<std::array<u32, 4>, bool>>{{{1, 2, 3, 0xff}, false}, {{0, 0, 0, 0}, true}});
  CHK(sr::detail::read_interface("user 1 group-base\nuser 2 group-base\n").error() ==
        "line 2: the group base declared twice");
  CHK(sr::detail::read_interface("sampler 1 0 0 0 0\n").error() == "line 1: sampler 1 where s0 comes next");
  CHK(sr::detail::read_interface("sampler 0 0 0 0 0 cmp\n").error() ==
        "line 1: the word after the sampler's four is not `compare`");
  CHK(sr::detail::read_interface("sampler 0 0 0 0 zz\n").error() == "line 1: a sampler word that is not hex");
  CHK(sr::detail::read_interface("strides 2\n").error().starts_with("line 1: not `user <index> group-base`"));
  CHK(sr::detail::read_interface("")->samplers.empty());
}

TEST(gpu_shader_replace_bindings_declared_and_their_text) {
  using B = sr::detail::Binding;
  gpu::HostShader h = translated();
  h.root_srvs = {gpu::kSlotRtas, 5};
  h.static_samplers.resize(2);
  CHK(sr::detail::declared(h, B{2, gpu::kUserDataSpace, 0, 0, false}, 0));
  CHK(!sr::detail::declared(h, B{2, gpu::kRootCbvSpace, 0, 0, false}, 0));
  CHK(sr::detail::declared(h, B{7, gpu::kRootCbvSpace, 3, 3, false}, 3));
  CHK(!sr::detail::declared(h, B{7, gpu::kRootCbvSpace, 4, 4, false}, 4));
  CHK(sr::detail::declared(h, B{4, gpu::kRootCbvSpace, 5, 5, false}, 5));
  CHK(!sr::detail::declared(h, B{4, gpu::kRootCbvSpace, 5, 5, true}, 5));  // no structure there
  CHK(sr::detail::declared(h, B{4, gpu::kRootCbvSpace, 248, 248, true}, gpu::kSlotRtas));
  CHK(!sr::detail::declared(h, B{4, gpu::kRootCbvSpace, 248, 248, false}, gpu::kSlotRtas));
  CHK(sr::detail::declared(h, B{1, gpu::kSamplerSpace, 1, 1, false}, 1));
  CHK(!sr::detail::declared(h, B{1, gpu::kSamplerSpace, 2, 2, false}, 2));
  CHK(!sr::detail::declared(h, B{6, gpu::kRootCbvSpace, 3, 3, false}, 3));
  CHK(sr::detail::binding_text(B{7, 1, 3, 5, false}) == "raw UAV u3..5 space1");
  CHK(sr::detail::binding_text(B{4, 1, 248, 248, true}) == "ray-tracing structure t248 space1");
  CHK(sr::detail::binding_text(B{12, 0, 0, 0, false}) == "resource of unknown type ?0 space0");
  CHK(sr::detail::fnv1(std::vector<u8>{}) == 0xcbf29ce484222325ull);
  CHK(sr::detail::fnv1(std::vector<u8>{'a'}) == 0xaf63bd4c8601b7beull);

  // Views added as the translation of a substituted walk declares them.
  auto with = sr::detail::with_views(h, {{1, 3, 24, true}});
  REQUIRE(with.has_value());
  CHK(with->user_data.back() == gpu::UserData{2, 3, static_cast<shader::RootType>(gpu::kUserRtas + 1), 24});
  CHK(with->root_srvs == std::vector<u8>{gpu::kSlotRtas, 5, gpu::kSlotRtas + 1});
  CHK(with->root_uavs == std::vector<u8>{3, gpu::kSlotRtas + 1, 254, gpu::kSlotRtCounts});
  // A view the translation declares elsewhere: refused.
  auto clash = sr::detail::with_views(*with, {{1, 4, 24, false}});
  CHK(!clash && clash.error() ==
                      "it declares structure view 1 at root parameter 4 dword 24, the translation at root parameter 3 "
                      "dword 24");
}

TEST(gpu_shader_replace_a_folder_read_applied_and_refused) {
  using CB = shader::emit::container::Binding;
  const fs::path dir = unique_dir("folder");
  fs::create_directories(dir / "heap-2097152");
  constexpr const char* kGood = "00000000000000a1";
  // A compute program binding the root UAV u3 and the user data.
  write(dir / std::format("{}.compute.dxil", kGood), container(5, {CB{7, 1, 3, 15}, CB{2, 0, 0, 13}}));
  write(dir / "heap-2097152" / std::format("{}.compute.dxil", kGood), container(5, {CB{7, 1, 3, 15}}));
  write(dir / std::format("{}.compute.views", kGood), "0 1 8\nheap\n");
  // Its digest zero, as a build without validation leaves it: set.
  auto zeroed = container(5, {CB{7, 1, 4, 15}});
  std::fill(zeroed.begin() + 4, zeroed.begin() + 20, u8{0});
  write(dir / "00000000000000a2.compute.dxil", zeroed);
  // Refused: a pixel program named compute, one with a root signature, a bad
  // name, views with no container, bad views (its container not used), and an
  // interface with no container.
  write(dir / "00000000000000b1.compute.dxil", container(0, {}));
  write(dir / "00000000000000b2.compute.dxil", container(5, {}, true));
  write(dir / "not-a-hash.compute.dxil", container(5, {}));
  write(dir / "00000000000000b3.compute.views", "0 1 8\n");
  write(dir / "00000000000000c1.compute.dxil", container(5, {}));
  write(dir / "00000000000000c1.compute.views", "0 1 7\n");
  write(dir / "00000000000000b4.pixel.interface", "strides\n");
  // A program that does not translate, with its interface.
  write(dir / "00000000000000d1.compute.dxil", container(5, {CB{7, 1, 2, 15}}));
  write(dir / "00000000000000d1.compute.interface", "user 9 group-base\nstrides\nsampler 0 1 2 3 4 compare\n");

  const auto before = sr::counts();
  const auto id_before = sr::identity();
  const auto read = sr::detail::use_folder(dir);
  CHK(read == std::expected<usize, std::string>(3));  // a1, a2, d1
  CHK(sr::counts()[1] == before[1] + 6);
  CHK(sr::identity() != id_before);
  CHK(sr::missing_wide_variants() == 2);  // a2 and d1 have none

  // Applied: the code, the declared view added, the halves, slots and
  // meetings of the translation's taken off.
  gpu::HostShader h = translated();
  const auto path = sr::apply(kGood, "compute", h);
  REQUIRE(path.has_value());
  CHK(path->filename() == std::format("{}.compute.dxil", kGood));
  CHK(h.dxil == container(5, {CB{7, 1, 3, 15}, CB{2, 0, 0, 13}}));
  CHK(h.user_data.back() == gpu::UserData{2, 1, static_cast<shader::RootType>(gpu::kUserRtas), 8});
  CHK(h.root_srvs == std::vector<u8>{gpu::kSlotRtas});
  CHK(h.half_views.empty() && h.half_accesses == 0);
  CHK(h.slot_views == std::vector<std::pair<u8, u32>>{{1, gpu::kEveryEntry}});
  CHK(h.lds_meetings == std::array<u32, 2>{0, 0});
  CHK(sr::heap_structures(kGood) && !sr::heap_structures("00000000000000a2"));
  CHK(sr::counts()[0] == before[0] + 1);

  // The digest set where the file's was zero.
  gpu::HostShader z = translated();
  z.root_uavs = {4};
  REQUIRE(sr::apply("00000000000000a2", "compute", z).has_value());
  CHK(z.dxil == container(5, {CB{7, 1, 4, 15}}));

  // With the wide view heap: its variant, and none where there is none.
  shader::emit::shader::set_view_heap_limit((u32{1} << 21) - 1);
  gpu::HostShader wide = translated();
  const auto wide_path = sr::apply(kGood, "compute", wide);
  gpu::HostShader no_wide = translated();
  no_wide.root_uavs = {4};
  const bool none_wide = !sr::apply("00000000000000a2", "compute", no_wide);
  shader::emit::shader::set_view_heap_limit(0);
  CHK(wide_path && wide_path->parent_path().filename() == "heap-2097152");
  CHK(wide.dxil == container(5, {CB{7, 1, 3, 15}}));
  CHK(none_wide);

  // Refused: a binding the host does not declare; no file; another stage.
  gpu::HostShader other = translated();
  other.root_uavs = {5};
  const gpu::HostShader kept = other;
  CHK(!sr::apply("00000000000000a2", "compute", other));
  CHK(other == kept);
  CHK(!sr::apply("00000000000000ff", "compute", other));
  CHK(!sr::apply(kGood, "pixel", other));
  CHK(!sr::apply("NOTAHASH", "compute", other));

  // Without a translation: the interface from the layout and the file.
  shader::NativeProgram native;
  native.stage = shader::HwStage::Cs;
  native.layout = {shader::RootParam{shader::RootType::Table, 0, 2, 0, 4, 1},
                   shader::RootParam{shader::RootType::Descriptor, 0, 2, 0, 0, 2},
                   shader::RootParam{shader::RootType::Constants, 0, 1, 0, 2, 0}};
  native.used = {shader::UsedResource{shader::ResourceType::Srv, shader::RootType::Table, 0, 0, 0, 8, 4, 1},
                 shader::UsedResource{shader::ResourceType::Uav, shader::RootType::Descriptor, 0, 0, 0, 0, 0, 2}};
  const auto made = sr::without_translation("00000000000000d1", "compute", native);
  REQUIRE(made.has_value());
  CHK(made->user_data == std::vector<gpu::UserData>{
                             {2, 0, shader::RootType::Constants, 0},
                             {4, 1, shader::RootType::Table, 0},
                             {5, 1, shader::RootType::Table, 1},
                             {9, 0, static_cast<shader::RootType>(0x104), 0},
                         });
  CHK(made->root_uavs == std::vector<u8>{2});
  CHK(made->root_srvs == std::vector<u8>{gpu::kSlotTables, 255, 253});
  CHK(made->samplers.size() == 1 && made->static_samplers.size() == 1);
  CHK((made->static_samplers[0].filter & 0x80) != 0);
  // Then applied on that interface.
  gpu::HostShader from_layout = *made;
  CHK(sr::apply("00000000000000d1", "compute", from_layout).has_value());
  // No interface: none; untranslated is said and counted, but not for one
  // with an interface.
  CHK(!sr::without_translation(kGood, "compute", native));
  const u64 untranslated = sr::counts()[2];
  sr::untranslated(kGood, "compute");
  sr::untranslated("00000000000000d1", "compute");
  sr::untranslated("00000000000000ff", "compute");
  CHK(sr::counts()[2] == untranslated + 1);
  // A layout parameter of a kind the layer does not know: refused.
  native.layout.push_back(shader::RootParam{static_cast<shader::RootType>(9), 0, 0, 0, 0, 5});
  CHK(!sr::without_translation("00000000000000d1", "compute", native));

  // A folder that cannot be read.
  const auto missing = sr::detail::use_folder(dir / "absent");
  CHK(!missing && missing.error().starts_with("the replacement shaders' folder"));
  CHK(sr::missing_wide_variants() == 0);
  fs::remove_all(dir);
}
