// Our own compiled shaders in place of the translator's output, chosen by the
// title program's hash (port of larp-gpu shader_replace.rs; the binding
// contract: shaders/replace/README.md of the Rust tree).
//
// The folder is LARP_SHADER_REPLACE=<folder> when that is set, else the
// first that exists of `shader-replace` in the executable's folder (a
// distribution's layout), then the build tree's `target\shader-replace`
// (candidates). The folder taken is logged, with any other set that exists
// beside it. `larp run` and `translate` stop at their start, with the
// folders they looked for, when none is found or it cannot be read (open).
// LARP_SHADER_REPLACE=0 (off, none) reads none.
//
// The folder holds `<hash>.<stage>.dxil`: the 16 hex digits the layer prints
// for a program, and vertex, pixel, compute or mesh. Only the code is
// replaced: the translation still runs and its HostShader is kept, its dxil
// swapped for the file's bytes; the replacement's bindings (PSV0) must be a
// subset of what the translation binds, checked at the program's first use
// (apply). Beside a container, `<hash>.<stage>.views` declares the structure
// views the replacement traces with ray queries, and `.interface` the
// interface of a program that does not translate (without_translation).
// Variants: `heap-2097152/` for the wide view heap, `nvidia-od/` for the -Od
// build of the NVIDIA Blackwell shadow program.
//
// Not wired in yet: `larp run` still opens the Rust module's folder through
// the FFI; put_hooks fills the pipeline's and the descriptor host's hooks
// with this module once that changes. Not ported: the diagnostics build's
// report line.
#pragma once

#include <array>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_shader.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/native.h"

namespace larp::gpu::shader_replace {

// The layer's name of a translated program's stage.
[[nodiscard]] std::optional<std::string_view> stage_name(shader::HwStage stage) noexcept;

// Reads the folder, once. Called at the start of `larp run` and `translate`,
// before any program is translated; each stops on the error, which names the
// folders looked for.
[[nodiscard]] std::expected<void, std::string> open();

// Puts the replacement for program `hash` of `stage`, if the folder has a
// usable one, in place of `host`'s code, with the structure views it
// declares added to the interface. The file's path when it did.
[[nodiscard]] std::optional<std::filesystem::path> apply(std::string_view hash, std::string_view stage,
                                                         HostShader& host);
// Program `hash` of `stage` does not translate: said if the folder has a
// replacement for it, which then is not used.
void untranslated(std::string_view hash, std::string_view stage);
// For program `hash` of `stage`, which does not translate, the interface its
// replacement's `.interface` file asks for, made from the console layout
// `native`, if the folder has both.
[[nodiscard]] std::optional<HostShader> without_translation(std::string_view hash, std::string_view stage,
                                                            const shader::NativeProgram& native);
// Whether the replacement in use for program `hash` picks structures from the
// view heap (its `.views` file's `heap` line).
[[nodiscard]] bool heap_structures(std::string_view hash);
// Programs replaced, files refused and files for programs that do not
// translate (and have no interface of their own), since the start.
[[nodiscard]] std::array<u64, 3> counts() noexcept;
// What identifies the replacements this run uses, for the pipelines' warm
// manifest: whether they are switched off, whether and why the folder was not
// read, and what it holds.
[[nodiscard]] std::array<u8, 32> identity();
// Active replacements that cannot be used with the wide descriptor heap.
[[nodiscard]] usize missing_wide_variants();

// Fills the pipeline's replace_* hooks and the descriptor host's
// shader_replace_missing_wide_variants with this module.
void put_hooks();

namespace detail {

// A resource bound by register, as PSV0 lists it.
struct Binding {
  // PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw, structured),
  // 6 to 9 UAV (the same, and structured with a counter).
  u32 kind = 0;
  u32 space = 0;
  u32 lower = 0;
  u32 upper = 0;
  // Whether the resource is a RaytracingAccelerationStructure (DXIL resource
  // kind 16, in PSV0 records of version 1 and later).
  bool structure = false;
  friend bool operator==(const Binding&, const Binding&) = default;
};
// As the Rust's Display writes it: "raw UAV u3..5 space1".
[[nodiscard]] std::string binding_text(const Binding& b);

// A structure view a replacement declares: the host top level bound at
// t<kSlotRtas + k> space1 is the one the title's view names that begins at
// dword `dword` of the table at root parameter `slot`; with `positions` also
// the instance array, the positions' pool and the counters.
struct View {
  u8 k = 0;
  u8 slot = 0;
  u32 dword = 0;
  bool positions = false;
  friend bool operator==(const View&, const View&) = default;
};

// What an `.interface` file declares.
struct Interface {
  std::optional<u32> group_base;
  bool strides = false;
  std::vector<std::pair<std::array<u32, 4>, bool>> samplers;
  friend bool operator==(const Interface&, const Interface&) = default;
};

// The filename's 16 lower-case hexadecimal digits.
[[nodiscard]] std::optional<u64> parse_hash(std::string_view hash) noexcept;
// The (hash, stage name) a file of the folder is for, by its name:
// `<16 lower-case hex digits>.<stage><suffix>`.
[[nodiscard]] std::optional<std::pair<std::string, std::string_view>> key(std::string_view name,
                                                                          std::string_view suffix);
// Whether a LARP_SHADER_REPLACE value is an off value: 0, off or none, any
// case, spaces around it left out.
[[nodiscard]] bool off_value(std::string_view value);
// The folder a LARP_SHADER_REPLACE value names, spaces around it left out;
// spaces alone name none.
[[nodiscard]] std::optional<std::filesystem::path> named_folder(std::string_view value);
// Where the folder is looked for, in order, from the executable's folder.
[[nodiscard]] std::vector<std::filesystem::path> candidates(const std::filesystem::path& at);
// The first of `looked` that is a folder.
[[nodiscard]] std::optional<std::filesystem::path> first_folder(const std::vector<std::filesystem::path>& looked);
// The sets that exist and are not `taken`: the candidates after it, and the
// checkout's own build output when `cwd` is a repository root.
[[nodiscard]] std::vector<std::filesystem::path> other_sets(const std::filesystem::path& taken,
                                                            const std::vector<std::filesystem::path>& looked,
                                                            const std::optional<std::filesystem::path>& cwd);
// Why a folder that gave no usable replacement deserves a warning (none when
// something is usable).
[[nodiscard]] std::optional<std::string> nothing_usable(usize usable, const std::vector<std::string>& names);
// A `.views` file's text: the views and whether it has a `heap` line.
[[nodiscard]] std::expected<std::pair<std::vector<View>, bool>, std::string> views(std::string_view text);
// An `.interface` file's text.
[[nodiscard]] std::expected<Interface, std::string> read_interface(std::string_view text);
// The resources a container binds by register (PSV0).
[[nodiscard]] std::expected<std::vector<Binding>, std::string> bindings(const shader::Container& c);
// `host` with the structure views `views` declared as the translation of a
// substituted walk declares them; why not.
[[nodiscard]] std::expected<HostShader, std::string> with_views(const HostShader& host,
                                                                const std::vector<View>& views);
// Whether the host declares register `reg` of binding `b`'s kind for `host`.
[[nodiscard]] bool declared(const HostShader& host, const Binding& b, u32 reg);
// vkd3d-proton's hash of a shader (FNV-1).
[[nodiscard]] u64 fnv1(std::span<const u8> bytes) noexcept;

enum class NvidiaShadowPolicy : u8 { UseO3, UseOd, SkipByOverride, SkipMissingOd };
// How 191ecaed66eea3b1 (CS_ShadowRenderTiledCascades) is loaded.
[[nodiscard]] NvidiaShadowPolicy nvidia_shadow_policy(std::string_view hash, std::string_view stage,
                                                      std::optional<std::string_view> env_override,
                                                      std::optional<u32> driver_version, bool is_blackwell,
                                                      bool has_od);

// Reads folder `dir` as open does and makes it the one in use (for tests:
// open reads once, this replaces what it read). The usable files' count, or
// why the folder was not read.
[[nodiscard]] std::expected<usize, std::string> use_folder(const std::filesystem::path& dir);

}  // namespace detail

}  // namespace larp::gpu::shader_replace
