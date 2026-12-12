// `larp nv-profile` (port of apps/larp nvprofile.rs at 06c7b857, itself from
// Darner's nvprofile.rs, GPL-3.0-or-later, with larp #4313): NVIDIA's shader
// heap for the game, through the driver's own profiles.
//
// The driver keeps the compiled code of every pipeline in a heap of 512 MiB
// by default. Setting `0x001ABC0F` to 1024 or 2048 MiB prevents `0x887A0005`
// Device Lost crashes without NVIDIA Profile Inspector.
//
// The three commands work on a table of the driver's functions (`Api`), which
// `run` fills from nvapi64.dll and the unit tests fill with their own: no
// test reaches the driver.
#pragma once

#include <array>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "cli.h"
#include "larp/core/base.h"

namespace larp::app::nvprofile {

// The driver setting: the size of the shader heap, in bytes (a DWORD).
inline constexpr u32 kShaderHeapSetting = 0x001A'BC0F;
// Our profile's name: the released build's, so either build finds and
// removes what the other made.
inline constexpr std::string_view kProfile = "Larp (shader heap)";
// The sizes offered, MiB.
inline constexpr std::array<u32, 2> kSizesMb = {1024, 2048};

// NvAPI's statuses that are answers.
inline constexpr i32 kOk = 0;
inline constexpr i32 kSettingNotFound = -160;
inline constexpr i32 kProfileNotFound = -163;
inline constexpr i32 kExecutableNotFound = -166;
inline constexpr i32 kInvalidUserPrivilege = -137;

// NvAPI_UnicodeString: the driver reads and writes all 2048 units of one,
// whatever the text's length, so every string given to it is a whole one.
inline constexpr usize kUnicodeLen = 2048;
using Unicode = char16_t[kUnicodeLen];

// NVDRS_PROFILE, NVDRS_APPLICATION and NVDRS_SETTING, version 1 of each.
struct Profile {
  u32 version;
  Unicode name;
  u32 gpu_support;
  u32 is_predefined;
  u32 num_apps;
  u32 num_settings;
};
struct Application {
  u32 version;
  u32 is_predefined;
  Unicode app_name;
  Unicode friendly_name;
  Unicode launcher;
};
struct Setting {
  u32 version;
  Unicode name;
  u32 id;
  u32 kind;
  u32 location;
  u32 is_current_predefined;
  u32 is_predefined_valid;
  u8 predefined[4100];
  u8 current[4100];
};
static_assert(sizeof(Profile) == 4116);
static_assert(sizeof(Application) == 12296);
static_assert(sizeof(Setting) == 12320);

// A structure's version field: its size, and the version above it.
template <class T>
[[nodiscard]] constexpr u32 version_of(u32 v = 1) noexcept {
  return static_cast<u32>(sizeof(T)) | (v << 16);
}

using Session = void*;
using Handle = void*;

// The NvAPI_DRS_* functions used. A `const char16_t*` is an NvAPI_UnicodeString.
struct Api {
  i32 (*create_session)(Session* session) = nullptr;
  i32 (*destroy_session)(Session session) = nullptr;
  i32 (*load_settings)(Session session) = nullptr;
  i32 (*save_settings)(Session session) = nullptr;
  i32 (*find_profile)(Session session, const char16_t* name, Handle* profile) = nullptr;
  i32 (*create_profile)(Session session, Profile* info, Handle* profile) = nullptr;
  i32 (*delete_profile)(Session session, Handle profile) = nullptr;
  i32 (*create_application)(Session session, Handle profile, Application* app) = nullptr;
  i32 (*find_application)(Session session, const char16_t* name, Handle* profile, Application* app) = nullptr;
  i32 (*set_setting)(Session session, Handle profile, Setting* setting) = nullptr;
  i32 (*get_setting)(Session session, Handle profile, u32 id, Setting* setting) = nullptr;
  i32 (*get_profile_info)(Session session, Handle profile, Profile* info) = nullptr;
};

// What a refused write of the driver's settings says to the user: NvAPI
// answers kInvalidUserPrivilege outside an administrator prompt, and
// depending on the driver it does so already at the first write (setting,
// profile, application), not only when the session is saved.
[[nodiscard]] std::string write_failed(std::string_view call, i32 status);

// The executable names a command is about: `larp.exe`, the program's own
// (`own`), then `extra`, each without its folder, with `.exe`, once
// (whatever its case).
[[nodiscard]] std::vector<std::string> exe_names(std::optional<std::string_view> own,
                                                 std::span<const std::string> extra);
// This program's file name (`larp.exe` if it cannot be told).
[[nodiscard]] std::string own_name();

// What the driver is asked for an executable (nvprofile.rs `lookup_name`,
// larp #4313): NvAPI only promises the profile the driver uses at launch for
// a fully qualified path, and a bare name can match another profile. A full
// DOS or UNC path, with `/` as `\` and a `\\?\` prefix taken off; or a bare
// name, with `.exe` added. An error for any other path (relative, a device's,
// a verbatim one whose name taking the prefix off would change) and for a
// key that does not fit the driver's string with its terminating zero.
[[nodiscard]] std::expected<std::string, std::string> lookup_name(std::string_view exe);
// This program's full path as lookup_name gives it (`own_path`).
[[nodiscard]] std::expected<std::string, std::string> own_path();
// The keys `status` asks for: `own`, then `extra`, each once (ASCII case
// ignored), as lookup_name gives them (`status_names`).
[[nodiscard]] std::expected<std::vector<std::string>, std::string> status_names(std::string_view own,
                                                                                std::span<const std::string> extra);

// An application the driver matched: the profile it is in and the name the
// driver has for it.
struct MatchedApp {
  Handle profile;
  std::string name;
};
// The driver's search for one key: nothing when no application matches.
using FindApp = std::function<std::expected<std::optional<MatchedApp>, std::string>(std::string_view key)>;
// What `exe`'s key matches (`effective_application`), and whether its bare
// name, which `--mb` writes, is in the same profile: true for a bare key;
// false when the bare name matches another profile or none where the path
// matched one, or its search fails. A failed search of `exe` itself is the error.
[[nodiscard]] std::expected<std::pair<std::optional<MatchedApp>, bool>, std::string> effective_application(
    std::string_view exe, const FindApp& find);

// The commands. What each says is appended to `out`, a line at a time; the
// error is the text to print. `status` reads only: it asks for `own` (this
// program's path, own_path) and `extra` by status_names, and puts on `warn`
// what is said on stderr.
[[nodiscard]] std::expected<void, std::string> status(const Api& api, std::string_view own,
                                                      std::span<const std::string> extra, std::string& out,
                                                      std::string& warn);
[[nodiscard]] std::expected<void, std::string> install(const Api& api, u32 mb, std::span<const std::string> exes,
                                                       std::string& out);
[[nodiscard]] std::expected<void, std::string> remove(const Api& api, std::string& out);

// The driver's functions, from nvapi64.dll in System32 (never from the
// program's folder), with NVAPI initialised.
[[nodiscard]] std::expected<Api, std::string> load_driver();

// `larp nv-profile`: the exit code.
[[nodiscard]] int run(const NvProfileArgs& args);

// ---- `larp run`'s part (main.rs and advisor.rs at 06c7b857): the heap is
// read and said at the start, never set there.

// The shader heap of `exe` as the driver has it: nothing when it cannot be
// read (no NVIDIA driver, or the driver refuses); else the size in MiB of the
// profile `exe` is in, with nothing for "not set" (the driver's 512 MiB).
using HeapRead = std::optional<std::optional<u32>>;
// The read at the start, and whether the bare name (what `--mb` writes) is in
// the same profile as the path: the advice is given only then.
struct StartHeap {
  HeapRead read;
  bool same_profile = true;
};
// nvprofile.rs `startup_heap`: the heap of the profile `own` (this program's
// path, as own_path gave it) matches, its line on `out`. Nothing read when the
// driver cannot be opened; when `own` is an error or the driver's search
// fails, nothing read and a line on `warn`. Reads only.
[[nodiscard]] StartHeap startup_heap(const Api& api, const std::expected<std::string, std::string>& own,
                                     std::string& out, std::string& warn);
// The log's line for the heap read at the start (settings/extra.rs
// `heap_line`), without its `nvidia` column; nothing where nothing was read.
[[nodiscard]] std::optional<std::string> heap_line(HeapRead read);
// The advisor's two lines (advisor.rs, the English texts) for a heap that is
// read and below 1024 MiB; empty otherwise and when `LARP_NO_ADVISOR` is `1`
// (`no_advisor`: the variable's value, if set).
[[nodiscard]] std::string heap_advice(HeapRead read, std::optional<std::string_view> no_advisor);
// heap_advice for the read at the start: none where the bare name, which
// `--mb` writes, is in another profile than the one that applies.
[[nodiscard]] std::string heap_advice(const StartHeap& heap, std::optional<std::string_view> no_advisor);
// What `larp run` does first: reads the heap of this program (`own`, its
// path as `own_path` gave it before any mod alias) from the driver and
// writes startup_heap's line and heap_line to stdout (the play.log), as the
// release's `startup_heap` and `settings::shader_heap_is`.
StartHeap read_at_start(const std::expected<std::string, std::string>& own);
// After the menu's choices, when the title is to run: the advice on stderr,
// when the heap was read and `--mb` would change it.
void advise_at_start(const StartHeap& heap);

}  // namespace larp::app::nvprofile
