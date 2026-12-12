// apps/larp nvprofile.h: `larp nv-profile` (nvprofile.rs at 06c7b857, with larp #4313) on a
// driver of the test's own: every call goes to the functions below, none to
// nvapi64.dll. The driver's side and most of the cases are larpcity-neo#5's.
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "../../../apps/larp/cli.h"
#include "../../../apps/larp/nvprofile.h"

using namespace larp;
using namespace larp::app;
namespace nv = larp::app::nvprofile;

namespace {

constexpr std::u16string_view kOurs = u"Larp (shader heap)";

struct Driver {
  // Our profile exists; `larp.exe` is in another program's profile; it is in ours.
  bool ours = false;
  bool foreign = false;
  bool owned_application = false;
  // A search that finds nothing leaves rubbish in the structure it was given.
  bool scribble_missing_app = false;
  int sessions = 0;
  int creates = 0;
  int deletes = 0;
  int adds = 0;
  int sets = 0;
  int saves = 0;
  int destroys = 0;
  i32 session_error = 0;
  i32 load_error = 0;
  i32 save_error = 0;
  i32 set_error = 0;
  i32 create_error = 0;
  i32 add_error = 0;
  i32 delete_error = 0;
  std::map<nv::Handle, u32> heaps;
  // Applications by the key searched for, ahead of the flags above: the
  // profile (none: not found), the driver's name for the application, and a
  // refusal instead.
  struct Match {
    nv::Handle profile = nullptr;
    std::u16string app;
    i32 code = 0;
  };
  std::map<std::u16string, Match> apps;
  // Every key searched for, in order.
  std::vector<std::u16string> lookups;
} driver;

// Our profile as the search by name gives it, as an application's search
// gives it (the driver need not give the same handle twice), and another
// program's.
const nv::Handle kOursByName = reinterpret_cast<nv::Handle>(usize{1});
const nv::Handle kOursByApp = reinterpret_cast<nv::Handle>(usize{3});
const nv::Handle kOther = reinterpret_cast<nv::Handle>(usize{2});
// A profile that names the game by its full path, which the driver prefers
// to a profile that names it by its bare name.
const nv::Handle kPathProfile = reinterpret_cast<nv::Handle>(usize{4});

// Whether `text` is `want` as a whole NvAPI_UnicodeString: all of its 2048
// units are read, and all after the text are zero.
bool whole(const char16_t* text, std::u16string_view want) {
  if (std::u16string_view(text, want.size()) != want) return false;
  for (usize i = want.size(); i < nv::kUnicodeLen; ++i)
    if (text[i] != 0) return false;
  return true;
}

i32 create(nv::Session* session) {
  if (driver.session_error != 0) return driver.session_error;
  ++driver.sessions;
  *session = &driver;
  return 0;
}
i32 destroy(nv::Session session) {
  CHECK(session == &driver);
  ++driver.destroys;
  return 0;
}
i32 load(nv::Session) { return driver.load_error; }
i32 save(nv::Session) {
  ++driver.saves;
  return driver.save_error;
}
i32 find(nv::Session, const char16_t* name, nv::Handle* profile) {
  CHECK(whole(name, kOurs));
  if (!driver.ours) return nv::kProfileNotFound;
  *profile = kOursByName;
  return 0;
}
i32 make(nv::Session, nv::Profile* info, nv::Handle* profile) {
  CHECK(info->version == (sizeof(nv::Profile) | 0x10000));
  CHECK(whole(info->name, kOurs));
  CHECK(info->gpu_support == 0 && info->is_predefined == 0 && info->num_apps == 0 && info->num_settings == 0);
  if (driver.create_error != 0) return driver.create_error;
  driver.ours = true;
  ++driver.creates;
  *profile = kOursByName;
  return 0;
}
i32 del(nv::Session, nv::Handle profile) {
  CHECK(profile == kOursByName);
  if (driver.delete_error != 0) return driver.delete_error;
  driver.ours = false;
  driver.owned_application = false;
  ++driver.deletes;
  return 0;
}
i32 add(nv::Session, nv::Handle profile, nv::Application* app) {
  CHECK(profile == kOursByName);
  CHECK(app->version == (sizeof(nv::Application) | 0x10000));
  CHECK(whole(app->app_name, u"larp.exe"));
  CHECK(whole(app->friendly_name, u"larp.exe"));
  CHECK(whole(app->launcher, u""));
  CHECK(app->is_predefined == 0);
  if (driver.add_error != 0) return driver.add_error;
  ++driver.adds;
  driver.owned_application = true;
  return 0;
}
i32 find_app(nv::Session, const char16_t* name, nv::Handle* profile, nv::Application* app) {
  CHECK(app->version == (sizeof(nv::Application) | 0x10000));
  usize len = 0;
  while (len < nv::kUnicodeLen && name[len] != 0) ++len;
  const std::u16string key(name, len);
  CHECK(whole(name, key));
  driver.lookups.push_back(key);
  const auto matched = [&](nv::Handle handle, std::u16string_view app_name) {
    *profile = handle;
    std::memcpy(app->app_name, app_name.data(), app_name.size() * sizeof(char16_t));
    return 0;
  };
  if (const auto found = driver.apps.find(key); found != driver.apps.end()) {
    if (found->second.code != 0) return found->second.code;
    if (found->second.profile == nullptr) return nv::kExecutableNotFound;
    return matched(found->second.profile, found->second.app);
  }
  CHECK(key == u"larp.exe");
  if (driver.foreign) return matched(kOther, u"larp.exe");
  if (driver.owned_application) return matched(kOursByApp, u"larp.exe");
  if (driver.scribble_missing_app) std::memset(app, 0xAB, sizeof *app);
  return nv::kExecutableNotFound;
}
i32 set(nv::Session, nv::Handle profile, nv::Setting* setting) {
  CHECK(setting->version == (sizeof(nv::Setting) | 0x10000));
  CHECK(setting->id == nv::kShaderHeapSetting);
  CHECK(setting->kind == 0);
  CHECK(whole(setting->name, u""));
  if (driver.set_error != 0) return driver.set_error;
  ++driver.sets;
  u32 bytes = 0;
  std::memcpy(&bytes, setting->current, 4);
  driver.heaps[profile] = bytes;
  return 0;
}
i32 get(nv::Session, nv::Handle profile, u32 id, nv::Setting* setting) {
  CHECK(id == nv::kShaderHeapSetting);
  CHECK(setting->version == (sizeof(nv::Setting) | 0x10000));
  const auto found = driver.heaps.find(profile);
  if (found == driver.heaps.end()) return nv::kSettingNotFound;
  std::memcpy(setting->current, &found->second, 4);
  return 0;
}
i32 info(nv::Session, nv::Handle profile, nv::Profile* out) {
  CHECK(out->version == (sizeof(nv::Profile) | 0x10000));
  const std::u16string_view name = profile == kOther         ? std::u16string_view(u"Existing game")
                                   : profile == kPathProfile ? std::u16string_view(u"Game by path")
                                                             : kOurs;
  std::memcpy(out->name, name.data(), name.size() * sizeof(char16_t));
  return 0;
}

const nv::Api kApi{create, destroy, load, save, find, make, del, add, find_app, set, get, info};
const std::vector<std::string> kNames{"larp.exe"};
const std::vector<std::string> kNoExtra;

bool has(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

}  // namespace

// nvprofile.rs `a_refused_write_asks_for_an_administrator_prompt`.
TEST(nvprofile_a_refused_write_asks_for_an_administrator_prompt) {
  const std::string refused = nv::write_failed("NvAPI_DRS_SetSetting", nv::kInvalidUserPrivilege);
  CHECK(has(refused, "administrator prompt"));
  CHECK(refused.starts_with("NvAPI_DRS_SetSetting"));
  CHECK(nv::write_failed("NvAPI_DRS_SetSetting", nv::kSettingNotFound) == "NvAPI_DRS_SetSetting failed (-160)");
}

TEST(nvprofile_executable_names) {
  const std::vector<std::string> extra{"C:/games/LARP.EXE", "D:\\games\\game", " game.exe ", "", " / "};
  CHECK(nv::exe_names("neo.exe", extra) == std::vector<std::string>({"larp.exe", "neo.exe", "game.exe"}));
  CHECK(nv::exe_names(std::nullopt, {}) == std::vector<std::string>({"larp.exe"}));
  CHECK(nv::exe_names("Larp.exe", {}) == std::vector<std::string>({"larp.exe"}));
}

TEST(nvprofile_install_makes_the_profile_and_saves) {
  driver = {};
  std::string out;
  REQUIRE(nv::install(kApi, 2048, kNames, out).has_value());
  CHECK(driver.heaps[kOursByName] == 0x8000'0000u);
  CHECK(driver.creates == 1 && driver.adds == 1 && driver.saves == 1);
  CHECK(driver.sessions == 1 && driver.destroys == 1);
  CHECK(out == "larp.exe: added to \"Larp (shader heap)\"\n"
               "shader heap set to 2048 MiB. Start the game again for it to apply; `larp nv-profile --remove` takes "
               "it away.\n");
}

TEST(nvprofile_install_sets_the_heap_in_another_programs_profile_and_says_so) {
  driver = {};
  driver.ours = true;
  driver.foreign = true;
  std::string out;
  REQUIRE(nv::install(kApi, 1024, kNames, out).has_value());
  CHECK(driver.heaps[kOther] == 0x4000'0000u && driver.heaps[kOursByName] == 0x4000'0000u);
  CHECK(driver.creates == 0 && driver.adds == 0 && driver.saves == 1);
  CHECK(has(out, "larp.exe: is in the profile \"Existing game\"; the shader heap is set there (remove will not undo "
                 "that one)\n"));
}

// Ours is told by its name: the application's search gives another handle
// than the search by name did.
TEST(nvprofile_install_again_knows_its_own_profile_by_name) {
  driver = {};
  std::string out;
  REQUIRE(nv::install(kApi, 1024, kNames, out).has_value());
  out.clear();
  REQUIRE(nv::install(kApi, 2048, kNames, out).has_value());
  CHECK(driver.creates == 1 && driver.adds == 1 && driver.saves == 2);
  CHECK(driver.heaps[kOursByName] == 0x8000'0000u);
  // Not set a second time through the application's handle.
  CHECK(!driver.heaps.contains(kOursByApp));
  CHECK(has(out, "larp.exe: already in \"Larp (shader heap)\"\n"));
}

TEST(nvprofile_status_only_reads) {
  driver = {};
  driver.foreign = true;
  driver.heaps[kOther] = 0x8000'0000u;
  std::string out, warn;
  REQUIRE(nv::status(kApi, "larp.exe", kNoExtra, out, warn).has_value());
  CHECK(out == "larp.exe: profile \"Existing game\", matched application \"larp.exe\" (lookup \"larp.exe\"), shader "
               "heap 2048 MiB (0x80000000)\n");
  CHECK(warn.empty());
  CHECK(driver.creates == 0 && driver.adds == 0 && driver.sets == 0 && driver.deletes == 0 && driver.saves == 0);
  CHECK(driver.destroys == 1);
}

TEST(nvprofile_status_of_no_profile_and_of_no_setting) {
  driver = {};
  std::string out, warn;
  REQUIRE(nv::status(kApi, "larp.exe", kNoExtra, out, warn).has_value());
  CHECK(out == "larp.exe: in no profile, shader heap not set (the driver's 512 MiB); lookup \"larp.exe\"\n");
  driver = {};
  driver.foreign = true;
  out.clear();
  REQUIRE(nv::status(kApi, "larp.exe", kNoExtra, out, warn).has_value());
  CHECK(out == "larp.exe: profile \"Existing game\", matched application \"larp.exe\" (lookup \"larp.exe\"), shader "
               "heap not set (the driver's 512 MiB)\n");
  CHECK(warn.empty());
  CHECK(driver.heaps.empty() && driver.saves == 0);
}

// main.rs's read at the start (`startup_heap`), its log line
// (settings/extra.rs `heap_line`) and the advisor's first check.
TEST(nvprofile_the_start_reads_the_heap_and_never_writes) {
  const auto read = [](std::string_view own) {
    std::string out, warn;
    const nv::StartHeap heap = nv::startup_heap(kApi, std::string(own), out, warn);
    CHECK(warn.empty());
    return heap.read;
  };
  driver = {};
  CHECK(read("larp.exe") == nv::HeapRead(std::optional<u32>()));
  driver.foreign = true;
  CHECK(read("larp.exe") == nv::HeapRead(std::optional<u32>()));
  driver.heaps[kOther] = 0x8000'0000u;
  CHECK(read("larp.exe") == nv::HeapRead(std::optional<u32>(2048)));
  CHECK(driver.creates == 0 && driver.adds == 0 && driver.sets == 0 && driver.deletes == 0 && driver.saves == 0);
  CHECK(driver.sessions == driver.destroys && driver.sessions == 3);
  // No driver, or one that refuses: nothing read, and nothing said.
  driver = {};
  driver.session_error = -1;
  CHECK(!read("larp.exe").has_value());
  driver = {};
  driver.load_error = -1;
  CHECK(!read("larp.exe").has_value());
  CHECK(driver.destroys == 1);
}

TEST(nvprofile_the_starts_log_line_and_advice) {
  CHECK(!nv::heap_line(std::nullopt).has_value());
  CHECK(nv::heap_line(nv::HeapRead(std::optional<u32>())) ==
        "shader heap: 512 MiB, the driver's default");
  CHECK(nv::heap_line(nv::HeapRead(std::optional<u32>(2048))) == "shader heap: 2048 MiB, from the driver profile");
  // advisor.rs: said for the default and for less than 1024 MiB, not without a driver.
  CHECK(nv::heap_advice(std::nullopt, std::nullopt).empty());
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>(1024)), std::nullopt).empty());
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>(2048)), std::nullopt).empty());
  const std::string advice = nv::heap_advice(nv::HeapRead(std::optional<u32>()), std::nullopt);
  CHECK(has(advice, "[advisor] NVIDIA shader heap is at default 512 MiB") && has(advice, "nv-profile --mb 2048\n"));
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>(512)), std::nullopt) == advice);
  // `LARP_NO_ADVISOR=1`, trimmed; another value does not silence it.
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>()), " 1 ").empty());
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>()), "0") == advice);
  CHECK(nv::heap_advice(nv::HeapRead(std::optional<u32>()), "") == advice);
}

TEST(nvprofile_remove_takes_only_our_profile_and_once) {
  driver = {};
  driver.ours = true;
  driver.foreign = true;
  std::string out;
  REQUIRE(nv::remove(kApi, out).has_value());
  CHECK(driver.deletes == 1 && driver.saves == 1 && driver.heaps.empty());
  CHECK(out == "removed the profile \"Larp (shader heap)\"; the driver's own settings apply again\n");
  out.clear();
  REQUIRE(nv::remove(kApi, out).has_value());
  CHECK(driver.deletes == 1 && driver.saves == 1);
  CHECK(out == "there is no profile \"Larp (shader heap)\": nothing to remove\n");
  CHECK(driver.sessions == 2 && driver.destroys == 2);
}

TEST(nvprofile_an_error_gives_the_session_back_and_saves_nothing) {
  std::string out;
  driver = {};
  driver.session_error = -6;
  std::string warn;
  auto done = nv::status(kApi, "larp.exe", kNoExtra, out, warn);
  REQUIRE(!done.has_value());
  CHECK(done.error() == "NvAPI_DRS_CreateSession failed (-6)");
  CHECK(driver.destroys == 0);

  driver = {};
  driver.load_error = -1;
  done = nv::status(kApi, "larp.exe", kNoExtra, out, warn);
  REQUIRE(!done.has_value());
  CHECK(done.error() == "NvAPI_DRS_LoadSettings failed (-1)");
  CHECK(driver.destroys == 1 && driver.saves == 0);

  driver = {};
  driver.set_error = -42;
  done = nv::install(kApi, 1024, kNames, out);
  REQUIRE(!done.has_value());
  CHECK(done.error() == "NvAPI_DRS_SetSetting failed (-42)");
  CHECK(driver.destroys == 1 && driver.saves == 0);

  // A size that is not offered: the driver is not asked at all.
  driver = {};
  done = nv::install(kApi, 512, kNames, out);
  REQUIRE(!done.has_value());
  CHECK(done.error() == "--mb 512: use 1024 or 2048");
  CHECK(driver.sessions == 0 && driver.creates == 0);
  CHECK(out.empty());
}

// The driver refuses outside an administrator prompt at whichever write
// comes first: each says how to go on.
TEST(nvprofile_every_refused_write_asks_for_an_administrator_prompt) {
  struct Case {
    i32 Driver::*error;
    std::string_view call;
    bool remove;
  };
  const Case cases[] = {
      {&Driver::create_error, "NvAPI_DRS_CreateProfile", false},
      {&Driver::set_error, "NvAPI_DRS_SetSetting", false},
      {&Driver::add_error, "NvAPI_DRS_CreateApplication(larp.exe)", false},
      {&Driver::save_error, "NvAPI_DRS_SaveSettings", false},
      {&Driver::delete_error, "NvAPI_DRS_DeleteProfile", true},
      {&Driver::save_error, "NvAPI_DRS_SaveSettings", true},
  };
  for (const Case& c : cases) {
    driver = {};
    driver.ours = c.remove;
    driver.*c.error = nv::kInvalidUserPrivilege;
    std::string out;
    const auto done = c.remove ? nv::remove(kApi, out) : nv::install(kApi, 1024, kNames, out);
    REQUIRE(!done.has_value());
    CHECK(done.error().starts_with(c.call));
    CHECK(has(done.error(), "(-137)") && has(done.error(), "administrator prompt"));
    CHECK(driver.destroys == 1);
    // Nothing says the heap was set or the profile removed.
    CHECK(!has(out, "shader heap set") && !has(out, "removed"));
  }
}

TEST(nvprofile_a_search_that_found_nothing_leaves_no_rubbish_in_what_is_added) {
  driver = {};
  driver.scribble_missing_app = true;
  std::string out;
  REQUIRE(nv::install(kApi, 1024, kNames, out).has_value());
  CHECK(driver.adds == 1 && driver.saves == 1);
}

// larp #4313: the driver is asked for a full path (NvAPI promises the
// profile used at launch only for one) or a bare name, never a relative path,
// a device's, or a key without room for its terminating zero
// (`driver_keys_use_dos_and_unc_paths_without_verbatim_prefixes`,
// `a_driver_key_needs_room_for_its_utf16_terminator`).
TEST(nvprofile_lookup_keys_are_full_paths_or_bare_names) {
  const std::pair<std::string_view, std::string_view> keys[] = {
      {"\\\\?\\C:\\Games \xC3\xBC\\larp.exe", "C:\\Games \xC3\xBC\\larp.exe"},
      {"C:/Games \xC3\xBC/larp.exe", "C:\\Games \xC3\xBC\\larp.exe"},
      {"\\\\?\\UNC\\server\\share\\larp.exe", "\\\\server\\share\\larp.exe"},
      {"//server/share/larp.exe", "\\\\server\\share\\larp.exe"},
      {"runner", "runner.exe"},
      {"Larp.EXE", "Larp.EXE"},
      // A share with no file is a full path to the Rust's Path; a verbatim
      // UNC prefix needs no share there.
      {"\\\\server\\share", "\\\\server\\share"},
      {"\\\\?\\UNC\\server", "\\\\server"},
  };
  for (const auto& [in, want] : keys) {
    const auto key = nv::lookup_name(in);
    REQUIRE(key.has_value());
    CHECK(*key == want);
  }
  using namespace std::string_view_literals;
  for (const std::string_view bad : {"C:larp.exe"sv, "C:"sv, "\\Games\\larp.exe"sv, "Games\\larp.exe"sv,
                                     "\\\\.\\pipe\\larp"sv, "\\\\?\\GLOBALROOT\\Device\\larp"sv,
                                     "\\\\?\\C:\\Games.\\larp.exe"sv, "\\\\?\\C:\\Games \\larp.exe"sv,
                                     "foo\0bar.exe"sv, ""sv, "."sv, "\xFF.exe"sv,
                                     // A UNC path without its server or its share is only a root.
                                     "\\\\"sv, "\\\\server"sv, "\\\\server\\"sv, "\\\\\\share\\x.exe"sv,
                                     "\\\\server\\\\x.exe"sv})
    CHECK(!nv::lookup_name(bad).has_value());
  // 2047 UTF-16 units fit with the zero after them (the crab is two); 2048 do not.
  const std::string fits = "C:\\" + std::string(2038, 'a') + "\xF0\x9F\xA6\x80.exe";
  CHECK(nv::lookup_name(fits) == fits);
  CHECK(!nv::lookup_name(fits + "x").has_value());
}

// `status_distinguishes_two_installations_from_the_bare_name`: two copies
// with one name are two keys for status; `--mb` still writes the bare name.
TEST(nvprofile_status_names_keep_the_folders) {
  const std::string own = "C:\\Games\\larp.exe";
  const std::vector<std::string> extra{"D:\\Games\\larp.exe", "larp.exe", "c:/games/LARP.EXE"};
  const auto names = nv::status_names(own, extra);
  REQUIRE(names.has_value());
  CHECK(*names == std::vector<std::string>({own, "D:\\Games\\larp.exe", "larp.exe"}));
  CHECK(nv::exe_names(own, extra) == std::vector<std::string>({"larp.exe"}));
  CHECK(!nv::status_names(own, std::vector<std::string>{"\\\\.\\pipe\\larp"}).has_value());
  // status refuses such an `--exe` before it opens a session of the driver's.
  driver = {};
  std::string out, warn;
  const auto refused = nv::status(kApi, own, std::vector<std::string>{"\\\\.\\pipe\\larp"}, out, warn);
  REQUIRE(!refused.has_value());
  CHECK(refused.error() == "not a DOS or UNC executable path");
  CHECK(driver.sessions == 0 && out.empty() && warn.empty());
}

// `the_effective_match_is_not_replaced_by_the_install_targets_match`.
TEST(nvprofile_the_paths_match_is_kept_whatever_the_bare_name_matches) {
  const std::string path = "C:\\Games\\larp.exe";
  const auto handle = [](usize id) { return reinterpret_cast<nv::Handle>(id); };
  struct Case {
    usize path, bare;
    bool same;
  };
  for (const Case c : {Case{1, 2, false}, Case{2, 1, false}, Case{1, 1, true}, Case{0, 1, false}, Case{1, 0, false},
                       Case{0, 0, true}}) {
    const auto found = nv::effective_application(
        path, [&](std::string_view key) -> std::expected<std::optional<nv::MatchedApp>, std::string> {
          const usize id = key == path ? c.path : c.bare;
          if (key != path) CHECK(key == "larp.exe");
          if (id == 0) return std::optional<nv::MatchedApp>();
          return std::optional<nv::MatchedApp>(nv::MatchedApp{handle(id), std::string(key)});
        });
    REQUIRE(found.has_value());
    CHECK(found->first.has_value() == (c.path != 0));
    if (found->first) CHECK(found->first->name == path && found->first->profile == handle(c.path));
    CHECK(found->second == c.same);
  }
  // A failed search of the bare name (ambiguous) keeps the path's match, not the same profile.
  const auto ambiguous = nv::effective_application(
      path, [&](std::string_view key) -> std::expected<std::optional<nv::MatchedApp>, std::string> {
        if (key == path) return std::optional<nv::MatchedApp>(nv::MatchedApp{handle(1), path});
        return std::unexpected<std::string>("ambiguous basename");
      });
  REQUIRE(ambiguous.has_value());
  CHECK(ambiguous->first->name == path && !ambiguous->second);
  // A failed search of the path itself is the error.
  const nv::FindApp refused = [](std::string_view) -> std::expected<std::optional<nv::MatchedApp>, std::string> {
    return std::unexpected<std::string>("refused");
  };
  CHECK(!nv::effective_application(path, refused).has_value());
  // A bare key is asked for once.
  int asked = 0;
  const auto bare = nv::effective_application(
      "larp.exe", [&](std::string_view) -> std::expected<std::optional<nv::MatchedApp>, std::string> {
        ++asked;
        return std::optional<nv::MatchedApp>();
      });
  CHECK(bare.has_value() && bare->second && asked == 1);
}

// larp #3281's case: a profile names the game by its full path, so the driver
// applies that one, while the bare name is in ours with 2048 MiB. Asked by the
// bare name the heap read 2048 MiB and nothing was said; now status and the
// start read the profile that applies, say the bare name's is another, and
// the advisor does not prescribe `--mb`, which would not change it.
TEST(nvprofile_a_profile_by_path_is_the_one_read) {
  const std::string own = "C:\\Games\\larp.exe";
  const auto shadowed = [] {
    driver = {};
    driver.apps[u"C:\\Games\\larp.exe"] = {kPathProfile, u"C:\\Games\\larp.exe"};
    driver.apps[u"larp.exe"] = {kOursByApp, u"larp.exe"};
    driver.heaps[kOursByApp] = 0x8000'0000u;
  };
  shadowed();
  std::string out, warn;
  REQUIRE(nv::status(kApi, own, kNoExtra, out, warn).has_value());
  CHECK(out == "C:\\Games\\larp.exe: profile \"Game by path\", matched application \"C:\\Games\\larp.exe\" (lookup "
               "\"C:\\Games\\larp.exe\"), shader heap not set (the driver's 512 MiB)\n");
  CHECK(warn == "C:\\Games\\larp.exe: the basename lookup did not identify the same profile. `nv-profile --mb` uses "
                "basenames; check the application's path in NVIDIA Profile Inspector instead.\n");
  CHECK(driver.lookups == std::vector<std::u16string>({u"C:\\Games\\larp.exe", u"larp.exe"}));
  CHECK(driver.sets == 0 && driver.saves == 0);

  shadowed();
  out.clear();
  warn.clear();
  const nv::StartHeap heap = nv::startup_heap(kApi, own, out, warn);
  CHECK(heap.read == nv::HeapRead(std::optional<u32>()));
  CHECK(!heap.same_profile);
  CHECK(out.starts_with("nvidia         effective application: profile \"Game by path\""));
  CHECK(has(warn, "did not identify the same profile"));
  CHECK(nv::heap_line(heap.read) == "shader heap: 512 MiB, the driver's default");
  CHECK(nv::heap_advice(heap, std::nullopt).empty());

  // The usual case: the path's match is ours, as the bare name's. Said under the bare name.
  driver = {};
  driver.apps[u"C:\\Games\\larp.exe"] = {kOursByApp, u"larp.exe"};
  driver.apps[u"larp.exe"] = {kOursByApp, u"larp.exe"};
  driver.heaps[kOursByApp] = 0x8000'0000u;
  out.clear();
  warn.clear();
  REQUIRE(nv::status(kApi, own, kNoExtra, out, warn).has_value());
  CHECK(out == "larp.exe: profile \"Larp (shader heap)\", matched application \"larp.exe\" (lookup "
               "\"C:\\Games\\larp.exe\"), shader heap 2048 MiB (0x80000000)\n");
  CHECK(warn.empty());
  out.clear();
  const nv::StartHeap ours = nv::startup_heap(kApi, own, out, warn);
  CHECK(ours.read == nv::HeapRead(std::optional<u32>(2048)) && ours.same_profile && warn.empty());
  CHECK(out == "nvidia         effective application: profile \"Larp (shader heap)\", matched application "
               "\"larp.exe\" (lookup \"C:\\Games\\larp.exe\"), shader heap 2048 MiB (0x80000000)\n");
  // Same profile at the default: the advice is given.
  driver.heaps.clear();
  out.clear();
  const nv::StartHeap low = nv::startup_heap(kApi, own, out, warn);
  CHECK(low.same_profile && has(nv::heap_advice(low, std::nullopt), "nv-profile --mb 2048"));
}

// The path in no profile while the bare name is in ours: the path's answer
// is the one said (the driver's 512 MiB), under the path, with the warning,
// and the start gives no advice to run `--mb`.
TEST(nvprofile_a_path_in_no_profile_is_not_read_as_the_bare_names) {
  const std::string own = "C:\\Games\\larp.exe";
  const auto missed = [] {
    driver = {};
    driver.apps[u"C:\\Games\\larp.exe"] = {};
    driver.apps[u"larp.exe"] = {kOursByApp, u"larp.exe"};
    driver.heaps[kOursByApp] = 0x8000'0000u;
  };
  missed();
  std::string out, warn;
  REQUIRE(nv::status(kApi, own, kNoExtra, out, warn).has_value());
  CHECK(out == "C:\\Games\\larp.exe: in no profile, shader heap not set (the driver's 512 MiB); lookup "
               "\"C:\\Games\\larp.exe\"\n");
  CHECK(has(warn, "C:\\Games\\larp.exe: the basename lookup did not identify the same profile."));
  missed();
  out.clear();
  warn.clear();
  const nv::StartHeap heap = nv::startup_heap(kApi, own, out, warn);
  CHECK(heap.read == nv::HeapRead(std::optional<u32>()) && !heap.same_profile);
  CHECK(out == "nvidia         effective application: in no profile, shader heap not set (the driver's 512 MiB); "
               "lookup \"C:\\Games\\larp.exe\"\n");
  CHECK(nv::heap_advice(heap, std::nullopt).empty());
  CHECK(driver.sets == 0 && driver.saves == 0);
}

// The start says when it could not read the heap, and reads nothing then.
TEST(nvprofile_the_start_says_an_unknown_heap) {
  driver = {};
  std::string out, warn;
  nv::StartHeap heap = nv::startup_heap(kApi, std::unexpected<std::string>("executable path is not valid Unicode"),
                                        out, warn);
  CHECK(!heap.read.has_value());
  CHECK(warn == "nvidia         effective shader heap unknown: executable path is not valid Unicode\n");
  driver = {};
  driver.apps[u"C:\\Games\\larp.exe"] = {nullptr, u"", -5};
  out.clear();
  warn.clear();
  heap = nv::startup_heap(kApi, std::string("C:\\Games\\larp.exe"), out, warn);
  CHECK(!heap.read.has_value() && out.empty());
  CHECK(warn == "nvidia         effective shader heap unknown: NvAPI_DRS_FindApplicationByName(C:\\Games\\larp.exe) "
                "failed (-5)\n");
  CHECK(driver.sessions == 1 && driver.destroys == 1);
}

// main.rs `nv_profile_remove_rejects_install_and_executable_arguments`, and the options' spelling.
TEST(nvprofile_command_line) {
  const auto parse_of = [](std::vector<std::string> args) { return parse(args); };
  auto cli = parse_of({"nv-profile"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::NvProfile && !cli->nv_profile.mb && !cli->nv_profile.remove &&
        cli->nv_profile.exes.empty());
  cli = parse_of({"nv-profile", "--mb=2048", "--exe", "foo", "--exe=bar"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::NvProfile && cli->nv_profile.mb == 2048u && !cli->nv_profile.remove);
  CHECK(cli->nv_profile.exes == std::vector<std::string>({"foo", "bar"}));
  cli = parse_of({"nv-profile", "--remove"});
  REQUIRE(cli.has_value());
  CHECK(cli->nv_profile.remove && !cli->nv_profile.mb);
  CHECK(parse_of({"nv-profile", "--mb", "1024", "--exe", "other.exe"}).has_value());
  // `--remove` with `--mb` or `--exe`, in either order.
  for (const char* option : {"--mb", "--exe"}) {
    const char* const value = std::string_view(option) == "--mb" ? "1024" : "other.exe";
    for (const auto& args : {std::vector<std::string>{"nv-profile", "--remove", option, value},
                             std::vector<std::string>{"nv-profile", option, value, "--remove"}}) {
      const auto refused = parse(args);
      REQUIRE(!refused.has_value());
      CHECK(has(refused.error(), "'--remove' cannot be used with"));
    }
  }
  // Any number is taken here; `install` says which sizes there are.
  cli = parse_of({"nv-profile", "--mb", "512"});
  CHECK(cli.has_value() && cli->nv_profile.mb == 512u);
  CHECK(!parse_of({"nv-profile", "--mb", "4294967296"}).has_value());
  CHECK(!parse_of({"nv-profile", "--mb", "big"}).has_value());
  CHECK(!parse_of({"nv-profile", "--mb"}).has_value());
  CHECK(!parse_of({"nv-profile", "--exe"}).has_value());
  CHECK(!parse_of({"nv-profile", "--remove=true"}).has_value());
  CHECK(!parse_of({"nv-profile", "--remove", "--remove"}).has_value());
  CHECK(!parse_of({"nv-profile", "--mb", "1024", "--mb", "2048"}).has_value());
  CHECK(!parse_of({"nv-profile", "larp.exe"}).has_value());
  CHECK(!parse_of({"nv-profile", "--size", "1024"}).has_value());
  CHECK(parse_of({"nv-profile", "--help"})->command == Command::Help);
}
