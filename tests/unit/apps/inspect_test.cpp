// apps/larp inspect.h: `larp inspect` (inspect.rs at 06c7b857). The text is
// the Rust's, line for line, on images made here (the cases of
// larpcity-neo#20: the identity and the PDB key, the flags' names, stripped
// relocations, symbols listed only when asked), and the command line is
// clap's.
#include <array>
#include <string>
#include <vector>

#include "check.h"
#include "../../../apps/larp/cli.h"
#include "../../../apps/larp/inspect.h"

using namespace larp;
namespace inspect = larp::app::inspect;

namespace {

// BLAKE3 of no bytes.
constexpr std::string_view kEmpty = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262";

}  // namespace

TEST(inspect_summary_is_the_rusts_text) {
  const pe::Section sections[] = {
      {".text", 0x1000, 0x123, 0x400, 0x200, 0x6000'0020},
      {".rdata12", 0x2000, 0x40, 0, 0, 0x4000'0040},
  };
  const pe::ImportEntry kernel[] = {{{false, 7, "CreateFileW"}, 0x3000}, {{true, 42, {}}, 0x3008}};
  const pe::ImportEntry late[] = {{{false, 0, "Sleep"}, 0x3010}};
  const pe::ImportModule modules[] = {{"kernel32.dll", kernel, false}, {"delayed.dll", late, true}};
  const pe::Export exports[] = {{"Exported", 1, 0x1234, {}}, {{}, 2, 0, "other.Target"}};
  const u64 callbacks[] = {0x1'4000'1000, 0x1'4000'1010};
  pe::ImageInfo info;
  info.characteristics = 0x22;
  info.image_base = 0x1'4000'0000;
  info.size_of_image = 0x2000;
  info.entry_rva = 0x1000;
  info.subsystem = 3;
  // (0x8000, terminal server aware, has no name in the list)
  info.dll_characteristics = 0x8160;
  info.stack_reserve = 0x10'0000;
  info.stack_commit = 0x1000;
  info.dirs[pe::kDirBaseReloc] = {0x3000, 12};
  // (an address without a size is no table)
  info.dirs[pe::kDirException] = {0x4000, 0};
  info.dirs[pe::kDirLoadConfig] = {0x5000, 0x140};
  info.sections = sections;
  info.imports = modules;
  info.exports = exports;
  info.tls = pe::Tls{.directory_rva = 0x2000, .callback_vas = callbacks};
  pe::CodeView cv{};
  for (u8 i = 0; i < 16; ++i) cv.guid[i] = i;
  cv.age = 10;
  cv.pdb = "fixture.pdb";
  info.codeview = cv;

  const std::string head =
      "file           C:\\made\\fixture.exe\n"
      "blake3         " + std::string(kEmpty) + "\n"
      // The GUID's first three fields in Windows' byte order, the rest as written, then the age.
      "pdb            fixture.pdb  (key 030201000504070608090A0B0C0D0E0FA)\n"
      "kind           exe\n"
      "subsystem      3 (windows-cui)\n"
      "image base     0x140000000  size 0x2000\n"
      "entry rva      0x1000\n"
      "stack          reserve 0x100000 commit 0x1000\n"
      "dll flags      0x8160  (high-entropy-va, dynamic-base, nx)\n"
      "relocations    yes   exception table no   load config yes\n"
      "tls            2 callback(s)\n"
      "\n"
      "sections\n"
      "  .text    rva 0x00001000 vsize 0x00000123 raw 0x00000200 flags 0x60000020\n"
      "  .rdata12 rva 0x00002000 vsize 0x00000040 raw 0x00000000 flags 0x40000040\n"
      "\n"
      // The delay-load DLL and its function are not in the count.
      "imports        2 functions from 1 DLLs\n"
      "  kernel32.dll                                         2\n";
  CHECK(inspect::summary(info, {}, "C:\\made\\fixture.exe", false, false) ==
        head +
            "\n"
            "delay-load imports\n"
            "  delayed.dll                                          1\n"
            "\n"
            "exports        2\n");
  CHECK(inspect::summary(info, {}, "C:\\made\\fixture.exe", true, true) ==
        head +
            "      CreateFileW\n"
            "      #42\n"
            "\n"
            "delay-load imports\n"
            "  delayed.dll                                          1\n"
            "      Sleep\n"
            "\n"
            "exports        2\n"
            "      1  Exported  0x1234\n"
            "      2  (by ordinal) -> other.Target\n");
}

TEST(inspect_summary_of_a_bare_dll) {
  pe::ImageInfo info;
  // A DLL whose relocations were stripped: the table that is still named does not count.
  info.characteristics = 0x2001;
  info.subsystem = 14;
  info.dirs[pe::kDirBaseReloc] = {0x1000, 12};
  const std::array<u8, 3> bytes = {'a', 'b', 'c'};
  CHECK(inspect::summary(info, bytes, "x.dll", true, true) ==
        "file           x.dll\n"
        "blake3         6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85\n"
        "kind           dll\n"
        "subsystem      14 (xbox)\n"
        "image base     0x0  size 0x0\n"
        "entry rva      0x0\n"
        "stack          reserve 0x0 commit 0x0\n"
        "dll flags      0x0000\n"
        "relocations    no   exception table no   load config no\n"
        "\n"
        "sections\n"
        "\n"
        "imports        0 functions from 0 DLLs\n"
        "\n"
        "exports        0\n");
  info.subsystem = 17;
  CHECK(inspect::summary(info, bytes, "x.dll", false, false).contains("subsystem      17 (xbox-code-catalog)\n"));
  info.subsystem = 2;
  CHECK(inspect::summary(info, bytes, "x.dll", false, false).contains("subsystem      2 (windows-gui)\n"));
  info.subsystem = 1;
  CHECK(inspect::summary(info, bytes, "x.dll", false, false).contains("subsystem      1 (other)\n"));
  info.dll_characteristics = 0x50e0;
  CHECK(inspect::summary(info, bytes, "x.dll", false, false)
            .contains("dll flags      0x50e0  (high-entropy-va, dynamic-base, force-integrity, appcontainer, cfg)\n"));
}

TEST(inspect_command_line) {
  using namespace larp::app;
  const auto parse_of = [](std::vector<std::string> args) { return parse(args); };
  const auto error_of = [&](std::vector<std::string> args) {
    const auto cli = parse_of(std::move(args));
    return cli ? std::string("taken") : cli.error();
  };
  auto cli = parse_of({"inspect", "game.exe"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::Inspect && (cli->inspect == InspectArgs{"game.exe", false, false}));
  cli = parse_of({"inspect", "--exports", "a.dll", "--imports"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::Inspect && (cli->inspect == InspectArgs{"a.dll", true, true}));
  // After `--` everything is the file; `-` alone is one too.
  cli = parse_of({"inspect", "--imports", "--", "--exports"});
  REQUIRE(cli.has_value());
  CHECK((cli->inspect == InspectArgs{"--exports", true, false}));
  CHECK(parse_of({"inspect", "-"})->inspect.file == "-");
  // The global `--lang` among its arguments.
  cli = parse_of({"inspect", "--lang", "de", "a.dll"});
  CHECK(cli.has_value() && cli->command == Command::Inspect && cli->lang == "de" && cli->inspect.file == "a.dll");
  CHECK(parse_of({"inspect", "--help"})->command == Command::Help);
  CHECK(parse_of({"inspect", "a.dll", "-h"})->command == Command::Help);

  CHECK(error_of({"inspect"}) == "error: the following required arguments were not provided:\n  <FILE>");
  CHECK(error_of({"inspect", "--imports"}) == "error: the following required arguments were not provided:\n  <FILE>");
  CHECK(error_of({"inspect", "a.dll", "b.dll"}) == "error: unexpected argument 'b.dll' found");
  CHECK(error_of({"inspect", "a.dll", "--imports", "--imports"}) ==
        "error: the argument '--imports' cannot be used multiple times");
  CHECK(error_of({"inspect", "--exports=true", "a.dll"}) ==
        "error: unexpected value 'true' for '--exports' found; no more were expected");
  CHECK(error_of({"inspect", "--bogus", "a.dll"}) == "error: unexpected argument '--bogus' found");
  CHECK(error_of({"inspect", "-x", "a.dll"}) == "error: unexpected argument '-x' found");
}
