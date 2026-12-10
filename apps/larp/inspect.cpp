// See inspect.h. The lines are inspect.rs's `println!`s, format for format.
#include "inspect.h"

#include <array>
#include <cstdio>
#include <format>
#include <iterator>
#include <utility>

#include <windows.h>

#include "larp/core/arena.h"
#include "larp/core/hash.h"
#include "larp/core/platform.h"

namespace larp::app::inspect {

namespace {

// larp-pe `ImageInfo::subsystem_name`.
std::string_view subsystem_name(u16 subsystem) noexcept {
  switch (subsystem) {
    case 2: return "windows-gui";
    case 3: return "windows-cui";
    case 14: return "xbox";
    case 17: return "xbox-code-catalog";
    default: return "other";
  }
}

// Windows' text for an error code, as Rust's `io::Error` shows it.
std::string os_error(u32 code) {
  wchar_t wide[512];
  DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, wide, 512,
                           nullptr);
  while (n > 0 && (wide[n - 1] == L'\r' || wide[n - 1] == L'\n' || wide[n - 1] == L' ')) --n;
  char text[1536];
  const int len = WideCharToMultiByte(CP_UTF8, 0, wide, static_cast<int>(n), text, sizeof text, nullptr, nullptr);
  return std::format("{} (os error {})", len > 0 ? std::string_view(text, static_cast<usize>(len)) : "OS Error", code);
}

}  // namespace

std::string summary(const pe::ImageInfo& info, std::span<const u8> file, std::string_view shown, bool list_imports,
                    bool list_exports) {
  std::string out;
  const auto put = [&out]<class... A>(std::format_string<A...> text, A&&... a) {
    std::format_to(std::back_inserter(out), text, std::forward<A>(a)...);
  };
  put("file           {}\n", shown);
  out += "blake3         ";
  for (const u8 b : blake3_256(file)) put("{:02x}", b);
  out += '\n';
  if (info.codeview) {
    // larp-pe `CodeViewInfo::symbol_key`: the GUID in Windows' byte order, then the age.
    const std::array<u8, 16>& g = info.codeview->guid;
    put("pdb            {}  (key {:08X}{:04X}{:04X}", info.codeview->pdb,
        u32{g[0]} | u32{g[1]} << 8 | u32{g[2]} << 16 | u32{g[3]} << 24, u32{g[4]} | u32{g[5]} << 8,
        u32{g[6]} | u32{g[7]} << 8);
    for (usize i = 8; i < 16; ++i) put("{:02X}", g[i]);
    put("{:X})\n", info.codeview->age);
  }
  put("kind           {}\n", info.is_dll() ? "dll" : "exe");
  put("subsystem      {} ({})\n", info.subsystem, subsystem_name(info.subsystem));
  put("image base     {:#x}  size {:#x}\n", info.image_base, info.size_of_image);
  put("entry rva      {:#x}\n", info.entry_rva);
  put("stack          reserve {:#x} commit {:#x}\n", info.stack_reserve, info.stack_commit);
  put("dll flags      {:#06x}", info.dll_characteristics);
  {
    constexpr std::pair<u16, std::string_view> kFlags[] = {
        {u16{0x0020}, "high-entropy-va"}, {u16{0x0040}, "dynamic-base"}, {u16{0x0080}, "force-integrity"},
        {u16{0x0100}, "nx"},              {u16{0x1000}, "appcontainer"}, {u16{0x4000}, "cfg"},
    };
    bool any = false;
    for (const auto& [bit, name] : kFlags) {
      if ((info.dll_characteristics & bit) == 0) continue;
      out += any ? ", " : "  (";
      out += name;
      any = true;
    }
    if (any) out += ')';
    out += '\n';
  }
  const auto present = [&info](pe::DirIndex dir) { return info.dirs[dir].rva != 0 && info.dirs[dir].size != 0; };
  const auto yes = [](bool b) { return b ? "yes" : "no"; };
  // (bit 0 of the file header's flags: the relocations were stripped)
  put("relocations    {}   exception table {}   load config {}\n",
      yes(present(pe::kDirBaseReloc) && (info.characteristics & 1) == 0), yes(present(pe::kDirException)),
      yes(present(pe::kDirLoadConfig)));
  if (info.tls) put("tls            {} callback(s)\n", info.tls->callback_vas.size());

  out += "\nsections\n";
  for (const pe::Section& s : info.sections) {
    put("  {:<8} rva {:#010x} vsize {:#010x} raw {:#010x} flags {:#010x}\n", s.name, s.rva, s.virtual_size, s.file_size,
        s.characteristics);
  }

  // The Rust keeps the delay-load imports in a list of their own; here they follow the regular ones.
  usize functions = 0, dlls = 0, delayed = 0;
  for (const pe::ImportModule& m : info.imports) {
    if (m.delay) {
      ++delayed;
    } else {
      ++dlls;
      functions += m.entries.size();
    }
  }
  const auto modules = [&](bool delay) {
    for (const pe::ImportModule& m : info.imports) {
      if (m.delay != delay) continue;
      put("  {:<48} {:>5}\n", m.dll, m.entries.size());
      if (!list_imports) continue;
      for (const pe::ImportEntry& e : m.entries) {
        if (e.symbol.by_ordinal) {
          put("      #{}\n", e.symbol.ordinal);
        } else {
          put("      {}\n", e.symbol.name);
        }
      }
    }
  };
  put("\nimports        {} functions from {} DLLs\n", functions, dlls);
  modules(false);
  if (delayed != 0) {
    out += "\ndelay-load imports\n";
    modules(true);
  }

  put("\nexports        {}\n", info.exports.size());
  if (list_exports) {
    for (const pe::Export& e : info.exports) {
      const std::string_view name = e.name.empty() ? std::string_view("(by ordinal)") : e.name;
      if (!e.forward.empty()) {
        put("  {:>5}  {} -> {}\n", e.ordinal, name, e.forward);
      } else {
        put("  {:>5}  {}  {:#x}\n", e.ordinal, name, e.rva);
      }
    }
  }
  return out;
}

int run(const InspectArgs& args) {
  const Result<MappedFile> file = MappedFile::open_read(Path(std::u8string(args.file.begin(), args.file.end())));
  if (!file) {
    std::fprintf(stderr, "Error: reading %s\n\nCaused by:\n    %s\n", args.file.c_str(),
                 os_error(static_cast<u32>(file.error().hr)).c_str());
    return 1;
  }
  Arena arena;
  const Result<pe::ImageInfo> info = pe::ImageInfo::parse(file->bytes(), arena);
  if (!info) {
    std::fprintf(stderr, "Error: parsing %s\n\nCaused by:\n    %s\n", args.file.c_str(),
                 std::string(errc_text(info.error().code)).c_str());
    return 1;
  }
  const std::string text = summary(*info, file->bytes(), args.file, args.imports, args.exports);
  std::fwrite(text.data(), 1, text.size(), stdout);
  return 0;
}

}  // namespace larp::app::inspect
