// larp-gpu shader_replace.rs: our own compiled shaders in place of the
// translator's output (see shader_replace.h).
#include "larp/gpu/shader_replace.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>
#include <system_error>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/pipeline.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/sampler.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/spill.h"

namespace larp::gpu::shader_replace {

namespace fs = std::filesystem;
using detail::Binding;
using detail::Interface;
using detail::View;

namespace {

constexpr std::string_view kModule = "larp_gpu::shader_replace";

// The stages a replacement can be for, as the layer names them.
struct Stage {
  std::string_view name;
  shader::ShaderKind kind;
};
constexpr std::array<Stage, 4> kStages = {{
    {"vertex", shader::ShaderKind::Vertex},
    {"pixel", shader::ShaderKind::Pixel},
    {"compute", shader::ShaderKind::Compute},
    {"mesh", shader::ShaderKind::Mesh},
}};

// DXIL's resource kind of a RaytracingAccelerationStructure.
constexpr u32 kKindStructure = 16;
// crate::rt's root UAVs: a top level's instance array (+k) and the pool of
// the bottom levels' positions.
constexpr u8 kSlotInstances = kSlotRtas;
constexpr u8 kSlotPool = 254;

const Stage* stage_of(std::string_view name) {
  for (const Stage& s : kStages)
    if (s.name == name) return &s;
  return nullptr;
}

std::string shown(const fs::path& p) {
  const std::u8string s = p.u8string();
  return std::string(s.begin(), s.end());
}

std::string_view kind_name(shader::ShaderKind k) {
  static constexpr std::array<std::string_view, 16> kNames = {
      "Pixel",      "Vertex",       "Geometry", "Hull",     "Domain", "Compute",  "Library", "RayGeneration",
      "Intersection", "AnyHit",     "ClosestHit", "Miss",   "Callable", "Mesh",   "Amplification", "Node"};
  const auto i = static_cast<u16>(k);
  return i < kNames.size() ? kNames[i] : std::string_view();
}

std::string kind_debug(shader::ShaderKind k) {
  const std::string_view name = kind_name(k);
  return name.empty() ? std::format("Unknown({})", static_cast<u16>(k)) : std::string(name);
}

std::string root_debug(shader::RootType r) {
  switch (r) {
    case shader::RootType::Constants: return "Constants";
    case shader::RootType::Descriptor: return "Descriptor";
    case shader::RootType::Table: return "Table";
    case shader::RootType::ImmediateSampler: return "ImmediateSampler";
    case shader::RootType::ResourceHeap: return "ResourceHeap";
    case shader::RootType::SamplerHeap: return "SamplerHeap";
  }
  return std::format("Other({})", static_cast<u32>(r));
}

std::string_view resource_debug(shader::ResourceType t) {
  switch (t) {
    case shader::ResourceType::Srv: return "Srv";
    case shader::ResourceType::Sampler: return "Sampler";
    case shader::ResourceType::Cbv: return "Cbv";
    case shader::ResourceType::Uav: return "Uav";
  }
  return "?";
}

bool is_known_root(shader::RootType r) {
  switch (r) {
    case shader::RootType::Constants:
    case shader::RootType::Descriptor:
    case shader::RootType::Table:
    case shader::RootType::ImmediateSampler:
    case shader::RootType::ResourceHeap:
    case shader::RootType::SamplerHeap: return true;
  }
  return false;
}

// Rust's str::lines: split at \n, a trailing \r left out, no last empty line.
std::vector<std::string_view> lines(std::string_view text) {
  std::vector<std::string_view> out;
  while (!text.empty()) {
    const usize at = text.find('\n');
    std::string_view line = text.substr(0, at);
    if (line.ends_with('\r')) line.remove_suffix(1);
    out.push_back(line);
    if (at == std::string_view::npos) break;
    text.remove_prefix(at + 1);
  }
  return out;
}

std::vector<std::string_view> words(std::string_view line) {
  std::vector<std::string_view> out;
  usize i = 0;
  const auto space = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v'; };
  while (i < line.size()) {
    while (i < line.size() && space(line[i])) ++i;
    const usize start = i;
    while (i < line.size() && !space(line[i])) ++i;
    if (i > start) out.push_back(line.substr(start, i - start));
  }
  return out;
}

// The part of a line before `#`, trimmed.
std::string_view uncommented(std::string_view line) {
  return switches::detail::trimmed(line.substr(0, line.find('#')));
}

// Rust's u32 / usize parse (decimal or a radix; one leading '+').
template <typename T>
std::optional<T> parse_int(std::string_view s, int base = 10) {
  if (s.size() > 1 && s[0] == '+') s.remove_prefix(1);
  if (s.empty() || s[0] == '-' || s[0] == '+') return std::nullopt;
  T v{};
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v, base);
  if (ec != std::errc() || end != s.data() + s.size()) return std::nullopt;
  return v;
}

std::optional<std::string> read_text(const fs::path& path, std::string* error) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    *error = "unreadable: could not be opened";
    return std::nullopt;
  }
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::optional<std::vector<u8>> read_bytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::nullopt;
  return std::vector<u8>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool is_file(const fs::path& p) {
  std::error_code e;
  return fs::is_regular_file(p, e);
}
bool is_dir(const fs::path& p) {
  std::error_code e;
  return fs::is_directory(p, e);
}

// A usable file of the folder.
struct File {
  fs::path path;
  // The container, its digest set if the file's did not match.
  std::vector<u8> bytes;
  // Whether the file's digest was wrong (zero: compiled without validation)
  // and was set.
  bool digest_set = false;
  std::vector<Binding> bindings;
  // The structure views its `.views` file declares.
  std::vector<View> views;
  // Its `.views` file has a `heap` line.
  bool heap = false;
  // Its `.interface` file, for a program that does not translate.
  std::optional<Interface> interface;
  // Same program and interface compiled for the 2M-slot descriptor heap.
  std::unique_ptr<File> wide;
  // Sidecar -Od build for drivers whose compiler runs out of memory on -O3.
  std::unique_ptr<File> od;
};

using Key = std::pair<std::string, std::string_view>;  // hash, stage
using Files = std::map<Key, File>;

std::atomic<u64> g_replaced{0}, g_refused{0}, g_untranslated{0}, g_without{0};

std::mutex g_lock;
// What open read: none yet, the files, or why the folder was not read.
std::optional<std::expected<Files, std::string>> g_folder;
// What the folder held, taken just before it was read.
std::optional<std::array<u8, 32>> g_read_identity;
// The programs whose replacement in use picks structures from the view heap.
std::vector<u64> g_heap;

std::optional<std::string> env_utf8(const wchar_t* name) {
#if defined(_WIN32)
  const DWORD n = GetEnvironmentVariableW(name, nullptr, 0);
  if (n == 0) return std::nullopt;
  std::wstring w(n, L'\0');
  const DWORD got = GetEnvironmentVariableW(name, w.data(), n);
  w.resize(got);
  const int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<usize>(len), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), len, nullptr, nullptr);
  return out;
#else
  (void)name;
  return std::nullopt;
#endif
}

// LARP_SHADER_REPLACE=0 (or off, none): no replacement is read and every
// shader is the translation's.
bool switched_off() {
  const auto v = env_utf8(L"LARP_SHADER_REPLACE");
  return v && detail::off_value(*v);
}

std::expected<fs::path, std::string> exe_folder() {
#if defined(_WIN32)
  std::wstring exe(32768, L'\0');
  const DWORD len = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
  if (len == 0 || len >= exe.size())
    return std::unexpected(std::format("no replacement shaders: the executable's folder is not known (error {})",
                                       GetLastError()));
  exe.resize(len);
  const fs::path p(exe);
  return p.has_parent_path() ? p.parent_path() : fs::path(".");
#else
  return std::unexpected(std::string("no replacement shaders: the executable's folder is not known"));
#endif
}

// The replacements' folder: LARP_SHADER_REPLACE when set (and not off), else
// the first that exists of the candidates.
std::expected<fs::path, std::string> folder() {
  if (const auto value = env_utf8(L"LARP_SHADER_REPLACE"))
    if (auto dir = detail::named_folder(*value)) return *dir;
  auto at = exe_folder();
  if (!at) return std::unexpected(at.error());
  const std::vector<fs::path> looked = detail::candidates(*at);
  const auto taken = detail::first_folder(looked);
  if (!taken) {
    std::string list;
    for (usize i = 0; i < looked.size(); ++i) list += (i == 0 ? "" : ", ") + shown(looked[i]);
    return std::unexpected(std::format(
        "no replacement shaders: none of these folders exists: {} (LARP_SHADER_REPLACE=<folder> names another)",
        list));
  }
  log_text(Level::Info, kModule, std::format("shader replacements: the folder taken folder={}", shown(*taken)));
  std::error_code e;
  const fs::path cwd = fs::current_path(e);
  const auto others = detail::other_sets(*taken, looked, e ? std::nullopt : std::optional<fs::path>(cwd));
  if (!others.empty()) {
    std::string list;
    for (usize i = 0; i < others.size(); ++i) list += (i == 0 ? "" : ", ") + shown(others[i]);
    log_text(Level::Info, kModule,
             std::format("shader replacements: these other sets exist and are not the one taken folders={}", list));
  }
  return *taken;
}

// The folder's path and its files and those of its variant folders, each by
// its path in the folder and its bytes, in sorted order.
std::array<u8, 32> folder_identity(const fs::path& dir) {
  std::vector<u8> all;
  const auto part = [&](std::string_view bytes) {
    const u64 n = bytes.size();
    const auto* p = reinterpret_cast<const u8*>(&n);
    all.insert(all.end(), p, p + 8);
    all.insert(all.end(), bytes.begin(), bytes.end());
  };
  part(shown(dir));
  for (const std::string_view sub : {"", "heap-2097152", "nvidia-od", "nvidia-od/heap-2097152"}) {
    const fs::path at = sub.empty() ? dir : dir / fs::path(std::u8string(sub.begin(), sub.end()));
    std::error_code e;
    fs::directory_iterator it(at, e);
    if (e) {
      part(std::format("{}: none", sub));
      continue;
    }
    std::vector<std::string> names;
    for (const auto& entry : it)
      if (is_file(entry.path())) names.push_back(shown(entry.path().filename()));
    std::ranges::sort(names);
    part(std::format("{}: {}", sub, names.size()));
    for (const std::string& name : names) {
      part(name);
      const auto bytes = read_bytes(at / fs::path(std::u8string(name.begin(), name.end())));
      if (bytes) {
        part(std::string_view(reinterpret_cast<const char*>(bytes->data()), bytes->size()));
      } else {
        part("unreadable: Other");
      }
    }
  }
  return larp::blake3_256(all);
}

// A file of the folder: its key and contents, or why it is refused.
std::expected<std::pair<Key, File>, std::string> load(const fs::path& path) {
  const std::string name = shown(path.filename());
  const auto k = detail::key(name, ".dxil");
  if (!k)
    return std::unexpected(std::string(
        "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.dxil (or .views, a declaration)"));
  auto bytes = read_bytes(path);
  if (!bytes) return std::unexpected(std::string("unreadable: could not be opened"));
  const auto c = shader::Container::parse(*bytes);
  if (!c) return std::unexpected(std::format("its container does not parse ({})", c.error().message()));
  if (c->size != bytes->size()) return std::unexpected(std::format("{} bytes, its container {}", bytes->size(), c->size));
  const shader::Part* part = c->part(shader::fourcc::kDxil);
  if (part == nullptr) return std::unexpected(std::string("a container without a DXIL part"));
  const auto program = shader::DxilProgram::parse(part->data);
  if (!program) return std::unexpected(std::format("its DXIL part does not parse: {}", program.error().message()));
  const Stage* stage = stage_of(k->second);
  if (program->kind != stage->kind)
    return std::unexpected(std::format("a {} program, named {}", kind_debug(program->kind), k->second));
  if (c->part(shader::fourcc::kRts0) != nullptr)
    return std::unexpected(
        std::string("it has a root signature of its own (RTS0); the host's is made from the translation"));
  auto found = detail::bindings(*c);
  if (!found) return std::unexpected(found.error());
  const auto digest = shader::emit::container_digest(*bytes);
  File file;
  file.digest_set = !std::equal(digest.begin(), digest.end(), bytes->begin() + 4);
  if (file.digest_set) std::ranges::copy(digest, bytes->begin() + 4);
  file.path = path;
  file.bytes = std::move(*bytes);
  file.bindings = std::move(*found);
  return std::pair<Key, File>{Key{k->first, stage->name}, std::move(file)};
}

std::unique_ptr<File> load_variant(const fs::path& path, const File& base, std::string_view label, u64& refused) {
  if (!is_file(path)) return nullptr;
  auto loaded = load(path);
  if (!loaded) {
    ++refused;
    log_text(Level::Warn, kModule,
             std::format("{} shader replacement refused: {} file={}", label, loaded.error(), shown(path)));
    return nullptr;
  }
  auto variant = std::make_unique<File>(std::move(loaded->second));
  variant->views = base.views;
  variant->interface = base.interface;
  variant->heap = base.heap;
  return variant;
}

// A variant inherits the portable file's interface and structure views.
void attach_variants(const fs::path& dir, Files& files, u64& refused) {
  for (auto& [key, file] : files) {
    const fs::path name = file.path.filename();
    file.wide = load_variant(dir / "heap-2097152" / name, file, "wide", refused);
    if (auto od = load_variant(dir / "nvidia-od" / name, file, "-Od", refused)) {
      od->wide = load_variant(dir / "nvidia-od" / "heap-2097152" / name, file, "-Od wide", refused);
      file.od = std::move(od);
    }
  }
}

std::expected<Files, std::string> read(const fs::path& dir) {
  Files files;
  u64 refused = 0;
  std::error_code e;
  fs::directory_iterator it(dir, e);
  if (e)
    return std::unexpected(
        std::format("the replacement shaders' folder {} cannot be read: {}", shown(dir), e.message()));
  std::vector<fs::path> paths;
  for (const auto& entry : it)
    if (is_file(entry.path())) paths.push_back(entry.path());
  std::ranges::sort(paths, [](const fs::path& a, const fs::path& b) { return shown(a) < shown(b); });
  std::vector<std::string> names;
  for (const auto& p : paths) names.push_back(shown(p.filename()));
  std::vector<fs::path> declarations, interfaces, containers;
  for (auto& p : paths) {
    const std::string ext = shown(p.extension());
    (ext == ".views" ? declarations : ext == ".interface" ? interfaces : containers).push_back(p);
  }
  for (const auto& path : containers) {
    auto loaded = load(path);
    if (loaded) {
      files.insert_or_assign(loaded->first, std::move(loaded->second));
    } else {
      ++refused;
      log_text(Level::Warn, kModule,
               std::format("shader replacement refused: {}; the translation is used file={}", loaded.error(),
                           shown(path)));
    }
  }
  for (const auto& path : declarations) {
    const std::string name = shown(path.filename());
    const auto declared = [&]() -> std::expected<void, std::string> {
      const auto k = detail::key(name, ".views");
      if (!k)
        return std::unexpected(std::string("not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views"));
      const Key at{k->first, k->second};
      const auto found = files.find(at);
      if (found == files.end())
        return std::unexpected(std::format(
            "a declaration of structure views with no usable {}.{}.dxil beside it", at.first, at.second));
      std::string error;
      const auto text = read_text(path, &error);
      std::expected<std::pair<std::vector<View>, bool>, std::string> parsed = std::unexpected(error);
      if (text) parsed = detail::views(*text);
      if (parsed) {
        found->second.views = std::move(parsed->first);
        found->second.heap = parsed->second;
        return {};
      }
      // The container was written to trace these views: without them it is
      // not used.
      const std::string beside = shown(found->second.path);
      files.erase(found);
      return std::unexpected(std::format("{}; the replacement {} beside it is not used", parsed.error(), beside));
    }();
    if (!declared) {
      ++refused;
      log_text(Level::Warn, kModule,
               std::format("shader replacement refused: {}; the translation is used file={}", declared.error(),
                           shown(path)));
    }
  }
  for (const auto& path : interfaces) {
    const std::string name = shown(path.filename());
    const auto declared = [&]() -> std::expected<void, std::string> {
      const auto k = detail::key(name, ".interface");
      if (!k)
        return std::unexpected(
            std::string("not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface"));
      const Key at{k->first, k->second};
      const auto found = files.find(at);
      if (found == files.end())
        return std::unexpected(std::format("an interface with no usable {}.{}.dxil beside it", at.first, at.second));
      std::string error;
      const auto text = read_text(path, &error);
      if (!text) return std::unexpected(error);
      auto parsed = detail::read_interface(*text);
      if (!parsed) return std::unexpected(parsed.error());
      found->second.interface = std::move(*parsed);
      return {};
    }();
    if (!declared) {
      ++refused;
      log_text(Level::Warn, kModule,
               std::format("shader replacement interface refused: {} file={}", declared.error(), shown(path)));
    }
  }
  attach_variants(dir, files, refused);
  g_refused.fetch_add(refused, std::memory_order_relaxed);
  usize with_views = 0, with_interface = 0;
  for (const auto& [k, f] : files) {
    with_views += f.views.empty() ? 0 : 1;
    with_interface += f.interface ? 1 : 0;
  }
  log_text(Level::Info, kModule,
           std::format("shader replacements: folder read folder={} usable={} with_structure_views={} "
                       "with_interface={} refused={}",
                       shown(dir), files.size(), with_views, with_interface, refused));
  if (const auto why = detail::nothing_usable(files.size(), names))
    log_text(Level::Warn, kModule, std::format("shader replacements: {} folder={}", *why, shown(dir)));
  return files;
}

// The usable files (g_lock held); none when open did not read the folder.
const Files* files() {
  return g_folder && g_folder->has_value() ? &**g_folder : nullptr;
}

const File* entry(std::string_view hash, std::string_view stage) {
  const Stage* s = stage_of(stage);
  if (s == nullptr || !detail::parse_hash(hash)) return nullptr;
  const Files* f = files();
  if (f == nullptr) return nullptr;
  const auto found = f->find(Key{std::string(hash), s->name});
  return found == f->end() ? nullptr : &found->second;
}

const File* pick_heap_variant(const File* file) {
  if (file == nullptr) return nullptr;
  if (shader::emit::shader::view_heap_limit() == (u32{1} << 21) - 1) return file->wide.get();
  return file;
}

const File* file_for(std::string_view hash, std::string_view stage) { return pick_heap_variant(entry(hash, stage)); }

// What the host declares for a stage translated as `host`, for the log.
std::string interface_text(const HostShader& host) {
  const auto slots = [](const std::vector<u8>& s) {
    std::string out;
    for (usize i = 0; i < s.size(); ++i) out += std::format("{}{}", i == 0 ? "" : ",", s[i]);
    return out;
  };
  std::string user;
  for (usize i = 0; i < host.user_data.size(); ++i) {
    const UserData& u = host.user_data[i];
    user += std::format("{}{}:{}/{}/{}", i == 0 ? "" : " ", u.index, u.slot, root_debug(u.root), u.dword);
  }
  std::vector<u8> structures, raw;
  for (const u8 s : host.root_srvs) (is_rtas_slot(s) ? structures : raw).push_back(s);
  return std::format(
      "user data b0 space0 {} dwords [dword:root parameter/type/dword {}]; root CBVs b space1 [{}]; raw SRVs t "
      "space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
      host.user_data_dwords(), user, slots(host.root_cbvs), slots(raw), slots(structures), slots(host.root_uavs),
      static_cast<i64>(host.static_samplers.size()) - 1);
}

// The declared structure views, for the log.
std::string views_text(const std::vector<View>& views) {
  if (views.empty()) return "none declared";
  std::string out;
  for (usize i = 0; i < views.size(); ++i) {
    const View& v = views[i];
    out += std::format("{}t{}={}/{}", i == 0 ? "" : " ", kSlotRtas + v.k, v.slot, v.dword);
    if (v.positions) out += std::format("+positions(u{},u{})", kSlotInstances + v.k, kSlotPool);
  }
  return out;
}

// Whether a container binds the positions' pool (u<kSlotPool> space1).
bool reads_positions(const File& file) {
  return std::ranges::any_of(file.bindings, [](const Binding& b) {
    return b.kind == 7 && b.space == kRootCbvSpace && b.lower <= kSlotPool && kSlotPool <= b.upper;
  });
}

std::string hex(std::span<const u8> bytes) {
  std::string out;
  for (const u8 b : bytes) out += std::format("{:02x}", b);
  return out;
}

void hold_folder(std::expected<Files, std::string> read_result) { g_folder = std::move(read_result); }

}  // namespace

std::optional<std::string_view> stage_name(shader::HwStage stage) noexcept {
  switch (stage) {
    case shader::HwStage::Vs: return "vertex";
    case shader::HwStage::Ps: return "pixel";
    case shader::HwStage::Cs: return "compute";
    case shader::HwStage::Ms: return "mesh";
    default: return std::nullopt;
  }
}

std::expected<void, std::string> open() {
  const std::lock_guard guard(g_lock);
  if (!g_folder) {
    if (switched_off()) {
      log_text(Level::Info, kModule,
               "shader replacements: off (LARP_SHADER_REPLACE=0), every shader is the translation's");
      hold_folder(Files{});
    } else {
      auto dir = folder();
      if (!dir) {
        hold_folder(std::unexpected(dir.error()));
      } else {
        // Before the files load: an edit while reading changes this, so it
        // fails closed.
        g_read_identity = folder_identity(*dir);
        hold_folder(read(*dir));
      }
    }
  }
  if (!g_folder->has_value()) return std::unexpected(g_folder->error());
  return {};
}

std::array<u8, 32> identity() {
  std::vector<u8> all;
  all.push_back(switched_off() ? 1 : 0);
  const auto put = [&](std::string_view s) { all.insert(all.end(), s.begin(), s.end()); };
  const std::lock_guard guard(g_lock);
  if (!g_folder) {
    put("unopened");
  } else if (!g_folder->has_value()) {
    put("unread");
    put(g_folder->error());
  } else {
    put("read");
    const std::array<u8, 32> id = g_read_identity.value_or(std::array<u8, 32>{});
    all.insert(all.end(), id.begin(), id.end());
  }
  return larp::blake3_256(all);
}

usize missing_wide_variants() {
  const std::lock_guard guard(g_lock);
  const Files* f = files();
  if (f == nullptr) return 0;
  return static_cast<usize>(std::ranges::count_if(*f, [](const auto& kv) { return kv.second.wide == nullptr; }));
}

std::optional<fs::path> apply(std::string_view hash, std::string_view stage, HostShader& host) {
  const std::lock_guard guard(g_lock);
  const File* base = entry(hash, stage);
  if (base == nullptr) return std::nullopt;
  const File* o3 = pick_heap_variant(base);
  const File* od = pick_heap_variant(base->od.get());
  const std::optional<std::string> env = env_utf8(L"LARP_NVIDIA_SHADOW_REPLACE");
  const File* file = o3;
  if (stage == "compute" && hash == "191ecaed66eea3b1") {
    // Read only from a host device already made (the hooks say none
    // otherwise): an offline translate makes none.
    const auto& hooks = pipeline::pipeline_hooks();
    const std::optional<u32> ver =
        hooks.host_nvidia_driver_version != nullptr ? hooks.host_nvidia_driver_version() : std::nullopt;
    const bool blackwell = hooks.host_is_nvidia_blackwell != nullptr && hooks.host_is_nvidia_blackwell();
    const auto env_view = env ? std::optional<std::string_view>(*env) : std::nullopt;
    switch (detail::nvidia_shadow_policy(hash, stage, env_view, ver, blackwell, od != nullptr)) {
      case detail::NvidiaShadowPolicy::SkipByOverride:
        log_text(Level::Warn, kModule,
                 std::format("shader replacement skipped by LARP_NVIDIA_SHADOW_REPLACE override hash={}", hash));
        return std::nullopt;
      case detail::NvidiaShadowPolicy::SkipMissingOd:
        if (ver) {
          log_text(Level::Warn, kModule,
                   std::format("shader replacement skipped on NVIDIA Blackwell 616-620 driver (nvidia-od sidecar "
                               "missing; set LARP_NVIDIA_SHADOW_REPLACE=1 to force) hash={} driver={}.{:02}",
                               hash, *ver / 100, *ver % 100));
        } else {
          log_text(Level::Warn, kModule,
                   std::format("shader replacement skipped (nvidia-od sidecar missing) hash={}", hash));
        }
        return std::nullopt;
      case detail::NvidiaShadowPolicy::UseOd:
        log_text(Level::Info, kModule,
                 std::format("shader replacement using -Od variant for 191ecaed66eea3b1 on NVIDIA Blackwell 616-620 "
                             "driver to avoid compiler OOM (#249) while keeping shadow fixes (#1201/#1215) hash={} "
                             "driver={}",
                             hash, ver ? std::format("{}.{:02}", *ver / 100, *ver % 100) : std::string("override")));
        file = od;
        break;
      case detail::NvidiaShadowPolicy::UseO3: {
        std::string v = env ? std::string(switches::detail::trimmed(*env)) : std::string();
        std::ranges::transform(v, v.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; });
        if (env && v == "od" && od == nullptr)
          log_text(Level::Warn, kModule,
                   std::format("LARP_NVIDIA_SHADOW_REPLACE=od requested, but nvidia-od variant is missing; falling "
                               "back to default replacement hash={} stage={}",
                               hash, stage));
        break;
      }
    }
  }
  if (file == nullptr) return std::nullopt;
  auto with = detail::with_views(host, file->views);
  if (!with) {
    g_refused.fetch_add(1, std::memory_order_relaxed);
    log_text(Level::Warn, kModule,
             std::format("shader replacement refused: {}; the translation is used hash={} stage={} file={}",
                         with.error(), hash, stage, shown(file->path)));
    return std::nullopt;
  }
  for (const Binding& b : file->bindings) {
    const bool unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
    bool missing = unbounded;
    for (u32 r = b.lower; !missing && r <= b.upper; ++r) missing = !detail::declared(*with, b, r);
    if (missing) {
      g_refused.fetch_add(1, std::memory_order_relaxed);
      log_text(Level::Warn, kModule,
               std::format("shader replacement refused: it binds {}, which the host does not declare for this "
                           "program (it declares: {}); the translation is used hash={} stage={} file={}",
                           detail::binding_text(b), interface_text(*with), hash, stage, shown(file->path)));
      return std::nullopt;
    }
  }
  host = std::move(*with);
  host.dxil = file->bytes;
  // The replacement's own code says how it reads its views: no place is
  // shown an unsigned twin for it (halves).
  host.half_views.clear();
  host.half_accesses = 0;
  // And it takes every entry of its tables as a view's slot alone.
  std::set<std::pair<u8, u32>> slots;
  for (const UserData& u : host.user_data)
    if (u.root == shader::RootType::Table) slots.insert({u.slot, kEveryEntry});
  host.slot_views.assign(slots.begin(), slots.end());
  // (nor are the translation's meetings its)
  host.lds_meetings = {0, 0};
  g_replaced.fetch_add(1, std::memory_order_relaxed);
  if (file->heap) {
    const u64 h = *detail::parse_hash(hash);
    if (std::ranges::find(g_heap, h) == g_heap.end()) g_heap.push_back(h);
  }
  const auto digest = larp::blake3_256(file->bytes);
  log_text(Level::Info, kModule,
           std::format("shader replaced hash={} stage={} file={} size={} blake3={} vkd3d_hash={:016x} digest={} "
                       "structure_views={} heap_structures={} positions={} interface={}",
                       hash, stage, shown(file->path), file->bytes.size(), hex(std::span(digest).first(8)),
                       detail::fnv1(file->bytes), file->digest_set ? "set (the file's did not match)" : "kept",
                       views_text(file->views), file->heap, reads_positions(*file) ? "read" : "not read",
                       interface_text(host)));
  return file->path;
}

void untranslated(std::string_view hash, std::string_view stage) {
  const std::lock_guard guard(g_lock);
  const File* file = file_for(hash, stage);
  if (file == nullptr) return;
  // Its interface from the layout was refused: said there.
  if (file->interface) return;
  g_untranslated.fetch_add(1, std::memory_order_relaxed);
  log_text(Level::Warn, kModule,
           std::format("shader replacement not used: the program does not translate, and its binding interface "
                       "comes from the translation hash={} stage={} file={}",
                       hash, stage, shown(file->path)));
}

std::optional<HostShader> without_translation(std::string_view hash, std::string_view stage,
                                              const shader::NativeProgram& native) {
  const std::lock_guard guard(g_lock);
  const File* file = file_for(hash, stage);
  if (file == nullptr || !file->interface) return std::nullopt;
  const Interface& f = *file->interface;
  const auto refuse = [&](const std::string& why) -> std::optional<HostShader> {
    g_refused.fetch_add(1, std::memory_order_relaxed);
    log_text(Level::Warn, kModule,
             std::format("shader replacement refused: {} hash={} stage={} file={}", why, hash, stage,
                         shown(file->path)));
    return std::nullopt;
  };
  if (shader::spill::is_spilled(native))
    return refuse("the program does not translate and has a spilled user-data table");
  HostShader host;
  host.stage = native.stage;
  for (const shader::RootParam& p : native.layout) {
    switch (p.root) {
      case shader::RootType::Constants:
      case shader::RootType::Table:
        for (u32 dword = 0; dword < std::max<u32>(p.sgprs, 1); ++dword) {
          const u32 index = u32{p.user_data} + dword;
          if (std::ranges::none_of(host.user_data, [&](const UserData& u) { return u.index == index; }))
            host.user_data.push_back(UserData{index, p.slot, p.root, dword});
        }
        break;
      case shader::RootType::Descriptor: {
        std::vector<shader::ResourceType> kinds;
        for (const auto& u : native.used)
          if (u.slot == p.slot && u.root == p.root) kinds.push_back(u.kind);
        std::vector<u8>* list = nullptr;
        if (!kinds.empty()) {
          if (kinds[0] == shader::ResourceType::Cbv) list = &host.root_cbvs;
          if (kinds[0] == shader::ResourceType::Srv) list = &host.root_srvs;
          if (kinds[0] == shader::ResourceType::Uav) list = &host.root_uavs;
        }
        if (list == nullptr) {
          std::string text = "[";
          for (usize i = 0; i < kinds.size(); ++i) text += std::format("{}{}", i == 0 ? "" : ", ", resource_debug(kinds[i]));
          text += "]";
          return refuse(std::format("root descriptor parameter {} is read as {}", p.slot, text));
        }
        if (std::ranges::find(*list, p.slot) == list->end()) list->push_back(p.slot);
        break;
      }
      case shader::RootType::ImmediateSampler:
      case shader::RootType::ResourceHeap:
      case shader::RootType::SamplerHeap: break;
      default: return refuse(std::format("a layout parameter of kind {}", static_cast<u32>(p.root)));
    }
  }
  const bool views_in_tables = std::ranges::any_of(native.used, [](const shader::UsedResource& u) {
    return u.root == shader::RootType::Table && u.kind != shader::ResourceType::Sampler;
  });
  if (views_in_tables) host.root_srvs.push_back(kSlotTables);
  if (f.strides) host.root_srvs.push_back(shader::emit::shader::kSlotStrides);
  // The bytes each raw buffer view of the heap begins early by, as the
  // translation binds them for a program that reads views from tables or the
  // heap.
  if (views_in_tables || f.strides) host.root_srvs.push_back(shader::emit::shader::kSlotShifts);
  if (f.group_base) {
    const u32 index = *f.group_base;
    if (std::ranges::any_of(host.user_data, [&](const UserData& u) { return u.index == index; }))
      return refuse(std::format("user-data dword {} is the layout's and the group base's", index));
    host.user_data.push_back(
        UserData{index, 0, static_cast<shader::RootType>(shader::emit::shader::kUserGroupBase), 0});
  }
  for (const auto& [w, compare] : f.samplers) {
    auto s = shader::emit::StaticSampler::from_words(w);
    if (compare) s.filter |= 0x80;
    host.samplers.push_back(w);
    host.static_samplers.push_back(s);
  }
  std::ranges::stable_sort(host.user_data, {}, &UserData::index);
  g_without.fetch_add(1, std::memory_order_relaxed);
  log_text(Level::Debug, kModule,
           std::format("shader replacement: the program does not translate, the replacement's interface is made "
                       "from the console layout and its .interface file hash={} stage={} file={} interface={}",
                       hash, stage, shown(file->path), interface_text(host)));
  return host;
}

bool heap_structures(std::string_view hash) {
  const auto h = detail::parse_hash(hash);
  if (!h) return false;
  const std::lock_guard guard(g_lock);
  return std::ranges::find(g_heap, *h) != g_heap.end();
}

std::array<u64, 3> counts() noexcept {
  const auto r = std::memory_order_relaxed;
  return {g_replaced.load(r), g_refused.load(r), g_untranslated.load(r)};
}

void put_hooks() {
  auto p = pipeline::pipeline_hooks();
  p.replace_apply = [](std::string_view hash, std::string_view stage, HostShader* host) {
    return host != nullptr && apply(hash, stage, *host).has_value();
  };
  p.replace_untranslated = untranslated;
  p.replace_without_translation = without_translation;
  p.replace_heap_structures = heap_structures;
  p.replace_identity = identity;
  pipeline::set_pipeline_hooks(p);
  auto h = descriptor::host::host_hooks();
  h.shader_replace_missing_wide_variants = missing_wide_variants;
  descriptor::host::set_host_hooks(h);
}

namespace detail {

std::string binding_text(const Binding& b) {
  char cls = '?';
  std::string_view what = "resource of unknown type";
  if (b.kind == 4 && b.structure) {
    cls = 't';
    what = "ray-tracing structure";
  } else {
    switch (b.kind) {
      case 1: cls = 's', what = "sampler"; break;
      case 2: cls = 'b', what = "constant buffer"; break;
      case 3: cls = 't', what = "typed SRV"; break;
      case 4: cls = 't', what = "raw SRV"; break;
      case 5: cls = 't', what = "structured SRV"; break;
      case 6: cls = 'u', what = "typed UAV"; break;
      case 7: cls = 'u', what = "raw UAV"; break;
      case 8: cls = 'u', what = "structured UAV"; break;
      case 9: cls = 'u', what = "structured UAV with a counter"; break;
      default: break;
    }
  }
  std::string out = std::format("{} {}{}", what, cls, b.lower);
  if (b.upper != b.lower) out += std::format("..{}", b.upper);
  out += std::format(" space{}", b.space);
  return out;
}

std::optional<u64> parse_hash(std::string_view hash) noexcept {
  if (hash.size() != 16) return std::nullopt;
  for (const char c : hash)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return std::nullopt;
  u64 v = 0;
  std::from_chars(hash.data(), hash.data() + hash.size(), v, 16);
  return v;
}

std::optional<std::pair<std::string, std::string_view>> key(std::string_view name, std::string_view suffix) {
  if (!name.ends_with(suffix)) return std::nullopt;
  const std::string_view stem = name.substr(0, name.size() - suffix.size());
  const usize dot = stem.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  const std::string_view hash = stem.substr(0, dot), stage = stem.substr(dot + 1);
  if (!parse_hash(hash)) return std::nullopt;
  const Stage* s = stage_of(stage);
  if (s == nullptr) return std::nullopt;
  return std::pair<std::string, std::string_view>{std::string(hash), s->name};
}

bool off_value(std::string_view value) {
  std::string v(switches::detail::trimmed(value));
  std::ranges::transform(v, v.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; });
  return v == "0" || v == "off" || v == "none";
}

std::optional<fs::path> named_folder(std::string_view value) {
  const std::string_view t = switches::detail::trimmed(value);
  if (t.empty()) return std::nullopt;
  return fs::path(std::u8string(t.begin(), t.end()));
}

namespace {
// Rust's Path::parent: none for a root or an empty path.
std::optional<fs::path> parent(const fs::path& p) {
  if (p.empty() || !p.has_relative_path()) return std::nullopt;
  return p.parent_path();
}
bool ascii_equal(std::string_view a, std::string_view b) {
  return std::ranges::equal(a, b, [](char x, char y) {
    const auto low = [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; };
    return low(x) == low(y);
  });
}
}  // namespace

std::vector<fs::path> candidates(const fs::path& at) {
  std::vector<std::optional<fs::path>> dirs;
  dirs.push_back(at);
  auto up = parent(at);
  if (up && !(up->has_filename() && ascii_equal(shown(up->filename()), "target"))) up.reset();
  dirs.push_back(up);
  const auto first = parent(at);
  dirs.push_back(first ? parent(*first) : std::nullopt);
  std::vector<fs::path> out;
  for (const auto& d : dirs)
    if (d) out.push_back(*d / "shader-replace");
  return out;
}

std::optional<fs::path> first_folder(const std::vector<fs::path>& looked) {
  for (const auto& d : looked)
    if (is_dir(d)) return d;
  return std::nullopt;
}

std::vector<fs::path> other_sets(const fs::path& taken, const std::vector<fs::path>& looked,
                                 const std::optional<fs::path>& cwd) {
  std::vector<fs::path> others;
  for (const auto& dir : looked)
    if (dir != taken && is_dir(dir)) others.push_back(dir);
  if (cwd) {
    // A checkout's own target\shader-replace, when cwd is the repository
    // root (Cargo.toml beside it).
    const fs::path built = *cwd / "target" / "shader-replace";
    if (is_file(*cwd / "Cargo.toml") && is_dir(built) && built != taken &&
        std::ranges::find(others, built) == others.end())
      others.push_back(built);
  }
  return others;
}

std::optional<std::string> nothing_usable(usize usable, const std::vector<std::string>& names) {
  if (usable > 0) return std::nullopt;
  usize sources = 0;
  for (const std::string& n : names) {
    const std::string ext = shown(fs::path(std::u8string(n.begin(), n.end())).extension());
    if (ascii_equal(ext, ".hlsl")) ++sources;
  }
  if (sources > 0)
    return std::format(
        "no usable replacement: the folder holds {} HLSL sources (.hlsl), not compiled .dxil files; name the "
        "compiled folder the build writes (target\\shader-replace, or bin\\shader-replace in the package). Without "
        "them ray traced shadows and reflections are missing",
        sources);
  return std::string(
      "no usable replacement in the folder: every program runs as translated, and ray traced shadows and "
      "reflections are missing (LARP_SHADER_REPLACE=0 is the way to run without them on purpose)");
}

std::expected<std::pair<std::vector<View>, bool>, std::string> views(std::string_view text) {
  std::vector<View> out;
  bool heap = false;
  const auto all = lines(text);
  for (usize n = 0; n < all.size(); ++n) {
    const std::string_view line = uncommented(all[n]);
    if (line.empty()) continue;
    if (line == "heap") {
      heap = true;
      continue;
    }
    const auto bad = [&](std::string_view what) {
      return std::unexpected(
          std::format("line {}: {} (a line is `<k> <root parameter> <dword>` [positions])", n + 1, what));
    };
    auto w = words(line);
    const bool positions = w.size() == 4 && w[3] == "positions";
    if (positions) w.pop_back();
    std::vector<u32> numbers;
    for (const auto word : w) {
      const auto v = parse_int<u32>(word);
      if (!v) return bad("not three decimal numbers");
      numbers.push_back(*v);
    }
    if (numbers.size() != 3) return bad("not three numbers");
    const u32 k = numbers[0], slot = numbers[1], dword = numbers[2];
    if (k >= kRtasViews) return bad(std::format("structure view {}: there are {} (t{}..)", k, kRtasViews, kSlotRtas));
    if (slot > 255) return bad(std::format("root parameter {}", slot));
    if (dword % 8 != 0) return bad(std::format("dword {} is not the start of a descriptor (a multiple of 8)", dword));
    if (std::ranges::any_of(out, [&](const View& v) { return v.k == k; }))
      return bad(std::format("structure view {} declared twice", k));
    out.push_back(View{static_cast<u8>(k), static_cast<u8>(slot), dword, positions});
  }
  if (out.empty()) return std::unexpected(std::string("it declares no structure view"));
  return std::pair<std::vector<View>, bool>{std::move(out), heap};
}

std::expected<Interface, std::string> read_interface(std::string_view text) {
  Interface f;
  const auto all = lines(text);
  for (usize n = 0; n < all.size(); ++n) {
    const std::string_view line = uncommented(all[n]);
    if (line.empty()) continue;
    const auto bad = [&](std::string_view what) { return std::unexpected(std::format("line {}: {}", n + 1, what)); };
    const auto w = words(line);
    if (w.size() == 3 && w[0] == "user" && w[2] == "group-base") {
      const auto index = parse_int<u32>(w[1]);
      if (!index) return bad("not a decimal user-data dword");
      if (f.group_base) return bad("the group base declared twice");
      f.group_base = *index;
    } else if (w.size() == 1 && w[0] == "strides") {
      f.strides = true;
    } else if (w.size() >= 6 && w.size() <= 7 && w[0] == "sampler") {
      const auto at = parse_int<usize>(w[1]);
      if (!at) return bad("not a decimal sampler number");
      if (*at != f.samplers.size())
        return bad(std::format("sampler {} where s{} comes next", *at, f.samplers.size()));
      bool compare = false;
      if (w.size() == 7) {
        if (w[6] != "compare") return bad("the word after the sampler's four is not `compare`");
        compare = true;
      }
      std::array<u32, 4> sw{};
      for (usize k = 0; k < 4; ++k) {
        std::string_view word = w[2 + k];
        while (word.starts_with("0x")) word.remove_prefix(2);
        const auto v = parse_int<u32>(word, 16);
        if (!v) return bad("a sampler word that is not hex");
        sw[k] = *v;
      }
      f.samplers.push_back({sw, compare});
    } else {
      return bad("not `user <index> group-base`, `strides` or `sampler <n> <four hex words> [compare]`");
    }
  }
  return f;
}

std::expected<std::vector<Binding>, std::string> bindings(const shader::Container& c) {
  const shader::Part* part = c.part(shader::fourcc::kPsv0);
  if (part == nullptr) return std::unexpected(std::string("no PSV0 part: its bindings cannot be checked"));
  const std::span<const u8> psv = part->data;
  const auto word = [&](usize at) -> std::expected<u32, std::string> {
    if (at + 4 > psv.size() || at + 4 < at) return std::unexpected(std::string("a PSV0 part cut short"));
    u32 v = 0;
    std::memcpy(&v, psv.data() + at, 4);
    return v;
  };
  const auto info = word(0);
  if (!info) return std::unexpected(info.error());
  const auto count = word(4 + usize{*info});
  if (!count) return std::unexpected(count.error());
  if (*count == 0) return std::vector<Binding>{};
  const auto stride = word(8 + usize{*info});
  if (!stride) return std::unexpected(stride.error());
  if (*stride < 16) return std::unexpected(std::format("PSV0 resource records of {} bytes", *stride));
  std::vector<Binding> out;
  for (usize i = 0; i < *count; ++i) {
    const usize at = 12 + usize{*info} + i * usize{*stride};
    Binding b;
    for (const auto& [field, off] : std::initializer_list<std::pair<u32*, usize>>{
             {&b.kind, 0}, {&b.space, 4}, {&b.lower, 8}, {&b.upper, 12}}) {
      const auto v = word(at + off);
      if (!v) return std::unexpected(v.error());
      *field = *v;
    }
    if (*stride >= 24) {
      const auto kind = word(at + 16);
      if (!kind) return std::unexpected(kind.error());
      b.structure = *kind == kKindStructure;
    }
    out.push_back(b);
  }
  return out;
}

std::expected<HostShader, std::string> with_views(const HostShader& host, const std::vector<View>& views) {
  HostShader with = host;
  for (const View& v : views) {
    const auto root = static_cast<shader::RootType>(kUserRtas + v.k);
    const auto at = std::ranges::find_if(host.user_data, [&](const UserData& u) { return u.root == root; });
    if (at != host.user_data.end()) {
      if (at->slot != v.slot || at->dword != v.dword)
        return std::unexpected(std::format(
            "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} dword {}",
            v.k, v.slot, v.dword, at->slot, at->dword));
    } else {
      u32 index = 0;
      for (const UserData& u : with.user_data) index = std::max(index, u.index + 1);
      with.user_data.push_back(UserData{index, v.slot, root, v.dword});
    }
    const u8 slot = static_cast<u8>(kSlotRtas + v.k);
    if (std::ranges::find(with.root_srvs, slot) == with.root_srvs.end()) with.root_srvs.push_back(slot);
    if (v.positions)
      for (const u8 s : {static_cast<u8>(kSlotInstances + v.k), kSlotPool, kSlotRtCounts})
        if (std::ranges::find(with.root_uavs, s) == with.root_uavs.end()) with.root_uavs.push_back(s);
  }
  return with;
}

bool declared(const HostShader& host, const Binding& b, u32 reg) {
  const auto root = [&](const std::vector<u8>& slots) {
    return b.space == kRootCbvSpace && reg <= 255 && std::ranges::find(slots, static_cast<u8>(reg)) != slots.end();
  };
  switch (b.kind) {
    case 2: return (b.space == kUserDataSpace && reg == 0 && host.user_data_dwords() > 0) || root(host.root_cbvs);
    case 4: return root(host.root_srvs) && (reg <= 255 && is_rtas_slot(static_cast<u8>(reg))) == b.structure;
    case 7: return root(host.root_uavs);
    case 1: return b.space == kSamplerSpace && reg < host.static_samplers.size();
    default: return false;
  }
}

u64 fnv1(std::span<const u8> bytes) noexcept {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const u8 b : bytes) h = (h * 0x0000'0100'0000'01b3ull) ^ b;
  return h;
}

NvidiaShadowPolicy nvidia_shadow_policy(std::string_view hash, std::string_view stage,
                                        std::optional<std::string_view> env_override,
                                        std::optional<u32> driver_version, bool is_blackwell, bool has_od) {
  if (stage != "compute" || hash != "191ecaed66eea3b1") return NvidiaShadowPolicy::UseO3;
  if (env_override) {
    std::string v(switches::detail::trimmed(*env_override));
    std::ranges::transform(v, v.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; });
    if (v == "1" || v == "o3" || v == "on") return NvidiaShadowPolicy::UseO3;
    if (v == "od") return has_od ? NvidiaShadowPolicy::UseOd : NvidiaShadowPolicy::UseO3;
    if (v == "0" || v == "off" || v == "skip") return NvidiaShadowPolicy::SkipByOverride;
  }
  if (is_blackwell && driver_version && *driver_version >= 61600 && *driver_version < 62100)
    return has_od ? NvidiaShadowPolicy::UseOd : NvidiaShadowPolicy::SkipMissingOd;
  return NvidiaShadowPolicy::UseO3;
}

std::expected<usize, std::string> use_folder(const fs::path& dir) {
  const std::lock_guard guard(g_lock);
  g_read_identity = folder_identity(dir);
  hold_folder(read(dir));
  g_heap.clear();
  if (!g_folder->has_value()) return std::unexpected(g_folder->error());
  return (*g_folder)->size();
}

}  // namespace detail

}  // namespace larp::gpu::shader_replace
