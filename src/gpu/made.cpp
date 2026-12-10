// larp_gpu made.rs: host objects made, counted by who asked (see made.h).
#include "larp/gpu/made.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <format>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/heaps.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/texheap.h"

namespace larp::gpu::made {
namespace {

constexpr std::string_view kModule = "larp_gpu::made";

// A call site: the strings are the process's (std::source_location's file
// name is static), as the Rust's `&'static str` and `&'static Location`.
// `what` compares by its text, as Rust's `&str` does: two literals of the
// same spelling are one site even where the compiler made two copies.
struct Site {
  std::string_view what;
  const char* file = nullptr;
  u32 line = 0;
  u32 column = 0;
};

struct SiteHash {
  std::size_t operator()(const Site& site) const noexcept {
    std::size_t h = std::hash<std::string_view>{}(site.what);
    h ^= reinterpret_cast<std::size_t>(site.file) + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= static_cast<std::size_t>(site.line) + 0x9e3779b9u + (h << 6) + (h >> 2);
    h ^= static_cast<std::size_t>(site.column) + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
  }
};

struct SiteEquals {
  bool operator()(const Site& a, const Site& b) const noexcept {
    return a.what == b.what && a.file == b.file && a.line == b.line && a.column == b.column;
  }
};

struct Count {
  u64 made = 0;
  u64 bytes = 0;
};

// One entry a site: what was made, and the source location that asked for it.
std::mutex g_mutex;
std::unordered_map<Site, Count, SiteHash, SiteEquals> g_made;

}  // namespace

namespace detail {

void reset() {
  const std::lock_guard lock(g_mutex);
  g_made.clear();
}

std::string_view file_name(std::string_view file) noexcept {
  const usize at = file.find_last_of("/\\");
  return at == std::string_view::npos ? file : file.substr(at + 1);
}

std::string line(double frames) {
  std::vector<std::pair<Site, Count>> sites;
  {
    const std::lock_guard lock(g_mutex);
    sites.reserve(g_made.size());
    for (const auto& [site, count] : g_made) sites.emplace_back(site, count);
    g_made.clear();
  }
  // Most made first, as the Rust sorts; ties in a fixed order so the line is
  // the same from run to run (the Rust's HashMap order is not).
  std::sort(sites.begin(), sites.end(), [](const auto& a, const auto& b) {
    if (a.second.made != b.second.made) return a.second.made > b.second.made;
    if (a.first.what != b.first.what) return a.first.what < b.first.what;
    const std::string_view af(a.first.file != nullptr ? a.first.file : "");
    const std::string_view bf(b.first.file != nullptr ? b.first.file : "");
    if (af != bf) return af < bf;
    if (a.first.line != b.first.line) return a.first.line < b.first.line;
    return a.first.column < b.first.column;
  });
  u64 all = 0;
  u64 bytes = 0;
  for (const auto& [site, count] : sites) {
    all += count.made;
    bytes += count.bytes;
  }
  std::vector<std::string> said;
  const usize most = std::min<usize>(sites.size(), 16);
  said.reserve(most);
  for (usize i = 0; i < most; ++i) {
    const auto& [site, count] = sites[i];
    said.push_back(std::format("{} at {}:{} {:.2f} ({:.0f} KiB each)", site.what, file_name(site.file),
                               site.line, static_cast<double>(count.made) / frames,
                               static_cast<double>(count.bytes) / static_cast<double>(count.made) / 1024.0));
  }
  const std::array<u64, 5> counts = heaps::counts();
  std::string joined;
  for (usize i = 0; i < said.size(); ++i) {
    if (i != 0) joined += ", ";
    joined += said[i];
  }
  return std::format(
      "host objects made a frame: {:.1f} ({:.2f} MB) at {} places: {}; buffers placed in heaps of ours since the "
      "start: {} ({} given back, {} whose piece is lost), in {} heaps ({} released since the start)",
      static_cast<double>(all) / frames, static_cast<double>(bytes) / frames / 1e6, sites.size(), joined, counts[0],
      counts[1], counts[2], counts[3], counts[4]);
}

}  // namespace detail

void at(const char* what, u64 bytes, const std::source_location& caller) {
  const Site site{std::string_view(what != nullptr ? what : "?"), caller.file_name(), static_cast<u32>(caller.line()),
                  static_cast<u32>(caller.column())};
  const std::lock_guard lock(g_mutex);
  Count& count = g_made[site];
  count.made += 1;
  count.bytes += bytes;
}

void log(double frames) { log_text(Level::Debug, kModule, detail::line(frames)); }

void install() {
  allocators::AllocatorsHooks a = allocators::allocators_hooks();
  a.made_at = [](const char* what, u64 bytes, const std::source_location& caller) { at(what, bytes, caller); };
  allocators::set_allocators_hooks(a);

  heaps::HeapsHooks h = heaps::heaps_hooks();
  h.made_at = [](const char* what, u64 bytes, const std::source_location& caller) { at(what, bytes, caller); };
  heaps::set_heaps_hooks(h);

  host::BufferCalls b = host::buffer_calls();
  b.made_at = [](const char* what, u64 bytes, const std::source_location& caller) { at(what, bytes, caller); };
  host::set_buffer_calls(b);

  texheap::TexheapHooks t = texheap::texheap_hooks();
  t.made_at = [](const char* what, u64 bytes, const std::source_location& caller) { at(what, bytes, caller); };
  texheap::set_texheap_hooks(t);
}

}  // namespace larp::gpu::made
