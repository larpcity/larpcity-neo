#include "larp/gpu/tableslots.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <format>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

#include "larp/core/log.h"

namespace larp::gpu::tableslots {
namespace {

constexpr u64 kStep = 32;
constexpr usize kKept = 1u << 16;
constexpr u64 kSaid = 80;

constexpr std::array<const char*, kPlaces> kPlaceNames = {
    "a draw's bind",
    "a hit record",
};

constexpr std::array<const char*, kKinds> kKindNames = {
    "a texture view",
    "a null texture view of the title's",
    "an unordered-access view of a texture",
    "a buffer view",
    "a constant view",
    "a freed slot held back from the pool",
    "a record whose view has ended",
    "no record, first word 0",
    "no record, another first word",
    "no slot of the view heap",
};

struct Key {
  u8 place = 0;
  uptr table = 0;
  u16 entry = 0;
  u32 slot = 0;
  u8 kind = 0;

  auto operator<=>(const Key&) const = default;
};

struct Seen {
  u64 first_frame = 0;
  u64 last_frame = 0;
  u64 times = 0;
  uptr material = 0;
};

std::array<std::atomic<u64>, kPlaces> g_tables{};
std::array<std::array<std::atomic<u64>, kKinds>, kPlaces> g_entries{};
std::array<std::atomic<u64>, kKinds> g_said_of{};
std::atomic<u64> g_not_kept{0};

std::mutex g_seen_mu;
std::map<Key, Seen> g_seen;

std::mutex g_hooks_mu;
Hooks g_hooks{};

Hooks load_hooks() {
  std::lock_guard lock(g_hooks_mu);
  return g_hooks;
}

void emit_debug(const Hooks& hooks, const std::string& msg) {
  if (hooks.log_line) {
    hooks.log_line(msg);
  } else {
    log_text(Level::Debug, "gpu", msg);
  }
}

bool is_texture_like(Kind kind) noexcept {
  return kind == Kind::Texture || kind == Kind::NullTexture;
}

bool is_long_tracked(Kind kind) noexcept {
  return kind == Kind::Buffer || kind == Kind::Constant || kind == Kind::Unordered ||
         kind == Kind::Waiting || kind == Kind::Ended;
}

}  // namespace

void set_hooks(const Hooks& hooks) noexcept {
  std::lock_guard lock(g_hooks_mu);
  g_hooks = hooks;
}

void reset_for_test() noexcept {
  for (auto& t : g_tables) t.store(0, std::memory_order_relaxed);
  for (auto& place : g_entries) {
    for (auto& e : place) e.store(0, std::memory_order_relaxed);
  }
  for (auto& s : g_said_of) s.store(0, std::memory_order_relaxed);
  g_not_kept.store(0, std::memory_order_relaxed);
  std::lock_guard lock(g_seen_mu);
  g_seen.clear();
}

void table(usize place, uptr material, uptr table_addr, u64 base, std::span<const u32> slots) {
  if (place >= kPlaces) return;
  const Hooks hooks = load_hooks();
  g_tables[place].fetch_add(1, std::memory_order_relaxed);
  for (usize entry = 0; entry < slots.size(); ++entry) {
    const u32 slot = slots[entry];
    const u64 handle = base + static_cast<u64>(slot) * kStep;
    const NamedResult res = hooks.named ? hooks.named(handle) : NamedResult{};
    const usize kidx = static_cast<usize>(res.kind);
    if (kidx >= kKinds) continue;
    g_entries[place][kidx].fetch_add(1, std::memory_order_relaxed);
    if (is_texture_like(res.kind)) continue;

    const u64 frame = hooks.current_frame ? hooks.current_frame() : 0;
    bool first = false;
    {
      std::lock_guard lock(g_seen_mu);
      const Key key{static_cast<u8>(place), table_addr, static_cast<u16>(entry), slot,
                    static_cast<u8>(res.kind)};
      if (const auto it = g_seen.find(key); it != g_seen.end()) {
        it->second.last_frame = frame;
        it->second.times += 1;
      } else if (g_seen.size() < kKept) {
        g_seen.emplace(key, Seen{.first_frame = frame, .last_frame = frame, .times = 1, .material = material});
        first = true;
      } else {
        g_not_kept.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (first && g_said_of[kidx].fetch_add(1, std::memory_order_relaxed) < kSaid) {
      const char* sep = res.detail.empty() ? "" : ", ";
      emit_debug(hooks,
                 std::format("material tables: at {} the table at {:#x} of material {:#x} names, in entry {} of {}, "
                             "slot {}: {}{}{}{} (frame {})",
                             kPlaceNames[place], table_addr, material, entry, slots.size(), slot, kKindNames[kidx],
                             sep, res.detail, "", frame));
    }
  }
}

void line(double frames) {
  const Hooks hooks = load_hooks();
  for (usize place = 0; place < kPlaces; ++place) {
    const u64 tables = g_tables[place].exchange(0, std::memory_order_relaxed);
    std::array<u64, kKinds> entries{};
    for (usize k = 0; k < kKinds; ++k) {
      entries[k] = g_entries[place][k].exchange(0, std::memory_order_relaxed);
    }
    if (tables == 0) continue;

    std::string others;
    for (usize k = 0; k < kKinds; ++k) {
      if (entries[k] == 0 || k == static_cast<usize>(Kind::Texture)) continue;
      if (!others.empty()) others += ", ";
      others += std::format("{:.2f} {}", static_cast<double>(entries[k]) / frames, kKindNames[k]);
    }
    if (others.empty()) others = "none";

    emit_debug(hooks,
               std::format("  material tables at {}, per frame: {:.1f} tables, {:.1f} entries that name a texture "
                           "view; others: {}",
                           kPlaceNames[place], static_cast<double>(tables) / frames,
                           static_cast<double>(entries[static_cast<usize>(Kind::Texture)]) / frames, others));
  }

  std::lock_guard lock(g_seen_mu);
  if (g_seen.empty()) return;

  const u64 now = hooks.current_frame ? hooks.current_frame() : 0;
  std::array<std::array<u64, 2>, kKinds> count{};
  std::vector<std::pair<Key, Seen>> tracked;
  for (const auto& [key, s] : g_seen) {
    const usize kidx = key.kind;
    if (kidx < kKinds) {
      count[kidx][0] += 1;
      const u64 age = now >= s.last_frame ? (now - s.last_frame) : 0;
      if (age < 600) count[kidx][1] += 1;
    }
    if (is_long_tracked(static_cast<Kind>(key.kind))) {
      tracked.emplace_back(key, s);
    }
  }

  std::string by;
  for (usize k = 0; k < kKinds; ++k) {
    if (count[k][0] == 0) continue;
    if (!by.empty()) by += ", ";
    by += std::format("{} of {} ({} seen in the last 600 frames)", count[k][0], kKindNames[k], count[k][1]);
  }

  std::sort(tracked.begin(), tracked.end(), [](const auto& a, const auto& b) {
    const u64 span_a = a.second.last_frame >= a.second.first_frame ? (a.second.last_frame - a.second.first_frame) : 0;
    const u64 span_b = b.second.last_frame >= b.second.first_frame ? (b.second.last_frame - b.second.first_frame) : 0;
    if (span_a != span_b) return span_a > span_b;
    return a.first < b.first;
  });

  std::string long_text;
  const usize top_n = std::min<usize>(tracked.size(), 8);
  for (usize i = 0; i < top_n; ++i) {
    const auto& [k, s] = tracked[i];
    if (!long_text.empty()) long_text += "; ";
    long_text += std::format("at {} table {:#x} of material {:#x} entry {} slot {}, {}: frames {} to {}, {} times",
                             kPlaceNames[k.place], k.table, s.material, k.entry, k.slot, kKindNames[k.kind],
                             s.first_frame, s.last_frame, s.times);
  }
  if (long_text.empty()) long_text = "none";

  emit_debug(hooks, std::format("  material tables: entries that named no texture since the start: {}; {} more not "
                                "kept; of a view of another kind, a held-back or an ended one, the 8 seen over the "
                                "most frames: {}",
                                by, g_not_kept.load(std::memory_order_relaxed), long_text));
}

namespace detail {
u64 tables_count(usize place) noexcept {
  return place < kPlaces ? g_tables[place].load(std::memory_order_relaxed) : 0;
}
u64 entry_count(usize place, Kind kind) noexcept {
  const usize kidx = static_cast<usize>(kind);
  return (place < kPlaces && kidx < kKinds) ? g_entries[place][kidx].load(std::memory_order_relaxed) : 0;
}
usize seen_count() noexcept {
  std::lock_guard lock(g_seen_mu);
  return g_seen.size();
}
u64 not_kept_count() noexcept { return g_not_kept.load(std::memory_order_relaxed); }
}  // namespace detail

}  // namespace larp::gpu::tableslots
