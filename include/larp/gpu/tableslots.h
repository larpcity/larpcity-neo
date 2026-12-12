// Diagnostics (port of larp-gpu tableslots.rs): the view slots a material's
// texture-index table names, by what the title's record of each slot names
// when the title hands the table to the card.
//
// A program that takes a texture's slot number from data samples whatever that
// slot shows: neither the console's code nor its translation tests the slot
// (the resolve programs read the hit geometry's material table). The title's
// one pool serves texture, buffer and constant views, so a table that names a
// slot after its view was freed names, once the pool has handed the slot out
// again, a view of any kind.
#pragma once

#include <span>
#include <string>

#include "larp/core/base.h"

namespace larp::gpu::tableslots {

inline constexpr usize kBind = 0;
inline constexpr usize kHit = 1;
inline constexpr usize kPlaces = 2;

enum class Kind : u8 {
  Texture = 0,
  NullTexture = 1,
  Unordered = 2,
  Buffer = 3,
  Constant = 4,
  Waiting = 5,
  Ended = 6,
  Empty = 7,
  OtherWord = 8,
  Outside = 9,
};
inline constexpr usize kKinds = 10;

struct NamedResult {
  Kind kind = Kind::Outside;
  std::string detail;
};

struct Hooks {
  NamedResult (*named)(u64 handle) = nullptr;
  u64 (*current_frame)() = nullptr;
  // Optional debug-line sink for tests; null uses LARP_LOG(Debug, "gpu", ...).
  void (*log_line)(const std::string& line) = nullptr;
};

void set_hooks(const Hooks& hooks) noexcept;
void reset_for_test() noexcept;

// Records every slot of `slots` in `table_addr` of `material` at `place`
// (`kBind` or `kHit`), numbered from `base` in steps of 32 bytes.
void table(usize place, uptr material, uptr table_addr, u64 base, std::span<const u32> slots);

// Emits the per-frame and cumulative material-table diagnostic lines and resets
// the per-interval atomic counters.
void line(double frames);

namespace detail {
[[nodiscard]] u64 tables_count(usize place) noexcept;
[[nodiscard]] u64 entry_count(usize place, Kind kind) noexcept;
[[nodiscard]] usize seen_count() noexcept;
[[nodiscard]] u64 not_kept_count() noexcept;
}  // namespace detail

}  // namespace larp::gpu::tableslots
