// Host ray tracing (part of the port of larp-gpu rt.rs): the top level a
// translated query binds, and the counts by program.
//
// - `structure`: the host top level a structure view names for a dispatch,
//   the host structure mapped at the title's address, else the empty one;
//   kept alive with what it holds (its buffer, span, the bottom levels' holds
//   and copies, its instance array) until the list is reset. Beside it, its
//   instance array's address: the pool's start for the empty top level or one
//   with no instances (no hit there, so it is not read). None before host ray
//   tracing is made: the dispatch is dropped (said once).
// - `walks_bound`, `walks_unbuilt`: a program that runs with its walks, said
//   once a program.
// - The counts, by program of the site table: views bound to a host top
//   level, to the empty one, dispatches dropped, dispatches bound with their
//   walks. (Diagnostics builds' counts of programs outside the table are not
//   ported.)
//
// Not here: the rest of rt.rs.
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::rt {

struct BindHooks {
  // Host ray tracing is made: its pool's and empty top level's card
  // addresses; false before.
  bool (*made)(u64& pool, u64& empty) = nullptr;
  // `list` keeps the empty top level until it is reset.
  void (*keep_empty)(void* list) = nullptr;
  // `list` keeps `held` until it is reset.
  void (*hold)(void* list, std::shared_ptr<const void> held) = nullptr;
  // The first time `list` sees `key` since its reset.
  bool (*first)(void* list, const void* key) = nullptr;
};
void set_bind_hooks(const BindHooks& hooks) noexcept;

struct Binding {
  u64 gpu = 0;
  // Its instance array (kSlotInstances + view).
  u64 array = 0;
};
// The top level for the structure view of program `hash` (as logs name it)
// at title address `title` (none: unbound), kept on `list`.
[[nodiscard]] std::optional<Binding> structure(void* list, std::optional<u64> title, std::string_view hash);

// A listed program bound with its walks (its translation without queries).
void walks_bound(std::string_view hash);
// A program that reads title memory by address and traces no host
// structure is bound for a dispatch.
void walks_unbuilt(std::string_view hash);

enum ProgramCount : u8 { kBoundHost, kBoundEmpty, kDropped, kWalksBound };
// The counts of the program at place `k` of the site table.
[[nodiscard]] std::array<u64, 4> program_counts(usize k);

namespace detail {
void reset_bind_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
