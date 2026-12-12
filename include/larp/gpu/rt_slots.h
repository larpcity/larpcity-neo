// Host ray tracing (part of the port of larp-gpu rt.rs): the title's view-heap
// slots that hold a structure view.
//
// Such a slot shows, at the same host index, the host top level at that
// view's address: for programs that pick their structure from the heap by an
// index they read from memory. A top level's name is its card address and
// never changes, so a slot shows the layer's empty top level until the first
// build there has run (`remade`, once per top level, when that build's
// submission has finished), and that address from then on; a build
// afterwards is in place and changes only what the slot keeps (`shown_built`).
//
// What a slot shows (the buffer, its span, the bottom levels it holds) is
// kept type-erased; what it showed before is retired (let go once the
// submissions running now have finished).
//
// Not here: the builds that call shown_built, the descriptor writes, and the
// rest of rt.rs.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::rt {

// A top level as a heap slot shows and keeps it.
struct Shown {
  std::shared_ptr<void> resource;
  u64 gpu = 0;
  std::shared_ptr<void> span;
  std::shared_ptr<void> holds;
};

struct SlotsHooks {
  // The empty top level, once host ray tracing is made.
  std::optional<Shown> (*empty)() = nullptr;
  // Writes a structure view of `gpu` at the host slot `at`; false: no host.
  bool (*write_view)(u64 at, u64 gpu) = nullptr;
  // host::retire: let go once the submissions running now have finished.
  void (*retire)(std::shared_ptr<void> what) = nullptr;
  // descriptor: the title address of the structure view the title slot
  // `handle` holds now; none when it holds another view.
  std::optional<u64> (*structure_view_at)(u64 handle) = nullptr;
  // descriptor: makes the host slot of the title slot `handle` again.
  void (*remake)(u64 handle) = nullptr;
  // The top level mapped at `title` now (its buffer, span and holds): none
  // when none stands there.
  std::optional<Shown> (*top_at)(u64 title) = nullptr;
  // A dispatch dropped before host ray tracing is made (counted for `hash`).
  void (*dropped)(std::string_view hash) = nullptr;
};
void set_slots_hooks(const SlotsHooks& hooks) noexcept;

// Makes the host slot at `at` for the title slot `handle`, which holds a
// structure view of the top level at `title`: of the newest top level built
// there, else of the empty one. What the slot keeps (its resource); none
// before host ray tracing is made (the slot is made null, and made again at
// the first bind of a program that reads it).
[[nodiscard]] std::shared_ptr<void> show(u64 handle, u64 title, u64 at);

// The top level at `dest` was built into `shown.gpu`: if the slots of `dest`
// show it already (built in place), they keep what it holds now and nothing
// is returned; else (its first build) what the slots are to show once the
// build's submission has finished: pass it to `remade` then.
[[nodiscard]] std::optional<Shown> shown_built(u64 dest, const Shown& shown);

// The submission that built the top level at `dest` has finished: the slots
// of `dest` show it (those the title wrote with another view since leave).
void remade(u64 dest, Shown shown);

// At a bind of a program that picks structures from the view heap: the
// slots made before host ray tracing was ready are made, and `keep` gets what
// every slot shows and the structure at each slot's title address now. False
// before host ray tracing is made: the dispatch is dropped.
using Keep = std::function<void(const std::shared_ptr<void>&)>;
[[nodiscard]] bool heap_structures(std::string_view hash, const Keep& keep);

// The newest top level built at `dest` stops being shown (it ended).
void ended_shown(u64 dest);

struct SlotCounts {
  u64 host = 0, empty = 0;
  u64 retired = 0, run = 0, unready = 0, dispatches = 0, none_shown = 0;
};
[[nodiscard]] SlotCounts slot_counts();

namespace detail {
void reset_slots_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
