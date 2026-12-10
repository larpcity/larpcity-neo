// Which title memory the title wrote since a host copy took it (port of
// larp-gpu watch.rs; decision 0007, "Copies of title memory").
//
// The runtime reserves title GPU memory with write watching (larp-hle xmem),
// so the kernel keeps a dirty bit per 4 KiB page; asking for a range's written
// pages also clears them. Host copies of the same memory can overlap (nested
// buffers, textures in buffers), so what one asks is kept here for the others:
// a journal of each page's last write, numbered by the asking. A submission's
// refreshes ask the kernel ahead (ask_ahead) or once for the whole submission
// (ask_once, until ask_once_end); writes then answers ranges inside those
// askings from the journal, without another kernel call.
//
// Physical-page views (xmem's sections) cannot be write-watched. There a copy
// leaves each 64 KiB block it took read-only (the guards), and our vectored
// handler takes the first write: it notes the block as written and gives the
// write access back. The runtime tells us when it maps or unmaps views
// (title_memory_remapped), which resets their protection. Blocks found wholly
// uncommitted are skipped while they remain so. The other addresses of a
// guarded block's bytes (aliases) are made read-only with it. Our own writes
// into title memory open the guards first (writing, our_write, opening), and
// reads of title memory in place keep apart from changes of its mapping where
// their bytes meet (title_memory_reading, title_memory_remapping).
//
// A system call writing into a guarded block fails (none is known to).
//
// titleviews (the aliases of a block's bytes, the views gone) comes through
// WatchHooks. The diagnostics parts (vmcalls, copystat, writers, the calls'
// log, observe) and stall's notes of waits are not ported.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::watch {

// The unit tracked and copied: 64 KiB, the console's page (the kernel's 4 KiB
// pages fold into it).
inline constexpr usize kPage = usize{64} << 10;
// The kernel's page, the unit of its answers.
inline constexpr usize kKernelPage = 4096;
// Ranges of one submission closer than this (pages) are asked about together.
inline constexpr usize kAheadGap = (usize{8} << 20) / kPage;
// The most one asking covers (pages).
inline constexpr usize kAheadMax = (usize{1} << 30) / kPage;

// A page shown at more addresses than this is guarded at the address a copy
// took alone.
inline constexpr usize kManyViews = 64;

struct WatchHooks {
  // titleviews::aliases_of_block(address): the other addresses showing the
  // bytes of the block at `address`.
  std::vector<usize> (*aliases_of_block)(usize address) = nullptr;
  // titleviews::aliases_of_range(at, len, fewer_than, each).
  void (*aliases_of_range)(usize at, usize len, usize fewer_than, const std::function<void(usize)>& each) = nullptr;
  // titleviews::views_gone(at, len).
  void (*views_gone)(usize at, usize len) = nullptr;
  // host::on_wine (null: ntdll exports wine_get_version).
  bool (*on_wine)() = nullptr;
};
void set_watch_hooks(const WatchHooks& hooks) noexcept;

// What writes and asked answer: the asking that stands, and the pages of the
// range written since tracking began with the asking that last found each.
struct Written {
  u64 asking = 0;
  std::vector<std::pair<usize, u64>> pages;
  friend bool operator==(const Written&, const Written&) = default;
};

// Whether a submission-wide ask_once stands now.
[[nodiscard]] bool kept() noexcept;
// Asks the kernel about many ranges [start, end) at once, before the writes of
// each: ranges close together are one asking, and writes then answers from
// the journal until ask_ahead_done. Ranges that are not write-watched, or lie
// alone, are left to writes.
void ask_ahead(std::span<const std::pair<usize, usize>> ranges);
// The submission's refreshes are done: writes asks the kernel again.
void ask_ahead_done();
// A submission asks the kernel once, before its first refresh, about every
// range its lists refresh, and that asking stands until ask_once_end.
void ask_once(std::span<const std::pair<usize, usize>> ranges);
// The submission's one asking stands no longer.
void ask_once_end();
// We wrote title memory [at, at + len) while a submission's one asking stands:
// its pages count as written after that asking.
void wrote(usize at, usize len);
// What writes would say of [start, end) from the journal alone, if the range
// lies in one asked ahead; none if the kernel would have to be asked.
[[nodiscard]] std::optional<Written> asked(usize start, usize end);
// The pages of [start, end) (whole pages) as last written, and this asking's
// number; none if the memory is neither write-watched nor view memory.
[[nodiscard]] std::optional<Written> writes(usize start, usize end);

// Since the last frame line: the time threads waited for the guards' lock and
// the journal's (microseconds), and the waits of 100 us or more.
[[nodiscard]] std::array<u64, 4> lock_waits() noexcept;

// ---- The guards of view memory ----

// The runtime mapped a view at [at, at + len) of bytes other views show: the
// guarded blocks of the same bytes elsewhere are noted written.
void views_mapped(usize at, usize len);
// 0 if every block of [at, at + len) is read-only by our hand and not
// remapped since (so readable in place, no fault); else why not: 1 the
// guards' lock is held, 2 some block is view memory the guards know but not
// read-only by us now, 3 some block is memory the guards do not keep.
[[nodiscard]] u8 read_only_why(usize at, usize len);
// Before our writes into title memory at `ranges` (address, length): all
// their guarded blocks get write access back together (what shaders wrote
// goes back there).
void opening(std::span<const std::pair<usize, usize>> ranges);

// Our own write into title memory [at, at + len) through the kernel (which
// does not fault into our handler): its guarded blocks are opened when made;
// the consumers are told when it goes, once the bytes are in.
class [[nodiscard]] Writing {
 public:
  Writing(usize at, usize len);
  ~Writing();
  Writing(const Writing&) = delete;
  Writing& operator=(const Writing&) = delete;

 private:
  usize at_, len_;
};
[[nodiscard]] inline Writing writing(usize at, usize len) { return Writing(at, len); }

namespace detail {
// our_write's two halves: the notes and opening with the guards' lock taken,
// and what follows the write.
[[nodiscard]] std::unique_lock<std::mutex> our_write_begins(usize at, usize len);
void our_write_ends(usize at, usize len);
}  // namespace detail

// writing and then our own write `write` into title memory [at, at + len),
// with the guards' lock held from the opening until the bytes are in (another
// thread's guarding could otherwise make the opened blocks read-only again
// before the bytes went in).
template <typename F>
auto our_write(usize at, usize len, F&& write) {
  auto held = detail::our_write_begins(at, len);
  if constexpr (std::is_void_v<decltype(write())>) {
    write();
    held.unlock();
    detail::our_write_ends(at, len);
  } else {
    auto r = write();
    held.unlock();
    detail::our_write_ends(at, len);
    return r;
  }
}

// Before the runtime writes title memory [at, at + len) (a file read into it,
// a storage read and its decode): the guarded blocks are opened, nothing told.
void kernel_write_begins(usize at, usize len);
// After kernel_write_begins: the runtime's write is done, whole or in part.
void kernel_wrote(usize at, usize len);

// ---- Reads in place and changes of mapping ----

// A read of title memory in place under way; ends when it goes.
class [[nodiscard]] Reading {
 public:
  explicit Reading(u64 id) : id_(id) {}
  Reading(Reading&& o) noexcept : id_(std::exchange(o.id_, 0)) {}
  Reading& operator=(Reading&&) = delete;
  ~Reading();

 private:
  u64 id_;
};
// A change of title memory's mapping under way; ends when it goes.
class [[nodiscard]] Remapping {
 public:
  explicit Remapping(u64 id) : id_(id) {}
  Remapping(Remapping&& o) noexcept : id_(std::exchange(o.id_, 0)) {}
  Remapping& operator=(Remapping&&) = delete;
  ~Remapping();

 private:
  u64 id_;
};
// The runtime is about to change the mapping of [at, at + len): waits for the
// reads in place there and for changes under way there, and keeps new reads
// out until it goes. A thread that faults on the bytes meanwhile waits for it.
[[nodiscard]] Remapping title_memory_remapping(usize at, usize len);
// A read of [at, at + len) in place: waits for changes of mapping there.
[[nodiscard]] Reading title_memory_reading(usize at, usize len);
// As title_memory_reading, none (no wait) if a change is under way there.
[[nodiscard]] std::optional<Reading> title_memory_reading_now(usize at, usize len);
// The runtime mapped or unmapped views at [at, at + len): their protection is
// the runtime's again, and what the guards knew of them is forgotten.
void title_memory_remapped(usize at, usize len);
// The runtime made views at [at, at + len) again (their pages unchanged).
void title_memory_view_again(usize at, usize len);

// Counts of the runtime's view calls, for the frame line.
enum class ViewShort : u8 { Section, Place, Placeholders, Joined };
void title_memory_view_short(ViewShort why, usize n);
void title_memory_view_call(bool map, usize pages, usize alive);
void title_memory_view_cut(usize again);
// Since the start: view calls (maps, their pages, unmaps, their pages, cuts,
// their pages mapped again, faults waited out, faults on pages there again,
// and the four shorts), and remaps (count, microseconds waited, microseconds
// held).
[[nodiscard]] std::array<u64, 12> view_calls() noexcept;
[[nodiscard]] std::array<u64, 3> remaps() noexcept;
// Since the start: blocks found with other views when guarded, guarded blocks
// noted written for a view mapped, pages left to one view (kManyViews).
[[nodiscard]] std::array<u64, 3> aliases() noexcept;
// For stall: whether the guards' lock and the journal's are held now, and
// what can be seen of the spans without waiting.
struct LocksState {
  bool guards_held = false, journal_held = false;
  std::string spans;
};
[[nodiscard]] LocksState locks_state();

namespace detail {

using Runs = std::vector<std::pair<usize, usize>>;
// Sorts and merges overlapping or adjacent [first, last) page runs.
void normalize_ahead(Runs& ahead);
// Inserts [first, last) into normalized runs, merging in place.
void insert_ahead_run(Runs& ahead, usize first, usize last);
// Whether normalized runs cover [first, last).
[[nodiscard]] bool ahead_covers(const Runs& ahead, usize first, usize last) noexcept;
// Asks about the ranges of `ranges` not yet covered by `ahead`, merging each
// successful ask at once; the (first, last) page pairs asked.
template <typename IsView, typename Ask>
Runs ask_once_uncovered(Runs& ahead, std::span<const std::pair<usize, usize>> ranges, IsView&& is_known_view,
                        Ask&& ask);
// First block of [first, last) absent from `set`, or `last`.
[[nodiscard]] usize first_missing(const std::set<usize>& set, usize first, usize last);
// The maximal runs of blocks of [first, last) absent from `set`.
[[nodiscard]] Runs missing_runs(const std::set<usize>& set, usize first, usize last);
// Page of an address, rounding up without overflow.
[[nodiscard]] constexpr usize page_up(usize end) noexcept { return end / kPage + (end % kPage != 0 ? 1 : 0); }
// The guards' state, for tests.
struct Guards {
  // Blocks we made read-only.
  std::set<usize> protected_;
  // Of those, the ones not written since a copy took them.
  std::set<usize> clean;
  // Blocks already copied as zeros, skipped while wholly uncommitted.
  std::set<usize> absent;
  // Alias block -> the guarded blocks whose bytes it shows, and the reverse.
  std::map<usize, std::set<usize>> alias;
  std::map<usize, std::set<usize>> alias_of;
  // Blocks found to be view memory by a guarding, until remapped.
  std::set<usize> views;
  // With hot on: when each guarded block was last made read-only, and hot
  // blocks -> until when they rest unguarded.
  std::map<usize, std::chrono::steady_clock::time_point> guarded_at;
  std::map<usize, std::chrono::steady_clock::time_point> hot;
};
// open's notes on `g`; the blocks to give write access back to go into
// `to_open`. Whether any was guarded.
bool open_into(Guards& g, usize start, usize end, std::vector<usize>& to_open);
// The guards as they are (a copy, tests).
[[nodiscard]] Guards guards_now();
// Whether `[start, end)` is view memory (the first pages there decide).
[[nodiscard]] bool is_view(usize start, usize end);
// The LARP_GUARD_HOT value: how long a block written soon after its guarding
// rests unguarded (none: off). `on_wine`: the default 20 ms.
[[nodiscard]] std::optional<std::chrono::nanoseconds> parse_hot(std::optional<std::string_view> value, bool on_wine);
// Forgets the journal and the guards (tests; the protections stay).
void reset_for_test();

template <typename IsView, typename Ask>
Runs ask_once_uncovered(Runs& ahead, std::span<const std::pair<usize, usize>> ranges, IsView&& is_known_view,
                        Ask&& ask) {
  Runs added;
  for (const auto& [start, end] : ranges) {
    if (start >= end) continue;
    const usize first = start / kPage, last = page_up(end);
    if (ahead_covers(ahead, first, last)) continue;
    if (is_known_view(first)) continue;
    if (ask(first, last)) {
      added.emplace_back(first, last);
      insert_ahead_run(ahead, first, last);
    }
  }
  return added;
}

}  // namespace detail

}  // namespace larp::gpu::watch
