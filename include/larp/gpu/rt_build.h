// Host ray tracing (part of the port of larp-gpu rt.rs): how each job of a
// call is built, decided before the build is recorded.
//
// - An update with no structure of its level that takes updates standing at
//   its destination is made a full build (counted).
// - Where it is built: a build's at its destination in its block (the
//   console's structure the same bytes; an update in place there); a
//   rehydrate's (a prebuilt structure) into the mapped one's slab range where
//   that is one and large enough (in place, as the console's rehydrate is),
//   else into a new range.
// - In a reserved block the build writes only the bytes its span was taken
//   for: more is refused as larger than its range.
// - Its scratch: the title's range (refused when shorter than the host
//   needs: an update the layer made a full build needs the full build's), or
//   for a rehydrate a range of the layer's scratch buffer on 256 bytes.
// - Its size: a slab range's length; an update's the structure's; else the
//   host's full size.
// - Its compacted size's qword: one of the call's post-build buffer for each
//   structure built with ALLOW_COMPACTION. An update keeps the full build's
//   qword of the structure it updates, and its own is its newest update's.
//
// And after the builds (give_sizes): each title ask for a compacted size is
// answered by where it lies: refused at a piece's address; a slot of the
// title's staging buffer (memory the card owns) gets the size stored when
// the list has run and remembers its answer; else copied into the
// destination's host copy, which must be one the title's CPU reads back.
//
// Not here: the recording of the builds, and the rest of rt.rs.
#pragma once

#include <optional>
#include <string_view>

#include "larp/gpu/rt_jobs.h"

namespace larp::gpu::rt {

inline constexpr u32 kAllowUpdate = 0x1;
inline constexpr u32 kAllowCompaction = 0x2;
inline constexpr u32 kPerformUpdate = 0x20;

// What stands at a job's destination now, as the build decides by it.
struct Standing {
  bool top = false;
  bool updatable = false;
  u64 size = 0;
  u64 gpu = 0;
  // In a slab range of its own (a prebuilt structure's).
  bool leased = false;
  // Its newest update's compacted size, written, is not its full build's.
  bool resized = false;
};

enum class Where : u8 {
  // At the destination in its block.
  Block,
  // In the standing structure's slab range.
  InPlace,
  // In a new slab range.
  NewLease,
};

enum class BuildKind : u8 { Build, Update, Top, Rehydrate };

// The decision for one job; `refused` set when it is not built (the
// structure at its destination is lost).
struct BuildPlan {
  u32 flags = 0;
  bool updating = false;
  bool compactable = false;
  Where where = Where::Block;
  // The title's scratch (a host address), or an offset in the layer's.
  std::optional<u64> title_scratch;
  u64 layer_scratch = 0;
  BuildKind kind = BuildKind::Build;
  std::optional<std::string_view> refused;
};

// The job's facts the plan needs beyond the Job: built into a block (a
// build's) or not (a rehydrate's); the bytes its span was taken for (a
// reserved block); the title's scratch range (host address, bytes).
struct Placing {
  bool in_block = true;
  std::optional<u64> spanned;
  std::optional<std::pair<u64, u64>> scratch;
  bool rehydrate = false;
};

// Plans `job`: `layer_scratch_len` is the call's layer scratch so far (a
// rehydrate's range is taken from it).
[[nodiscard]] BuildPlan plan_build(const Job& job, const std::optional<Standing>& standing, const Placing& placing,
                                   u64& layer_scratch_len);

// The size the record keeps: a slab range's length (`lease_len`), an update's
// the standing structure's, else the host's full size.
[[nodiscard]] u64 built_size(const BuildPlan& plan, const Job& job, const std::optional<Standing>& standing,
                             std::optional<u64> lease_len) noexcept;

// The post-build qwords of a call: for each structure built with
// ALLOW_COMPACTION the next one. The record's (compacted, updated) slots: an
// update keeps the standing structure's full build qword and its own is its
// newest update's.
struct Slots {
  std::optional<u32> compacted;  // a new full build's own (else none: kept)
  std::optional<u32> updated;
};
[[nodiscard]] Slots slots_of(const BuildPlan& plan, bool has_post, u32& next) noexcept;

// Where a title ask for a compacted size at `dest` is answered.
enum class Answer : u8 {
  // At a piece's address: not memory; refused.
  Piece,
  // A slot of the title's staging buffer: stored after the list has run, and
  // remembered for the title's copy of it.
  Staging,
  // Copied into the destination's host copy.
  Copy,
  // No host copy the title's CPU reads: not answered.
  NoCopy,
  // Built without ALLOW_COMPACTION, or no post-build buffer.
  Unflagged,
  NoBuffer,
};
struct AnswerFacts {
  bool piece = false;
  bool owned = false;
  // A host copy of 8 bytes there, not the card's own memory nor uploaded.
  bool readable_copy = false;
};
[[nodiscard]] Answer answer(const BuildPlan& plan, bool has_slot, bool has_post, const AnswerFacts& facts) noexcept;

struct BuildCounts {
  u64 builds = 0, updates = 0, tops = 0, rehydrates = 0;
  u64 update_without = 0, in_place = 0, larger = 0, scratch_short = 0, update_resized = 0;
  u64 post_unflagged = 0, post_no_buffer = 0, post_no_copy = 0, post_given = 0, post_pieces = 0;
};
[[nodiscard]] BuildCounts build_counts();

namespace detail {
void reset_build_for_test();
}  // namespace detail

}  // namespace larp::gpu::rt
