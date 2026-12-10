// larp-gpu rt.rs: how each job of a call is built (see rt_build.h).
#include "larp/gpu/rt_build.h"

#include <algorithm>
#include <atomic>

namespace larp::gpu::rt {
namespace {

std::atomic<u64> g_builds{0}, g_updates{0}, g_tops{0}, g_rehydrates{0}, g_update_without{0}, g_in_place{0},
    g_larger{0}, g_scratch_short{0}, g_update_resized{0}, g_post_unflagged{0}, g_post_no_buffer{0},
    g_post_no_copy{0}, g_post_given{0}, g_post_pieces{0};

void count(std::atomic<u64>& c, u64 n = 1) { c.fetch_add(n, std::memory_order_relaxed); }

}  // namespace

BuildPlan plan_build(const Job& job, const std::optional<Standing>& standing, const Placing& placing,
                     u64& layer_scratch_len) {
  BuildPlan p;
  p.flags = job.flags;
  if ((p.flags & kPerformUpdate) != 0 && !(standing && standing->top == job.top && standing->updatable)) {
    count(g_update_without);
    p.flags &= ~kPerformUpdate;
  }
  p.updating = (p.flags & kPerformUpdate) != 0;
  p.compactable = (p.flags & kAllowCompaction) != 0;
  const u64 full = job.info.ResultDataMaxSizeInBytes;
  if (placing.in_block) {
    p.where = Where::Block;
  } else if (standing && standing->top == job.top && standing->size >= full && standing->leased) {
    count(g_in_place);
    p.where = Where::InPlace;
  } else {
    p.where = Where::NewLease;
  }
  // In a reserved block the build writes only the bytes its span covers.
  if (placing.spanned) {
    const u64 writes = p.updating && standing ? standing->size : full;
    if (writes > *placing.spanned) {
      count(g_larger);
      p.refused = "larger than its range";
      return p;
    }
  }
  const u64 need = p.updating ? job.info.UpdateScratchDataSizeInBytes : job.info.ScratchDataSizeInBytes;
  if (placing.scratch) {
    // (an update the layer makes a full build needs the full build's
    // scratch, more than the title gave it)
    if (need > placing.scratch->second) {
      count(g_scratch_short);
      p.refused = "scratch short";
      return p;
    }
    p.title_scratch = placing.scratch->first;
  } else {
    p.layer_scratch = layer_scratch_len;
    layer_scratch_len += (std::max<u64>(need, 1) + 255) / 256 * 256;
  }
  if (p.updating && standing && standing->resized) count(g_update_resized);
  p.kind = placing.rehydrate ? BuildKind::Rehydrate
           : job.top        ? BuildKind::Top
           : p.updating     ? BuildKind::Update
                            : BuildKind::Build;
  switch (p.kind) {
    case BuildKind::Rehydrate: count(g_rehydrates); break;
    case BuildKind::Top: count(g_tops); break;
    case BuildKind::Update: count(g_updates); break;
    case BuildKind::Build: count(g_builds); break;
  }
  return p;
}

u64 built_size(const BuildPlan& plan, const Job& job, const std::optional<Standing>& standing,
               std::optional<u64> lease_len) noexcept {
  if (lease_len) return *lease_len;
  if (plan.updating && standing) return standing->size;
  return job.info.ResultDataMaxSizeInBytes;
}

Slots slots_of(const BuildPlan& plan, bool has_post, u32& next) noexcept {
  std::optional<u32> slot;
  if (has_post && plan.compactable) slot = next++;
  if (plan.updating) return Slots{std::nullopt, slot};
  return Slots{slot, std::nullopt};
}

Answer answer(const BuildPlan& plan, bool has_slot, bool has_post, const AnswerFacts& facts) noexcept {
  if (!has_post || !has_slot) {
    if (!plan.compactable) {
      count(g_post_unflagged);
      return Answer::Unflagged;
    }
    count(g_post_no_buffer);
    return Answer::NoBuffer;
  }
  if (facts.piece) {
    count(g_post_pieces);
    return Answer::Piece;
  }
  if (facts.owned) return Answer::Staging;
  if (!facts.readable_copy) {
    count(g_post_no_copy);
    return Answer::NoCopy;
  }
  count(g_post_given);
  return Answer::Copy;
}

BuildCounts build_counts() {
  BuildCounts c;
  c.builds = g_builds.load();
  c.updates = g_updates.load();
  c.tops = g_tops.load();
  c.rehydrates = g_rehydrates.load();
  c.update_without = g_update_without.load();
  c.in_place = g_in_place.load();
  c.larger = g_larger.load();
  c.scratch_short = g_scratch_short.load();
  c.update_resized = g_update_resized.load();
  c.post_unflagged = g_post_unflagged.load();
  c.post_no_buffer = g_post_no_buffer.load();
  c.post_no_copy = g_post_no_copy.load();
  c.post_given = g_post_given.load();
  c.post_pieces = g_post_pieces.load();
  return c;
}

void detail::reset_build_for_test() {
  for (auto* a : {&g_builds, &g_updates, &g_tops, &g_rehydrates, &g_update_without, &g_in_place, &g_larger,
                  &g_scratch_short, &g_update_resized, &g_post_unflagged, &g_post_no_buffer, &g_post_no_copy,
                  &g_post_given, &g_post_pieces})
    *a = 0;
}

}  // namespace larp::gpu::rt
