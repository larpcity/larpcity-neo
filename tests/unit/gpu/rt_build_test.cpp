// Host ray tracing (rt.rs): each job's build decided before it is recorded:
// updates without a structure made full builds, where it is built, a
// reserved block's span, scratch, size, post-build qwords, and where a title
// ask for a compacted size is answered.
#include "check.h"
#include "larp/gpu/rt_build.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace rt = larp::gpu::rt;

namespace {

rt::Job job(bool top, u32 flags) {
  rt::Job j;
  j.dest = 0xA000;
  j.top = top;
  j.flags = flags;
  j.info.ResultDataMaxSizeInBytes = 1000;
  j.info.ScratchDataSizeInBytes = 600;
  j.info.UpdateScratchDataSizeInBytes = 100;
  return j;
}

rt::Standing standing(bool top, bool updatable, u64 size, bool leased = false) {
  return rt::Standing{top, updatable, size, 0x5000, leased, false};
}

}  // namespace

TEST(gpu_rt_an_update_without_a_structure_is_a_full_build) {
  rt::detail::reset_build_for_test();
  u64 scratch = 0;
  const rt::Placing title{true, std::nullopt, std::pair<u64, u64>{0x9000, 600}, false};
  auto p = rt::plan_build(job(false, 0x21), std::nullopt, title, scratch);
  CHK(!p.updating && p.flags == 0x1 && p.kind == rt::BuildKind::Build && p.title_scratch == 0x9000u && !p.refused);
  // Of another level, or not updatable: the same.
  CHK(!rt::plan_build(job(false, 0x21), standing(true, true, 900), title, scratch).updating);
  CHK(!rt::plan_build(job(false, 0x21), standing(false, false, 900), title, scratch).updating);
  p = rt::plan_build(job(false, 0x21), standing(false, true, 900), title, scratch);
  CHK(p.updating && p.kind == rt::BuildKind::Update);
  CHK(rt::plan_build(job(true, 0), std::nullopt, title, scratch).kind == rt::BuildKind::Top);
  const auto c = rt::build_counts();
  CHK(c.update_without == 3 && c.builds == 3 && c.updates == 1 && c.tops == 1);
}

TEST(gpu_rt_where_a_job_is_built_and_its_scratch) {
  rt::detail::reset_build_for_test();
  u64 scratch = 0;
  // A rehydrate: in place in a large enough slab range, else a new range;
  // its scratch from the layer's, on 256.
  const rt::Placing rehydrate{false, std::nullopt, std::nullopt, true};
  auto p = rt::plan_build(job(false, 0), standing(false, false, 1000, true), rehydrate, scratch);
  CHK(p.where == rt::Where::InPlace && !p.title_scratch && p.layer_scratch == 0 && scratch == 768);
  CHK(p.kind == rt::BuildKind::Rehydrate);
  p = rt::plan_build(job(false, 0), standing(false, false, 999, true), rehydrate, scratch);
  CHK(p.where == rt::Where::NewLease && p.layer_scratch == 768 && scratch == 1536);
  CHK(rt::plan_build(job(false, 0), standing(false, false, 1000, false), rehydrate, scratch).where == rt::Where::NewLease);
  CHK(rt::plan_build(job(false, 0), standing(true, false, 1000, true), rehydrate, scratch).where == rt::Where::NewLease);
  CHK(rt::build_counts().in_place == 1);
  // The title's scratch short of what the host needs: refused.
  const rt::Placing short_scratch{true, std::nullopt, std::pair<u64, u64>{0x9000, 599}, false};
  CHK(rt::plan_build(job(false, 0), std::nullopt, short_scratch, scratch).refused.has_value());
  // An update needs only the update scratch.
  CHK(!rt::plan_build(job(false, 0x21), standing(false, true, 900), short_scratch, scratch).refused);
  // A reserved block's span: an update writes the standing structure's bytes.
  const rt::Placing spanned{true, 950, std::pair<u64, u64>{0x9000, 600}, false};
  CHK(rt::plan_build(job(false, 0), std::nullopt, spanned, scratch).refused.has_value());
  CHK(!rt::plan_build(job(false, 0x21), standing(false, true, 900), spanned, scratch).refused);
  const auto c = rt::build_counts();
  CHK(c.scratch_short == 1 && c.larger == 1);
}

TEST(gpu_rt_sizes_slots_and_compacted_size_answers) {
  rt::detail::reset_build_for_test();
  u64 scratch = 0;
  const rt::Placing title{true, std::nullopt, std::pair<u64, u64>{0x9000, 600}, false};
  const auto s = standing(false, true, 900);
  const auto build = rt::plan_build(job(false, 0x3), s, title, scratch);
  const auto update = rt::plan_build(job(false, 0x23), s, title, scratch);
  const auto plain = rt::plan_build(job(false, 0x1), s, title, scratch);
  CHK(rt::built_size(build, job(false, 3), s, std::nullopt) == 1000);
  CHK(rt::built_size(update, job(false, 0x23), s, std::nullopt) == 900);
  CHK(rt::built_size(build, job(false, 3), s, 1024) == 1024);
  // One qword a compactable structure; an update's is its newest update's.
  u32 next = 0;
  auto a = rt::slots_of(build, true, next);
  auto b = rt::slots_of(update, true, next);
  auto n = rt::slots_of(plain, true, next);
  CHK(a.compacted == 0u && !a.updated && !b.compacted && b.updated == 1u && !n.compacted && !n.updated && next == 2);
  CHK(!rt::slots_of(build, false, next).compacted && next == 2);
  // Answers.
  CHK(rt::answer(plain, false, true, {}) == rt::Answer::Unflagged);
  CHK(rt::answer(build, false, false, {}) == rt::Answer::NoBuffer);
  CHK(rt::answer(build, true, true, {true, true, true}) == rt::Answer::Piece);
  CHK(rt::answer(build, true, true, {false, true, false}) == rt::Answer::Staging);
  CHK(rt::answer(build, true, true, {false, false, false}) == rt::Answer::NoCopy);
  CHK(rt::answer(build, true, true, {false, false, true}) == rt::Answer::Copy);
  const auto c = rt::build_counts();
  CHK(c.post_unflagged == 1 && c.post_no_buffer == 1 && c.post_pieces == 1 && c.post_no_copy == 1 && c.post_given == 1);
}
