// A pipeline not made at its draw in play (upstream #2673, make.rs world_load_tests): when the world counts as
// loaded, and which draws go without their pipeline meanwhile.
#include "check.h"
#include "larp/gpu/pipeline_parts.h"

using namespace larp;
namespace mk = larp::gpu::pipeline::make;

TEST(gpu_pipeline_the_world_counts_as_loaded_again_after_a_menu) {
  mk::detail::set_world_for_tests(0, 0, false);
  // 120 gameplay frames and more before the render phases are built: not loaded.
  mk::note_gameplay_frames(150);
  CHECK(!mk::world_loaded());
  mk::detail::set_world_for_tests(150, 0, true);
  CHECK(mk::world_loaded());
  // Two windows with fewer draws: still loaded; a third (a menu, a loading screen): not.
  mk::note_non_gameplay_window();
  mk::note_non_gameplay_window();
  CHECK(mk::world_loaded());
  mk::note_non_gameplay_window();
  CHECK(!mk::world_loaded());
  // 120 gameplay frames again.
  mk::note_gameplay_frames(60);
  CHECK(!mk::world_loaded());
  mk::note_gameplay_frames(60);
  CHECK(mk::world_loaded());
  mk::detail::set_world_for_tests(0, 0, false);
}

TEST(gpu_pipeline_a_draw_in_play_goes_without_its_pipeline_once_unless_asked_for_more) {
  namespace d = mk::detail;
  // Before the world is loaded, and for a lasting one: waited for.
  CHECK(!d::should_skip_wait_in_play(false, false, false, false));
  CHECK(!d::should_skip_wait_in_play(true, true, false, true));
  // In play: the first miss goes without, the second waits.
  CHECK(d::should_skip_wait_in_play(false, true, false, false));
  CHECK(!d::should_skip_wait_in_play(false, true, true, false));
  // LARP_ASYNC_PIPELINES=1: every miss goes without while it is made.
  CHECK(d::should_skip_wait_in_play(false, true, true, true));
}
