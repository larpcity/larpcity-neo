// draw.rs's host copies by address (gpu/draw.h, gpu-draw-3): the memo's
// answers, kept and emptied, the upload blocks, the root views' bias, and
// what a list's tables done and its state cleared give back. The refdiff
// mode gpu-draw-copies runs the same functions against the Rust's lines.
#include <memory>
#include <optional>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

int g_finds = 0;
sh::ShadowRef g_copy;

void hooks() {
  dr::DrawHooks h;
  h.shadow_find = [](u64 a, u64 l) -> dr::ShadowRef {
    ++g_finds;
    return g_copy && g_copy->start <= a && a + l <= g_copy->start + g_copy->len ? g_copy : nullptr;
  };
  h.buffer_gpu = [](const dr::HostRef&) -> u64 { return 0x1000'0004; };
  dr::set_draw_hooks(h);
}

}  // namespace

TEST(gpu_draw_memo_keeps_answers_until_a_change_is_told) {
  hooks();
  g_finds = 0;
  g_copy = sh::Shadow::make(nullptr, nullptr, 0x1000'0000, 0x20000, 0x1000);
  dr::Memo memo;
  CK(memo.find(0x20010, 16, dr::Asker::Vertex) == g_copy);
  CK(memo.find(0x20010, 16, dr::Asker::Vertex) == g_copy);
  CK(g_finds == 1);
  CK(memo.filled == 1);
  // Nothing found: nothing kept.
  CK(memo.find(0x30000, 16, dr::Asker::Index) == nullptr);
  CK(memo.filled == 1);
  gpu::descriptor::stage::changed(0x20000, 0x20001);
  CK(memo.find(0x20010, 16, dr::Asker::Vertex) == g_copy);
  CK(g_finds == 3);
  memo.clear();
  CK(memo.filled == 0);
  g_copy.reset();
  dr::set_draw_hooks({});
}

TEST(gpu_draw_memo_slot_is_the_hash_of_address_and_length) {
  for (const auto& [a, l] : {std::pair<u64, u64>{0, 0}, {0x20010, 16}, {~u64{0}, 1}, {0x1234'5678, 0x9abc}}) {
    const u64 h = (a ^ a >> 17 ^ (l << 29 | l >> 35)) * 0x9E37'79B9'7F4A'7C15ull;
    CK(dr::memo_slot(a, l) == static_cast<usize>(h >> 58));
  }
}

TEST(gpu_draw_upload_blocks_answer_inside_and_bias_their_views) {
  hooks();
  dr::State s;
  s.upload_block(0x8000, 0x100);
  s.upload_block(0x9000, 0);
  CK(s.upload_blocks.size() == 1);
  CK(s.in_upload_block(0x8000) && s.in_upload_block(0x80ff) && !s.in_upload_block(0x8100));
  // No scratch memory: no view.
  CK(!s.upload_view(nullptr, 0x8010).has_value());
  std::vector<dr::Root> roots{dr::RootView{0x8013, 0}, std::monostate{}, dr::RootView{0x20021, 0}};
  CK(dr::view_bias(roots, s.upload_blocks, 0, [](u64) { return dr::ShadowRef(); }) == 3);
  CK(dr::view_bias(roots, s.upload_blocks, 1, [](u64) { return dr::ShadowRef(); }) == 0);
  CK(dr::view_bias(roots, s.upload_blocks, 7, [](u64) { return dr::ShadowRef(); }) == 0);
  const sh::ShadowRef c = sh::Shadow::make(nullptr, nullptr, 0x1000'0000, 0x20000, 0x1000);
  // (0x1000'0021 - 0x1000'0004) & 15
  CK(dr::view_bias(roots, s.upload_blocks, 2, [&](u64) { return c; }) == 13);
  s.clear();
  CK(s.upload_blocks.empty());
  dr::set_draw_hooks({});
}

TEST(gpu_draw_tables_done_gives_back_once_and_clear_forgets) {
  hooks();
  g_copy = sh::Shadow::make(nullptr, nullptr, 0x1000'0000, 0x20000, 0x1000);
  dr::State s;
  CK(s.memo.find(0x20000, 4, dr::Asker::RootCbv) != nullptr);
  s.singles.second.push_back(3);
  s.list_views[{1, 2}] = 4;
  s.persistent[5] = std::make_unique<dr::Built>();
  s.input_vertex = dr::InputKey{{1, 2}, 3, 4, 5};
  s.tables_done();
  CK(s.memo.filled == 0 && !s.input_vertex && s.tables_gone);
  CK(s.singles.second.empty() && s.list_views.empty() && s.persistent.empty());
  CK(s.built_pool.size() == 1);
  s.clear();
  CK(!s.tables_gone && s.built_pool.size() == 1);
  g_copy.reset();
  dr::set_draw_hooks({});
}
