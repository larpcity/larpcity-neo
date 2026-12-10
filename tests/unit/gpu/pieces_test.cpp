// Buffers of streamed memory on the card (pieces.rs), over hooks standing in
// for the host: pieces placed first fit on 256 bytes in large buffers, an own
// buffer past half of one; their bytes up through upload memory at the making
// and at a fill; released with their object or their system copy, their space
// free only once the submissions started before have finished; reserved
// buffers' spans let go with them.
#include <cstring>
#include <map>
#include <vector>

#include "check.h"
#include "larp/gpu/pieces.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace pc = larp::gpu::pieces;

namespace {

constexpr u64 kBase = 0xF0'0000'0000;   // the pieces' range
constexpr usize kArena = 0x40'0000'0000;  // the streaming arena (title memory)
constexpr usize kArenaLen = usize{1} << 30;

std::vector<u8> g_title(0x10'0000);  // the arena's first MiB, readable
u64 g_started = 0, g_finished = 0;
usize g_reaped = 0;
int g_cards = 0, g_whole = 0, g_spans = 0;
bool g_reserve = false, g_span_room = true;
std::vector<std::shared_ptr<std::vector<u8>>> g_uploads;

std::shared_ptr<void> counted_span() {
  ++g_spans;
  return std::shared_ptr<void>(new int(0), [](void* p) {
    --g_spans;
    delete static_cast<int*>(p);
  });
}

void fresh() {
  pc::detail::reset_for_test();
  g_started = g_finished = 0;
  g_reaped = 0;
  g_cards = g_whole = 0;
  g_reserve = false;
  g_span_room = true;
  g_uploads.clear();
  for (usize i = 0; i < g_title.size(); ++i) g_title[i] = static_cast<u8>(i * 7 + 3);
  pc::PiecesHooks h;
  h.reserved_buffer = [](u64, u64 chunk) -> std::optional<pc::Reserved> {
    if (!g_reserve || chunk != pc::kChunk) return std::nullopt;
    ++g_cards;
    return pc::Reserved{std::make_shared<int>(0), 0x1'0000'0000ull * g_cards, std::make_shared<int>(1)};
  };
  h.reserved_whole = [] { ++g_whole; };
  h.span = [](const std::shared_ptr<void>&, u64, u64) { return g_span_room ? counted_span() : nullptr; };
  h.uav_buffer = [](u64) -> std::optional<pc::CardBuffer> {
    ++g_cards;
    return pc::CardBuffer{std::make_shared<int>(0), 0x1'0000'0000ull * g_cards};
  };
  h.upload_buffer = [](u64 len) -> std::optional<pc::UploadBuffer> {
    // Large own uploads are never written here (read_title skips them).
    if (len > pc::kUpload) return pc::UploadBuffer{std::make_shared<int>(0), nullptr};
    auto bytes = std::make_shared<std::vector<u8>>(len);
    g_uploads.push_back(bytes);
    return pc::UploadBuffer{bytes, bytes->data()};
  };
  h.submissions = [] { return std::pair{g_started, g_finished}; };
  h.reap_now = [](std::vector<std::shared_ptr<void>> dropped) { g_reaped += dropped.size(); };
  h.read_title = [](usize from, u8* into, usize len) {
    if (from - kArena + len > g_title.size()) return false;
    std::memcpy(into, g_title.data() + (from - kArena), len);
    return true;
  };
  h.in_arena = [](usize at, usize len) { return at >= kArena && at + len <= kArena + kArenaLen; };
  h.stage_changed = [](u64, u64) {};
  h.stage_left = [](u64, u64) {};
  pc::set_pieces_hooks(h);
}

const u8* upload_bytes(const pc::CopyUp& c) {
  return static_cast<const std::vector<u8>*>(c.from.get())->data() + c.offset;
}

}  // namespace

TEST(gpu_pieces_free_units_are_taken_first_fit_and_given_back_joined) {
  std::map<u32, u32> free{{0, 100}};
  CHK(pc::detail::take_units(free, 10) == 0u && pc::detail::take_units(free, 20) == 10u);
  CHK(pc::detail::take_units(free, 70) == 30u && free.empty() && !pc::detail::take_units(free, 1));
  pc::detail::give(free, 10, 20);
  CHK(free == std::map<u32, u32>{{10, 20}});
  pc::detail::give(free, 0, 10);  // joins the run after it
  CHK(free == std::map<u32, u32>{{0, 30}});
  pc::detail::give(free, 50, 10);
  pc::detail::give(free, 30, 20);  // joins both sides
  CHK(free == std::map<u32, u32>{{0, 60}});
  CHK(pc::detail::take_units(free, 61) == std::nullopt && pc::detail::take_units(free, 60) == 0u);
}

TEST(gpu_pieces_are_placed_first_fit_and_their_bytes_go_up) {
  fresh();
  // Before the range is open, nothing.
  CHK(!pc::make(1, 0, kArena, 100, 4) && !pc::holds(kBase, 1));
  pc::open(kBase, 16 * pc::kLarge + 0x1000);
  CHK(pc::holds(kBase, 1) && pc::holds(kBase + 16 * pc::kLarge - 1, 1) && !pc::holds(kBase + 16 * pc::kLarge, 1));
  CHK(!pc::holds(kBase - 1, 1));
  // Outside the arena: served from title memory.
  CHK(!pc::make(1, 0, 0x1000, 100, 4));
  const auto a = pc::make(1, 0, kArena + 0x100, 1000, 4);
  const auto b = pc::make(2, 0, kArena + 0x2000, 300, 4);
  REQUIRE(a && b);
  CHK(*a == kBase && *b == kBase + 1024 && g_cards == 1 && g_whole == 1);
  CHK(pc::system(kBase + 10) == kArena + 0x10A && pc::system(kBase + 1024 + 299) == kArena + 0x2000 + 299);
  CHK(pc::readable(kBase + 4, 4, pc::Reader::Constants) == kArena + 0x104);
  CHK(pc::readable(0x1234, 4, pc::Reader::Constants) == 0x1234);
  // The large buffer's copy answers every address of its slot.
  const auto copy = pc::answer(kBase + 5);
  REQUIRE(copy != nullptr);
  CHK(copy->pieces_buffer() && copy->span() == std::pair{kBase, pc::kLarge} && pc::answer(kBase + pc::kLarge) == nullptr);
  CHK(pc::answer(kBase + pc::kLarge - 1) == copy);
  // The bytes, read at the making, wait for the next submission.
  CHK(pc::detail::waiting() == 1300);
  const auto copies = pc::take();
  REQUIRE(copies.size() == 2);
  CHK(copies[0].at == 0 && copies[0].len == 1000 && copies[1].at == 1024 && copies[1].len == 300);
  CHK(copies[0].to == copies[1].to && copies[0].from == copies[1].from && copies[1].offset == 1008);
  CHK(std::memcmp(upload_bytes(copies[0]), g_title.data() + 0x100, 1000) == 0);
  CHK(std::memcmp(upload_bytes(copies[1]), g_title.data() + 0x2000, 300) == 0);
  CHK(pc::detail::waiting() == 0 && pc::take().empty());
  pc::detail::reset_for_test();
}

TEST(gpu_pieces_space_is_free_again_once_the_submissions_before_the_release_finish) {
  fresh();
  pc::open(kBase, 16 * pc::kLarge);
  g_started = 5;
  g_finished = 4;
  REQUIRE(pc::make(1, 0, kArena, 1000, 4) == kBase);
  // The title ends the object: the piece is gone, its space resting.
  pc::ended(1, kArena);
  CHK(!pc::system(kBase) && !pc::alias_source(1, 16));
  CHK(pc::make(2, 0, kArena + 0x1000, 1000, 4) == kBase + 1024);
  (void)pc::take();
  CHK(pc::make(3, 0, kArena + 0x2000, 1000, 4) == kBase + 2048);
  // Submission 5 finished: the space is free at the next take or making.
  g_finished = 5;
  CHK(!pc::take().empty());
  CHK(pc::make(4, 0, kArena + 0x3000, 1000, 4) == kBase);
  // An object made again lets its old piece go.
  g_finished = 100;
  g_started = 100;
  CHK(pc::make(4, 0, kArena + 0x3000, 600, 4) == kBase + 3072);
  CHK(!pc::system(kBase).has_value() && pc::alias_source(4, 16) == kBase + 3072);
  // Made again outside the arena: let go too.
  CHK(!pc::make(4, 0, 0x1000, 600, 4) && !pc::alias_source(4, 16));
  // An unmade piece is released.
  pc::unmade(kBase + 1024);
  CHK(!pc::system(kBase + 1024));
  pc::detail::reset_for_test();
}

TEST(gpu_pieces_a_piece_over_half_a_large_buffer_gets_its_own) {
  fresh();
  pc::open(kBase, 16 * pc::kLarge);
  REQUIRE(pc::make(1, 0, kArena, 100, 4) == kBase);
  const usize big = pc::kOwn + 1;
  const auto own = pc::make(2, 0, kArena + 0x100'0000, big, 4);
  REQUIRE(own.has_value());
  CHK(*own == kBase + pc::kLarge && g_cards == 2);
  const auto copy = pc::answer(*own + 0x10);
  REQUIRE(copy != nullptr);
  // Its size and the tail, on 64 KiB.
  CHK(copy->span() == std::pair{*own, pc::kOwn + pc::kTail + 0x1'0000});
  (void)pc::take();
  // A piece two slots long gets two slots.
  const usize longer = pc::kLarge + 0x10'0000;
  const auto two = pc::make(3, 0, kArena + 0x2000'0000, longer, 4);
  REQUIRE(two.has_value());
  CHK(*two == kBase + 2 * pc::kLarge && pc::answer(*two + pc::kLarge) == pc::answer(*two));
  (void)pc::take();
  // Released with its system copy; its slots free once the submission ends.
  g_started = 1;
  pc::released(kArena + 0x2000'0000 + 0x100, 1);
  CHK(!pc::system(*two) && pc::answer(*two) != nullptr);
  g_finished = 1;
  (void)pc::take();
  CHK(pc::answer(*two) == nullptr && pc::answer(*two + pc::kLarge) == nullptr && g_reaped == 1);
  // Its slots are taken again by the next own buffer.
  CHK(pc::make(4, 0, kArena + 0x3000'0000, big, 4) == kBase + 2 * pc::kLarge);
  pc::detail::reset_for_test();
}

TEST(gpu_pieces_fills_go_up_again_and_programs_writes_are_kept) {
  fresh();
  pc::open(kBase, 16 * pc::kLarge);
  const auto at = pc::make(7, 0, kArena + 0x4000, 0x1000, 4);
  REQUIRE(at == kBase);
  (void)pc::take();
  // A fill of part of the system copy: that part goes up, where it lies.
  g_title[0x4100] = 0xAB;
  pc::filled(kArena + 0x4100, 0x200);
  // A fill over no piece's bytes: nothing.
  pc::filled(kArena + 0x9'0000, 0x100);
  const auto copies = pc::take();
  REQUIRE(copies.size() == 1);
  CHK(copies[0].at == 0x100 && copies[0].len == 0x200 && upload_bytes(copies[0])[0] == 0xAB);
  // A program declared to write it: the layer reads no system copy for it.
  CHK(pc::readable_unwritten(kBase + 8, 4, pc::Reader::Map) == kArena + 0x4008);
  pc::gpu_written(kBase + 8, 4);
  CHK(!pc::readable_unwritten(kBase + 8, 4, pc::Reader::Map));
  CHK(pc::readable(kBase + 8, 4, pc::Reader::Map) == kArena + 0x4008);
  CHK(pc::readable_unwritten(0x1000, 4, pc::Reader::Map) == 0x1000u);
  CHK(pc::alias_source(7, 0x100) == kBase && !pc::alias_source(8, 0x100));
  pc::refused(pc::Refused::ListWrite, kBase, 4);
  // Two objects over the same bytes: two pieces.
  const auto again = pc::make(8, 0, kArena + 0x4000, 0x1000, 4);
  CHK(again == kBase + 0x1000);
  // The allocator takes the bytes back: both go.
  pc::released(kArena + 0x4800, 0x10);
  CHK(!pc::system(kBase) && !pc::system(kBase + 0x1000));
  pc::detail::reset_for_test();
}

TEST(gpu_pieces_hold_the_chunks_of_a_reserved_buffer_they_lie_on) {
  fresh();
  g_reserve = true;
  pc::open(kBase, 16 * pc::kLarge);
  REQUIRE(pc::make(1, 0, kArena, 1000, 4) == kBase);
  REQUIRE(pc::make(2, 0, kArena + 0x1000, 1000, 4) == kBase + 1024);
  CHK(g_whole == 0 && g_spans == 2);
  // No memory for a piece's chunks: refused, its units free again.
  g_span_room = false;
  CHK(!pc::make(3, 0, kArena + 0x2000, 1000, 4));
  g_span_room = true;
  CHK(pc::make(3, 0, kArena + 0x2000, 1000, 4) == kBase + 2048);
  // A released piece's span goes once its space settles.
  g_started = 1;
  pc::ended(1, kArena);
  CHK(g_spans == 3);
  g_finished = 1;
  (void)pc::take();
  CHK(g_reaped == 1 && g_spans == 2);
  pc::detail::reset_for_test();
}
