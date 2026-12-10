// draw.rs's root views made at a bind and its host command signatures
// (gpu/draw_roots.h, gpu-draw-8a): a root UAV's slot taken once per heap and
// address and its view raw from the 16 bytes below, a null view of a copy
// shaders cannot write, the draw dropped without a view heap or a slot; a
// root SRV's address biased or refused off 16 bytes; a signature made once,
// kept per thread, a refusal not kept. Through the templates with a stand-in
// of what they ask. The refdiff mode gpu-draw-roots runs them against the
// Rust's lines.
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_roots.h"

using namespace larp;
namespace dr = larp::gpu::draw;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Copy {
  u64 start = 0x1000;
  u64 len = 0x100;
  u64 gpu_base = 0x9000;
  u32 flags = dr::kAllowUnordered;
  u64 va = 0x8ff8;
};
using CopyRef = std::shared_ptr<Copy>;

struct Host {
  int n = 0;
};

struct Fake {
  using Copy = CopyRef;
  const void* list = nullptr;
  CopyRef found;
  bool has_host = true;
  std::optional<u32> next = 7;
  int warned = 0;
  std::vector<std::tuple<u32, u64, u64>> raw;
  std::vector<u32> nulls;
  std::vector<std::pair<u64, u64>> refreshed;
  std::vector<std::pair<u64, u64>> written;
  Host the_host;
  int heap_obj = 0;

  CopyRef find_in_list(u64) const { return found; }
  static u32 host_flags(const CopyRef& s) { return s->flags; }
  void warn_unwritable() { ++warned; }
  void warn_no_heap() { ++warned; }
  void warn_not_16(u64) { ++warned; }
  const int* heap(usize) const { return &heap_obj; }
  const Host* host(const int*) const { return has_host ? &the_host : nullptr; }
  static usize heap_key(const int* h) { return reinterpret_cast<usize>(h); }
  std::optional<u32> dynamic(const Host&, u32) {
    const std::optional<u32> got = next;
    if (next) ++*next;
    return got;
  }
  static u64 left(const CopyRef& s, u64 a) { return s->start + s->len > a ? s->start + s->len - a : 0; }
  static u64 gpu(const CopyRef& s, u64 a) { return s->gpu_base + (a - s->start); }
  static u64 buffer_gpu(const CopyRef& s) { return s->va; }
  void raw_uav_at(const Host&, u32 index, const CopyRef&, u64 offset, u64 len) { raw.emplace_back(index, offset, len); }
  void null_raw_uav_at(const Host&, u32 index) { nulls.push_back(index); }
  void refresh(const CopyRef&, u64 a, u64 len) { refreshed.emplace_back(a, len); }
  void gpu_writes(const CopyRef&, u64 a, u64 len) { written.emplace_back(a, len); }
  static u64 gpu_handle(const Host&, u32 index) { return 0x100 + u64{index}; }
  static bool in_null_page(u64 a) { return a < 0x100; }
  void refresh_root_srv(const CopyRef&, u64 a, u64, u64 len) { refreshed.emplace_back(a, len); }
  // Signatures.
  bool present = true;
  int made = 0;
  bool refuse = false;
  bool host_present() const { return present; }
  dr::SignatureMade<int> create_signature(u32, u32) {
    dr::SignatureMade<int> out;
    if (refuse) {
      out.error = "no";
      return out;
    }
    out.sig = ++made;
    return out;
  }
  void warn_refused(const std::string&, u32, u32) { ++warned; }
};

struct Sent {
  std::vector<std::tuple<u32, dr::Arg, u64>> set_;
  void set(const void*, bool, u32 param, dr::Arg kind, u64 value) { set_.emplace_back(param, kind, value); }
};
struct Memo {
  CopyRef answer;
  CopyRef find(u64, u64, dr::Asker) const { return answer; }
};
struct St {
  std::array<usize, 2> heaps{1, 0};
  std::unordered_map<dr::RootUavKey, std::pair<u32, CopyRef>, dr::RootUavHash> root_uav_slots;
  std::vector<std::tuple<usize, u32, u32>> dynamic;
  Sent sent;
  Memo memo;
  std::optional<std::tuple<int, u64, u64, u64>> block;
  bool in_upload_block(u64) const { return block.has_value(); }
  std::optional<std::tuple<int, u64, u64, u64>> upload_view(const void*, u64) const { return block; }
};

}  // namespace

TEST(draw_roots_root_uav_takes_a_slot_once_per_heap_and_address) {
  Fake a;
  St st;
  a.found = std::make_shared<Copy>();
  // offset = 0x9000 + 0x13 - 0x8ff8 = 0x1b: from 0x10, 0xb more bytes.
  CK(dr::root_uav_by(a, st, 0x1013, 2, false, true));
  CK(st.dynamic.size() == 1 && std::get<1>(st.dynamic[0]) == 7);
  CK(a.raw.size() == 1 && a.raw[0] == std::tuple<u32, u64, u64>{7, 0x10, 0xed + 0xb});
  CK(a.refreshed.size() == 1 && a.written.size() == 1 && a.written[0] == std::pair<u64, u64>{0x1013, 0xed});
  CK(st.sent.set_.size() == 1 && std::get<1>(st.sent.set_[0]) == dr::Arg::Table && std::get<2>(st.sent.set_[0]) == 0x107);
  // Again: the same slot, the copy brought up to date, no view made.
  CK(dr::root_uav_by(a, st, 0x1013, 2, false, false));
  CK(st.dynamic.size() == 1 && a.raw.size() == 1 && a.refreshed.size() == 2 && a.written.size() == 1);
  CK(std::get<2>(st.sent.set_[1]) == 0x107);
}

TEST(draw_roots_root_uav_null_view_and_drops) {
  Fake a;
  St st;
  a.found = std::make_shared<Copy>();
  a.found->flags = 0;
  CK(dr::root_uav_by(a, st, 0x1000, 0, true, true));
  CK(a.warned == 1 && a.nulls.size() == 1 && a.raw.empty() && a.refreshed.empty());
  CK(dr::root_uav_by(a, st, std::nullopt, 0, true, true));
  CK(a.nulls.size() == 2);
  a.next.reset();
  CK(!dr::root_uav_by(a, st, 0x1040, 0, true, true));
  st.heaps[0] = 0;
  CK(!dr::root_uav_by(a, st, 0x1000, 0, true, true));
  st.heaps[0] = 1;
  a.has_host = false;
  CK(!dr::root_uav_by(a, st, 0x1000, 0, true, true));
}

TEST(draw_roots_root_srv_bias) {
  Fake a;
  St st;
  st.memo.answer = std::make_shared<Copy>();
  // offset 0x8 + 0x13 = 0x1b.
  CK(dr::root_srv_by(a, st, 0x1013, 0, true) == std::optional<u64>(0x9013 - 0xb));
  CK(!dr::root_srv_by(a, st, 0x1013, 0, false) && a.warned == 1);
  CK(dr::root_srv_by(a, st, 0x1008, 0, false) == std::optional<u64>(0x9008));
  CK(!dr::root_srv_by(a, st, 0x10, 0, true));
  st.block = std::tuple<int, u64, u64, u64>{0, 0x20, 0x7020, 4};
  CK(dr::root_srv_by(a, st, 0x5000, 0, false) == std::optional<u64>(0x7020));
  st.memo.answer.reset();
  st.block.reset();
  CK(!dr::root_srv_by(a, st, 0x1000, 0, true));
}

TEST(draw_roots_signatures_made_once_and_kept_per_thread) {
  Fake a;
  dr::SignatureList<int> mine;
  dr::SignatureList<int> other;
  dr::SignaturesMade<int> made;
  CK(dr::host_signature_by(a, 1, 16, mine, made) == std::optional<int>(1));
  CK(dr::host_signature_by(a, 1, 16, mine, made) == std::optional<int>(1) && mine.size() == 1);
  CK(dr::host_signature_by(a, 1, 16, other, made) == std::optional<int>(1) && a.made == 1);
  a.refuse = true;
  CK(!dr::host_signature_by(a, 2, 20, mine, made) && a.warned == 1 && made.made.size() == 1);
  a.refuse = false;
  a.present = false;
  CK(!dr::host_signature_by(a, 2, 20, mine, made));
  a.present = true;
  CK(dr::host_signature_by(a, 2, 20, mine, made) == std::optional<int>(2) && mine.size() == 2);
}
