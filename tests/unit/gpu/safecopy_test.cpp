// safecopy.rs (gpu/safecopy.h, gpu-mods-a-2): the routine copies readable
// memory and returns false, through the handler, on memory that is not there;
// a step notes its first read only; read's ways through a stand-in, and with
// no hooks set (the kernel reads, counted). The refdiff mode gpu-safecopy runs
// read and copy_known against the Rust's lines.
#include <windows.h>

#include <array>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/safecopy.h"

using namespace larp;
namespace sc = larp::gpu::safecopy;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Asks {
  bool heap = false, now = true, views = false, copied = true;
  u8 why = 0;
  std::vector<std::string> said;
  void install() { said.push_back("in"); }
  bool copy(u8*, const u8*, usize) {
    said.push_back("cp");
    return copied;
  }
  bool in_committed_heap(usize, usize) { return heap; }
  bool reading_now(usize, usize) { return now; }
  void read_done(usize, usize) { said.push_back("rd"); }
  bool shown(usize, usize) { return views; }
  u8 read_only_why(usize, usize) { return why; }
};

u64 counted(usize why) { return sc::not_in_place_counts()[why][0].load(); }

}  // namespace

TEST(safecopy_copy_known_and_faults) {
  std::array<u8, 64> from{};
  for (usize i = 0; i < from.size(); ++i) from[i] = static_cast<u8>(i * 3);
  std::array<u8, 64> to{};
  CK(sc::copy_known(from.data(), to.data(), from.size()));
  CK(to == from);
  // A page reserved and not committed: the copy faults and says so.
  void* gone = VirtualAlloc(nullptr, 4096, MEM_RESERVE, PAGE_NOACCESS);
  CK(gone != nullptr);
  CK(!sc::copy_known(static_cast<const u8*>(gone), to.data(), 16));
  VirtualFree(gone, 0, MEM_RELEASE);
  CK(sc::copy_known(from.data(), to.data(), 0));
}

TEST(safecopy_steps) {
  CK(sc::detail::step_now() == sc::kNotStep);
  sc::step_read(sc::how::kViews);
  CK(sc::detail::step_now() == sc::kNotStep);
  {
    const sc::Step s = sc::step();
    CK(sc::detail::step_now() == sc::how::kNone);
    sc::step_read(sc::how::kChanging);
    sc::step_read(sc::how::kViews);
    CK(sc::detail::step_now() == sc::how::kChanging);
  }
  CK(sc::detail::step_now() == sc::kNotStep);
}

TEST(safecopy_read_ways) {
  u8 dst[4] = {};
  const u8* src = reinterpret_cast<const u8*>(usize{0x1000});
  {
    Asks a;
    a.heap = true;
    const sc::Step s = sc::step();
    CK(sc::read_by(a, src, dst, 4) && sc::detail::step_now() == sc::how::kHeaps);
    CK((a.said == std::vector<std::string>{"in", "cp"}));
  }
  {
    Asks a;
    a.now = false;
    const u64 before = counted(2);
    const sc::Step s = sc::step();
    CK(!sc::read_by(a, src, dst, 4) && sc::detail::step_now() == sc::how::kChanging && counted(2) == before + 1);
  }
  {
    Asks a;
    a.why = 3;
    const u64 before = counted(5);
    CK(!sc::read_by(a, src, dst, 4) && counted(5) == before + 1);
    CK((a.said == std::vector<std::string>{"in", "rd"}));
  }
  {
    Asks a;
    a.views = true;
    a.copied = false;
    const sc::Step s = sc::step();
    CK(!sc::read_by(a, src, dst, 4) && sc::detail::step_now() == sc::how::kFaulted);
    CK((a.said == std::vector<std::string>{"in", "cp", "rd"}));
  }
  {
    Asks a;
    const sc::Step s = sc::step();
    CK(sc::read_by(a, src, dst, 4) && sc::detail::step_now() == sc::how::kGuards);
  }
  // No hooks: not in a committed heap, never had: the kernel reads it.
  const sc::SafecopyHooks before = sc::safecopy_hooks();
  sc::set_safecopy_hooks({});
  const u64 changing = counted(2);
  u8 one[1] = {};
  const u8 here = 7;
  CK(!sc::read(&here, one, 1) && counted(2) == changing + 1);
  sc::set_safecopy_hooks(before);
}
