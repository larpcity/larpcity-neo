// The title's write-combined heap (wcheap.rs): a buffer final from the end of
// a write of the title's (its last write lock's unlock, a creation with initial
// data) to the next (a write lock opened, a release, an allocation over it);
// inside a creation, the buffers the GPU writes taken, readback objects handed
// to copyback, the rest registered as buffer objects; and taken buffers given
// back with a failed creation or one over them.
#include "check.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/finals.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/shadow_table.h"
#include "larp/gpu/wcheap.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace wc = larp::gpu::wcheap;
namespace rg = larp::gpu::regions;
namespace bo = larp::gpu::bufobj;
namespace fi = larp::gpu::finals;
namespace sh = larp::gpu::shadow;

namespace {

constexpr usize kWc = 0x2'0000'0000;
constexpr usize kCoh = 0x3'0000'0000;
// Allocated by its creation (bit 2), cpu_kind 0.
constexpr u16 kOwned = 0x4;

usize g_readback_made = 0;
bool g_readback_coherent = false;

void fresh() {
  rg::detail::reset();
  bo::detail::reset();
  sh::detail::reset();
  wc::detail::reset_for_test();
  rg::reserved(kWc, 0x400'0000, 0x2000'3000, 0x283, 0x2404, false);
  rg::reserved(kCoh, 0x100'0000, 0x2000'3000, 0x183, 0x22004, false);
  g_readback_made = 0;
  wc::WcHeapHooks h;
  h.readback_created = [](usize start, usize, bool coherent) {
    g_readback_made = start;
    g_readback_coherent = coherent;
  };
  wc::set_wc_heap_hooks(h);
}

wc::Lock lock_of(usize at, usize len, u8 mode, u16 mem_flags = kOwned) {
  return wc::Lock{at, len, mode, wc::Resource{mem_flags, 0x1, at, len}};
}

bool final_at(usize at) { return fi::in_class(fi::Class::WcHeap, at); }

}  // namespace

TEST(gpu_wcheap_binds_and_resource_kinds) {
  CHK(wc::detail::take_bind(0x80) && wc::detail::take_bind(0x81) && wc::detail::take_bind(0x104) &&
      wc::detail::take_bind(0x108));
  CHK(!wc::detail::take_bind(0x1) && !wc::detail::take_bind(0x100) && !wc::detail::take_bind(0x10C));
  CHK(wc::Resource{0x980, 0, 0, 0}.texture() && !wc::Resource{0x900, 0, 0, 0}.texture());
  CHK(wc::Resource{0x4, 0, 0, 0}.owned_here() && wc::Resource{0x5, 0, 0, 0}.owned_here());
  CHK(!wc::Resource{0x6, 0, 0, 0}.owned_here() && !wc::Resource{0x1, 0, 0, 0}.owned_here());
}

TEST(gpu_wcheap_a_buffer_is_final_from_its_last_write_locks_unlock_to_the_next_lock) {
  fresh();
  const usize at = kWc + 0x10'0000;
  // An unlock never seen open: not final.
  wc::unlocking(lock_of(at, 0x1000, 2));
  CHK(!final_at(at));
  // Opened and closed: final, the locked part of the buffer only.
  wc::locked(lock_of(at, 0x1000, 2));
  CHK(!final_at(at));
  wc::unlocking(lock_of(at, 0x1000, 2));
  CHK(final_at(at) && final_at(at + 0xFFF) && !final_at(at + 0x1000));
  // A write lock opened over it ends it; two openers: only the last close.
  wc::locked(lock_of(at, 0x1000, 2));
  CHK(!final_at(at));
  wc::locked(lock_of(at, 0x1000, 2));
  wc::unlocking(lock_of(at, 0x1000, 2));
  CHK(!final_at(at));
  wc::unlocking(lock_of(at, 0x1000, 2));
  CHK(final_at(at));
  // A lock of mode 3 (read-write) is not a write lock's end; a read lock opens
  // nothing.
  wc::locked(lock_of(at, 0x1000, 3));
  wc::unlocking(lock_of(at, 0x1000, 3));
  CHK(!final_at(at));
  wc::locked(lock_of(at, 0x1000, 1));
  wc::unlocking(lock_of(at, 0x1000, 1));
  CHK(!final_at(at));
  // A texture's lock, or one of memory the creation did not allocate: not final.
  wc::locked(lock_of(at, 0x1000, 2, 0x980 | kOwned));
  wc::unlocking(lock_of(at, 0x1000, 2, 0x980 | kOwned));
  CHK(!final_at(at));
  wc::locked(lock_of(at, 0x1000, 2, 0x2));
  wc::unlocking(lock_of(at, 0x1000, 2, 0x2));
  CHK(!final_at(at));
  // Outside the heap: nothing.
  const usize outside = 0x5'0000'0000;
  wc::locked(lock_of(outside, 0x1000, 2));
  wc::unlocking(lock_of(outside, 0x1000, 2));
  CHK(!final_at(outside));
  // Empty locks are nothing.
  wc::locked(lock_of(0, 0x1000, 2));
  wc::unlocking(lock_of(at, 0, 2));
}

TEST(gpu_wcheap_creations_with_initial_data_are_final_until_released) {
  fresh();
  const usize at = kWc + 0x20'0000;
  wc::creating(0x1, kOwned | 0x8 /* not the readback mark */, true, true);
  wc::created(wc::Resource{kOwned, 0x1, at, 0x2000}, true);
  wc::create_ended(true);
  // The creation made a buffer object (bind 0x1 in the heap): uploaded, not
  // final.
  CHK(bo::at(at) != nullptr && !final_at(at));
  // One the class refuses (a GPU-write bind the API did not register inside
  // the creation, so not taken either) with initial data: final.
  const usize plain = kWc + 0x30'0000;
  wc::creating(0x80, kOwned, true, true);
  wc::created(wc::Resource{kOwned, 0x80, plain, 0x1000}, true);
  wc::create_ended(true);
  CHK(final_at(plain));
  // Its release ends it.
  wc::released(plain, 0);
  CHK(!final_at(plain));
  // Without initial data: not final.
  const usize empty = kWc + 0x40'0000;
  wc::creating(0x80, kOwned, true, false);
  wc::created(wc::Resource{kOwned, 0x80, empty, 0x1000}, false);
  wc::create_ended(true);
  CHK(!final_at(empty));
  // The buffer object's release lets it go.
  wc::released(at, 0);
  CHK(bo::at(at) == nullptr);
}

TEST(gpu_wcheap_buffers_the_gpu_writes_are_taken_inside_their_creation) {
  fresh();
  using Kind = sh::Registered::Kind;
  const usize at = kWc + 0x50'0000;
  // Outside a creation: mirrored.
  CHK(wc::registering(at, 0x1000).kind == Kind::Mirrored);
  // The unordered-access bind, allocated in the heap: taken, with its data.
  wc::creating(0x80, kOwned, true, true);
  const sh::Registered r = wc::registering(at, 0x1000);
  CHK(r.kind == Kind::Taken && r.data && rg::in_taken(at, 0x1000));
  // A second registration inside the same creation: mirrored.
  CHK(wc::registering(at, 0x1000).kind == Kind::Mirrored);
  wc::created(wc::Resource{kOwned, 0x80, at, 0x1000}, true);
  wc::create_ended(true);
  // Taken: never final, its unlock uploads it.
  CHK(!final_at(at) && rg::in_taken(at, 0x1000));
  wc::released(at, 0);
  CHK(!rg::in_taken(at, 0x1000));

  // A failed creation gives it back.
  wc::creating(0x104, kOwned, true, false);
  CHK(wc::registering(at, 0x1000).kind == Kind::Taken && rg::in_taken(at, 0x1000));
  wc::create_ended(false);
  CHK(!rg::in_taken(at, 0x1000));

  // A ring member outside the taken rings: left to the copies.
  wc::ring_filling(true);
  wc::creating(0x80, kOwned, true, false);
  CHK(wc::registering(at, 0x1000).kind == Kind::Mirrored && !rg::in_taken(at, 0x1000));
  wc::create_ended(true);
  // Inside a taken ring's making: taken.
  wc::taken_rings_making(true);
  wc::creating(0x80, kOwned, true, false);
  CHK(wc::registering(at, 0x1000).kind == Kind::Taken);
  wc::create_ended(false);
  wc::taken_rings_making(false);
  // A buffer-object ring's copy-destination member: a buffer object.
  wc::object_rings_making(true);
  wc::creating(0x108, kOwned, true, false);
  const sh::Registered obj = wc::registering(at, 0x1000);
  CHK(obj.kind == Kind::Uploaded && obj.object != nullptr && obj.object->start == at);
  wc::create_ended(false);
  wc::object_rings_making(false);
  wc::ring_filling(false);

  // A readback ring (the readback mark, mem_flags bit 4) of a copy bind: left.
  wc::creating(0x104, kOwned | 0x10, true, false);
  CHK(wc::registering(at, 0x1000).kind == Kind::Mirrored && !rg::in_taken(at, 0x1000));
  wc::create_ended(true);
}

TEST(gpu_wcheap_readback_objects_go_to_copyback) {
  fresh();
  using Kind = sh::Registered::Kind;
  // The unordered-access bind and the readback mark: a readback object, in
  // either heap.
  wc::creating(0x80, kOwned | 0x10, true, false);
  const sh::Registered r = wc::registering(kCoh + 0x1000, 0x800);
  CHK(r.kind == Kind::Taken && r.data && g_readback_made == kCoh + 0x1000 && g_readback_coherent);
  CHK(rg::in_taken(kCoh + 0x1000, 0x800));
  wc::create_ended(true);
  wc::creating(0x80, kOwned | 0x10, true, false);
  CHK(wc::registering(kWc + 0x60'0000, 0x800).kind == Kind::Taken && !g_readback_coherent);
  wc::create_ended(true);
  // Its locks go to copyback while it says it has one.
  static int locks = 0, closes = 0;
  static usize released_at = 0;
  wc::WcHeapHooks h;
  h.readback_locked = [](usize memory, bool) {
    ++locks;
    return memory == kWc + 0x60'0000;
  };
  h.readback_closing = [](usize memory) {
    ++closes;
    return memory == kWc + 0x60'0000;
  };
  h.readback_released = [](usize start) {
    released_at = start;
    return start == kWc + 0x60'0000;
  };
  wc::set_wc_heap_hooks(h);
  wc::locked(lock_of(kWc + 0x60'0000, 0x800, 2));
  wc::unlocking(lock_of(kWc + 0x60'0000, 0x800, 2));
  CHK(locks == 1 && closes == 1 && !final_at(kWc + 0x60'0000));
  // Released: given back.
  wc::released(kWc + 0x60'0000, 0);
  CHK(released_at == kWc + 0x60'0000 && !rg::in_taken(kWc + 0x60'0000, 0x800));
}

TEST(gpu_wcheap_a_creation_over_a_taken_buffer_whose_release_was_not_seen_gives_it_back) {
  fresh();
  const usize at = kWc + 0x70'0000;
  wc::creating(0x80, kOwned, true, false);
  CHK(wc::registering(at, 0x1000).kind == sh::Registered::Kind::Taken);
  wc::created(wc::Resource{kOwned, 0x80, at, 0x1000}, false);
  wc::create_ended(true);
  CHK(rg::in_taken(at, 0x1000));
  const u64 stale = wc::counts()[1];
  // Another buffer allocated over it, one the class refuses, with data.
  wc::creating(0x80, kOwned, true, true);
  wc::created(wc::Resource{kOwned, 0x80, at + 0x800, 0x1000}, true);
  wc::create_ended(true);
  CHK(!rg::in_taken(at, 0x1000) && wc::counts()[1] == stale + 1 && final_at(at + 0x800));
  // A read lock on a taken buffer is counted.
  wc::creating(0x80, kOwned, true, false);
  CHK(wc::registering(at + 0x10'0000, 0x1000).kind == sh::Registered::Kind::Taken);
  wc::create_ended(true);
  const u64 reads = wc::counts()[0];
  wc::locked(lock_of(at + 0x10'0000, 0x1000, 1));
  CHK(wc::counts()[0] == reads + 1);
}
