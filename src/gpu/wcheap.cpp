// larp-gpu wcheap.rs (see wcheap.h).
#include "larp/gpu/wcheap.h"

#include <atomic>
#include <expected>
#include <format>
#include <optional>
#include <tuple>
#include <map>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/finals.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::wcheap {
namespace {

constexpr std::string_view kModule = "larp_gpu::wcheap";

WcHeapHooks g_hooks;

// The creation under way on this thread.
struct Creating {
  u16 bind = 0;
  u16 mem_flags = 0;
  bool allocates = false;
  bool initial_data = false;
  // Inside gbuf_ring_fill; and inside a function whose rings are taken, or
  // whose rings' members are buffer objects.
  bool ring = false;
  bool taken_ring = false;
  bool object_ring = false;
  // What the shadow table registered inside it: start, length, taken.
  std::optional<std::tuple<usize, usize, bool>> registered;
  // A readback object was taken.
  bool readback = false;
  // The class's decision, if one was made.
  std::optional<std::expected<bufobj::Heap, bufobj::Out>> decided;
};

thread_local std::optional<Creating> t_creating;
thread_local bufobj::ObjectRef t_object;
thread_local u32 t_ring_depth = 0;
thread_local u32 t_taken_ring_depth = 0;
thread_local u32 t_object_ring_depth = 0;

std::atomic<bool> g_borrowed_releases{false};
std::atomic<u64> g_read_locks_taken{0};
std::atomic<u64> g_stale_takes{0};

void depth(u32& d, bool entering) {
  if (entering) {
    ++d;
  } else if (d > 0) {
    --d;
  }
}

// The bind the class rule sees: a buffer-object ring's members without the
// copy-destination bit.
u16 class_bind(const Creating& c) {
  return c.object_ring && (c.bind & 0x80) == 0 ? static_cast<u16>(c.bind & ~0x100) : c.bind;
}

bool not_texture(u16 mem_flags) { return (mem_flags & 0x1F80) != 0x980; }

// Open write locks over the heap: by pointer, their end and openers.
struct Open {
  usize end = 0;
  u32 openers = 0;
};
std::mutex g_open_lock;
std::map<usize, Open> g_open;

bool is_taken(const Resource& r) {
  return r.len > 0 && regions::touches_taken(r.memory, r.len) && regions::in_taken(r.memory, r.len);
}

// The buffer object a lock is on, if one of the class.
bufobj::ObjectRef lock_object(const Lock& lock) {
  bufobj::ObjectRef object = lock.resource ? bufobj::at(lock.resource->memory) : nullptr;
  if (object == nullptr) object = bufobj::holding(lock.ptr);
  return object != nullptr && object->in_class() ? object : nullptr;
}

bool readback_released(usize start) {
  return g_hooks.readback_released != nullptr && g_hooks.readback_released(start);
}

// The creation's own buffer object, or one made now for a resource the API
// did not register inside it; buffers it allocated over let go. Whether the
// object is at the resource's memory.
bool object_created(const Resource& resource) {
  if (!t_creating) return false;
  Creating& c = *t_creating;
  bufobj::ObjectRef object = std::exchange(t_object, nullptr);
  if (object != nullptr) {
    if (object->start != resource.memory) {
      static std::once_flag once;
      std::call_once(once, [&] {
        log_text(Level::Warn, kModule,
                 std::format("buffer objects: the resource registered inside a creation is not at the buffer's "
                             "memory (said once) registered={:#x} memory={:#x}",
                             object->start, resource.memory));
      });
    }
  } else if (!c.registered && resource.memory != 0 && resource.len > 0 && !resource.texture()) {
    const auto decided = bufobj::decide(class_bind(c), c.mem_flags, resource.memory, resource.len);
    c.decided = decided;
    if (decided) {
      object = bufobj::Object::make(resource.memory, resource.len, c.bind, c.mem_flags, *decided, false, false);
      shadow::register_object(object);
    }
  }
  const std::vector<bufobj::ObjectRef> stale =
      object != nullptr ? bufobj::created(object) : bufobj::allocated_over(resource.memory, resource.len);
  for (const auto& gone : stale) shadow::let_go_object(gone);
  return object != nullptr && object->start == resource.memory;
}

// Taken buffers a creation allocated over whose release was not seen: given
// back. The creation's own taken buffer, if any.
std::optional<usize> stale_takes(const Resource& resource) {
  std::optional<usize> mine;
  if (t_creating && t_creating->registered && std::get<2>(*t_creating->registered))
    mine = std::get<0>(*t_creating->registered);
  if (resource.memory == 0 || resource.len == 0 || (resource.mem_flags & 4) == 0) return mine;
  for (const usize start : regions::taken_meeting(resource.memory, resource.len)) {
    if (mine == start) continue;
    (void)readback_released(start);
    regions::untake(start);
    shadow::let_go_taken(start);
    if (g_stale_takes.fetch_add(1, std::memory_order_relaxed) == 0)
      log_text(Level::Warn, kModule,
               std::format("a buffer was created over a buffer the GPU owns whose release was not seen: the old one "
                           "is given back (said once; counted) taken={:#x} memory={:#x} len={} bind={:#x}",
                           start, resource.memory, resource.len, resource.bind));
  }
  return mine;
}

}  // namespace

void set_wc_heap_hooks(const WcHeapHooks& hooks) noexcept { g_hooks = hooks; }

void ring_filling(bool entering) { depth(t_ring_depth, entering); }
void taken_rings_making(bool entering) { depth(t_taken_ring_depth, entering); }
void object_rings_making(bool entering) { depth(t_object_ring_depth, entering); }

void creating(u16 bind, u16 mem_flags, bool allocates, bool initial_data) {
  const bool ring = t_ring_depth > 0;
  Creating c;
  c.bind = bind;
  c.mem_flags = mem_flags;
  c.allocates = allocates;
  c.initial_data = initial_data;
  c.ring = ring;
  c.taken_ring = ring && t_taken_ring_depth > 0;
  c.object_ring = ring && t_object_ring_depth > 0;
  t_creating = c;
  t_object = nullptr;
}

shadow::Registered registering(usize start, usize len) {
  using Kind = shadow::Registered::Kind;
  if (!t_creating || t_creating->registered) return {};
  Creating& c = *t_creating;
  // A readback object: a GPU-write bind, the readback mark, not a texture, in
  // either heap. The GPU's from its creation.
  if (c.allocates && (c.bind & 0x80) != 0 && ((c.mem_flags >> 3) & 2) != 0 && not_texture(c.mem_flags) && len > 0) {
    const bool coherent = regions::in_coherent(start, len);
    if ((coherent || regions::in_wc_heap(start, len)) && regions::take(start, len)) {
      c.registered = std::tuple{start, len, true};
      c.readback = true;
      c.decided = std::unexpected(bufobj::Out::ReadbackObject);
      if (g_hooks.readback_created != nullptr) g_hooks.readback_created(start, len, coherent);
      return shadow::Registered{Kind::Taken, true, nullptr};
    }
  }
  const bool candidate = c.allocates && detail::take_bind(class_bind(c)) && (c.mem_flags & 3) <= 1 &&
                         not_texture(c.mem_flags) && regions::in_wc_heap(start, len);
  // Left out of the taken: a ring member outside the taken rings, a readback
  // ring, or memory another taken buffer holds.
  const bool left = candidate && ((c.ring && !c.taken_ring) || ((c.mem_flags >> 3) & 2) != 0 ||
                                  !regions::take(start, len));
  const bool taken = candidate && !left;
  c.registered = std::tuple{start, len, taken};
  bufobj::ObjectRef object;
  if (taken) {
    c.decided = std::unexpected(bufobj::Out::GpuWrite);
  } else if (c.allocates && len > 0 && not_texture(c.mem_flags)) {
    const auto decided = bufobj::decide(class_bind(c), c.mem_flags, start, len);
    c.decided = decided;
    if (decided) object = bufobj::Object::make(start, len, c.bind, c.mem_flags, *decided, true, false);
  }
  if (object != nullptr) {
    t_object = object;
    return shadow::Registered{Kind::Uploaded, false, std::move(object)};
  }
  if (taken) return shadow::Registered{Kind::Taken, c.initial_data, nullptr};
  return {};
}

void create_ended(bool ok) {
  t_object = nullptr;
  if (!t_creating) return;
  const Creating c = *std::exchange(t_creating, std::nullopt);
  if (ok && c.decided && !c.decided->has_value()) bufobj::left_out(c.decided->error());
  if (c.registered && std::get<2>(*c.registered)) {
    const usize start = std::get<0>(*c.registered);
    // A failed creation gives its taken buffer back.
    if (!ok) {
      if (c.readback) (void)readback_released(start);
      regions::untake(start);
      shadow::let_go_taken(start);
    }
  }
}

void created_borrowed(const Resource& resource) {
  using bufobj::Out;
  if (!g_borrowed_releases.load(std::memory_order_relaxed) || resource.memory == 0 || resource.len == 0 ||
      resource.texture())
    return;
  const usize start = resource.memory, len = resource.len;
  if (!regions::in_wc_heap(start, 0) && !regions::in_coherent(start, 0)) return;
  if (!t_creating) return;
  const Creating& c = *t_creating;
  std::expected<bufobj::Heap, Out> decided = std::unexpected(Out::Api);
  if (!c.registered) {
    decided = bufobj::decide(class_bind(c), c.mem_flags, start, len);
    if (decided && (shadow::meets_registered(start, len) || bufobj::meets(start, len)))
      decided = std::unexpected(Out::Over);
  }
  if (decided) {
    const bufobj::ObjectRef object = bufobj::Object::make(start, len, c.bind, c.mem_flags, *decided, false, true);
    if (bufobj::created_borrowed(object)) {
      shadow::register_object(object);
    } else {
      decided = std::unexpected(Out::Over);
    }
  }
  if (!decided) bufobj::borrowed_out(decided.error());
}

void borrowed_releases_seen() { g_borrowed_releases.store(true, std::memory_order_relaxed); }

void buffer_releasing(const Resource& resource) {
  if (resource.memory == 0 || (resource.mem_flags & 4) != 0) return;
  if (const bufobj::ObjectRef object = bufobj::released_borrowed(resource.memory); object != nullptr)
    shadow::let_go_object(object);
}

void watch_rings(const RingWatch&) {}
void watched_ring_locked(usize, usize, std::optional<u8>, std::array<usize, 3>, u8, u64) {}

void stale_entry(bool) {}

void locked(const Lock& lock) {
  if (lock.ptr == 0 || lock.size == 0) return;
  if (lock.resource && g_hooks.readback_locked != nullptr &&
      g_hooks.readback_locked(lock.resource->memory, lock.mode == 1))
    return;
  if (const bufobj::ObjectRef object = lock_object(lock); object != nullptr) {
    if (lock.mode == 1) {
      object->leave(bufobj::Leave::ReadLock);
    } else {
      bufobj::lock_opened(*object);
    }
    return;
  }
  if (lock.mode == 1) {
    if (lock.resource && is_taken(*lock.resource) &&
        g_read_locks_taken.fetch_add(1, std::memory_order_relaxed) == 0)
      log_text(Level::Warn, kModule,
               std::format("a read lock on a buffer the GPU owns: the title reads GPU output that title memory does "
                           "not hold (said once; counted) memory={:#x} len={} bind={:#x}",
                           lock.resource->memory, lock.resource->len, lock.resource->bind));
    return;
  }
  if (lock.ptr > ~usize{0} - lock.size) return;
  const usize end = lock.ptr + lock.size;
  if (!regions::meets_wc_heap(lock.ptr, lock.size)) return;
  finals::end(lock.ptr, end, finals::Ended::LockOpened);
  const std::lock_guard held(g_open_lock);
  Open& entry = g_open[lock.ptr];
  entry.end = std::max(entry.end, end);
  ++entry.openers;
}

void unlocking(const Lock& lock) {
  if (lock.ptr == 0 || lock.size == 0) return;
  if (lock.resource && g_hooks.readback_closing != nullptr && g_hooks.readback_closing(lock.resource->memory)) return;
  if (lock.mode != 1) {
    if (const bufobj::ObjectRef object = lock_object(lock); object != nullptr) {
      (void)bufobj::lock_closing(*object);
      const bufobj::Closed how = shadow::object_written(object);
      bufobj::closed(*object, how);
      return;
    }
  }
  if (!lock.resource) return;
  const Resource& resource = *lock.resource;
  if (!regions::meets_wc_heap(lock.ptr, lock.size)) return;
  // Whether the lock was seen open, and this was its last opener.
  std::optional<bool> seen;
  {
    const std::lock_guard held(g_open_lock);
    const auto it = g_open.find(lock.ptr);
    if (it != g_open.end()) {
      --it->second.openers;
      const bool last = it->second.openers == 0;
      if (last) g_open.erase(it);
      seen = last;
    }
  }
  if (seen && lock.mode != 1 && is_taken(resource)) {
    (void)shadow::taken_written(resource.memory);
    return;
  }
  const usize start = std::max(lock.ptr, resource.memory);
  const usize lock_end = lock.ptr > ~usize{0} - lock.size ? ~usize{0} : lock.ptr + lock.size;
  const usize buffer_end = resource.memory > ~usize{0} - resource.len ? ~usize{0} : resource.memory + resource.len;
  const usize end = std::min(lock_end, buffer_end);
  const bool not_final = !seen || !*seen || lock.mode != 2 || resource.texture() || !resource.owned_here() ||
                         start >= end || !regions::in_wc_heap(start, end - start);
  if (!not_final) finals::make(finals::Class::WcHeap, start, end, resource.memory, "an unlock");
}

void created(const Resource& resource, bool initial_data) {
  const bool uploaded = object_created(resource);
  const std::optional<usize> mine = stale_takes(resource);
  if (resource.memory == 0 || resource.len == 0 || !resource.owned_here()) return;
  if (resource.memory > ~usize{0} - resource.len) return;
  const usize end = resource.memory + resource.len;
  if (!regions::in_wc_heap(resource.memory, resource.len)) return;
  const bool taken = mine.has_value() && regions::in_taken(resource.memory, resource.len);
  if (taken || uploaded || !initial_data) {
    finals::end(resource.memory, end, finals::Ended::Allocated);
    return;
  }
  finals::make(finals::Class::WcHeap, resource.memory, end, resource.memory, "a creation with initial data");
}

void released(usize memory, u8 cpu_kind) {
  if (memory == 0) return;
  if (const bufobj::ObjectRef object = bufobj::released(memory); object != nullptr) shadow::let_go_object(object);
  if (readback_released(memory)) {
    regions::untake(memory);
    shadow::let_go_taken(memory);
    return;
  }
  if (cpu_kind > 1) return;
  if (regions::untake(memory)) shadow::let_go_taken(memory);
  finals::end_origin(finals::Class::WcHeap, memory, finals::Ended::BufferReleased);
}

std::array<u64, 2> counts() noexcept {
  return {g_read_locks_taken.load(std::memory_order_relaxed), g_stale_takes.load(std::memory_order_relaxed)};
}

void detail::reset_for_test() {
  t_creating.reset();
  t_object = nullptr;
  t_ring_depth = t_taken_ring_depth = t_object_ring_depth = 0;
  g_borrowed_releases.store(false, std::memory_order_relaxed);
  const std::lock_guard held(g_open_lock);
  g_open.clear();
}

}  // namespace larp::gpu::wcheap
