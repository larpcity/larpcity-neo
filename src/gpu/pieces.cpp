// larp-gpu pieces.rs (see pieces.h).
#include "larp/gpu/pieces.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <format>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <variant>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/pager.h"

namespace larp::gpu::pieces {
namespace {

constexpr std::string_view kModule = "larp_gpu::pieces";
// The system copies are found by the 64 KiB parts they meet.
constexpr usize kReach = usize{1} << 16;

PiecesHooks g_hooks;

std::atomic<u64> g_range_base{0};
std::atomic<u64> g_range_size{0};
std::atomic<usize> g_classes[2]{};

std::pair<u64, u64> submissions() {
  return g_hooks.submissions != nullptr ? g_hooks.submissions() : std::pair<u64, u64>{0, 0};
}
bool in_arena(usize at, usize len) {
  return g_hooks.in_arena != nullptr ? g_hooks.in_arena(at, len) : pager::in_arena(at, len);
}
void stage_changed(u64 start, u64 end) {
  if (g_hooks.stage_changed != nullptr)
    g_hooks.stage_changed(start, end);
  else
    descriptor::stage::changed(start, end);
}
void stage_left(u64 start, u64 end) {
  if (g_hooks.stage_left != nullptr)
    g_hooks.stage_left(start, end);
  else
    descriptor::stage::left(start, end);
}

void said_once(std::once_flag& once, std::string_view text) {
  std::call_once(once, [&] { log_text(Level::Warn, kModule, std::string(text)); });
}
std::once_flag g_said_slots, g_said_buffer, g_said_upload;

u64 round_up(u64 v, u64 to) { return (v + to - 1) / to * to; }

struct Piece {
  u64 id = 0;
  u32 slot = 0;
  u64 offset = 0;
  u64 len = 0;
  usize system = 0;
  usize used = 0;
  usize object = 0;
  bool written = false;
  std::shared_ptr<void> span;

  [[nodiscard]] bool meets(usize a, usize b) const { return system < b && a < system + std::max<usize>(used, 1); }
};

struct Buffer {
  shadow::HostRef resource;
  u32 slots = 0;
  // A large buffer's free units (none: an own buffer).
  std::optional<std::map<u32, u32>> free;
  std::shared_ptr<void> sparse;
};

struct RestUnits {
  u32 slot, first, n;
  std::shared_ptr<void> span;
};
struct RestOwn {
  u32 slot;
};
using Rest = std::variant<RestUnits, RestOwn>;

struct Upload {
  shadow::HostRef buffer;
  u8* data = nullptr;
  u64 used = 0;
};

// What `cut` wants made with no lock held.
struct WantOwn {
  u64 len;
};
struct WantUpload {};
using Want = std::variant<WantOwn, WantUpload>;
using Made = std::variant<UploadBuffer, Upload>;  // own upload memory, or a block
struct Cut {
  shadow::HostRef buffer;
  u64 offset = 0;
  u8* data = nullptr;
};

std::shared_mutex g_shadows_lock;
std::vector<shadow::ShadowRef> g_shadows;

u32 slot_of(u64 address) { return static_cast<u32>((address - g_range_base.load(std::memory_order_relaxed)) / kLarge); }
u64 slot_address(u32 slot) { return g_range_base.load(std::memory_order_relaxed) + u64{slot} * kLarge; }

std::atomic<bool> g_has_copies{false};
std::atomic<u64> g_next_rest{~u64{0}};

struct State {
  std::map<u32, Buffer> buffers;
  std::vector<bool> taken;
  std::map<u64, Piece> pieces;
  std::unordered_map<usize, std::vector<u64>> by_system;
  std::unordered_map<usize, u64> by_object;
  std::deque<std::pair<u64, Rest>> resting;
  std::vector<CopyUp> copies;
  u64 bytes = 0;
  std::optional<Upload> upload;
  u64 next_id = 0;

  // The piece holding `address`.
  [[nodiscard]] const std::pair<const u64, Piece>* at(u64 address) const {
    auto it = pieces.upper_bound(address);
    if (it == pieces.begin()) return nullptr;
    --it;
    return address < it->first + std::max(it->second.len, kUnit) ? &*it : nullptr;
  }

  // The pieces whose system copies meet [a, b).
  [[nodiscard]] std::vector<u64> meeting(usize a, usize b) const {
    std::vector<u64> found;
    for (usize part = a / kReach; part <= (std::max(b, a + 1) - 1) / kReach; ++part) {
      const auto there = by_system.find(part);
      if (there == by_system.end()) continue;
      for (const u64 address : there->second)
        if (const auto p = pieces.find(address); p != pieces.end() && p->second.meets(a, b)) found.push_back(address);
    }
    std::ranges::sort(found);
    found.erase(std::unique(found.begin(), found.end()), found.end());
    return found;
  }

  void store_next_rest() {
    g_next_rest.store(resting.empty() ? ~u64{0} : resting.front().first, std::memory_order_release);
  }

  // The releases whose submissions have finished: their space free again.
  // What they let go is returned, to drop with no lock held.
  std::vector<std::shared_ptr<void>> settle() {
    const u64 finished = submissions().second;
    std::vector<std::shared_ptr<void>> dropped;
    while (!resting.empty() && resting.front().first <= finished) {
      Rest rest = std::move(resting.front().second);
      resting.pop_front();
      if (auto* units = std::get_if<RestUnits>(&rest)) {
        if (const auto b = buffers.find(units->slot); b != buffers.end() && b->second.free)
          detail::give(*b->second.free, units->first, units->n);
        if (units->span) dropped.push_back(std::move(units->span));
      } else {
        const u32 slot = std::get<RestOwn>(rest).slot;
        if (const auto b = buffers.find(slot); b != buffers.end()) {
          {
            const std::unique_lock w(g_shadows_lock);
            for (u32 s = slot; s < slot + b->second.slots; ++s) {
              taken[s] = false;
              if (s < g_shadows.size()) g_shadows[s].reset();
            }
          }
          const u64 start = slot_address(slot);
          stage_changed(start, start + u64{b->second.slots} * kLarge);
          if (b->second.resource) dropped.push_back(std::move(b->second.resource));
          if (b->second.sparse) dropped.push_back(std::move(b->second.sparse));
          buffers.erase(b);
        }
      }
    }
    store_next_rest();
    return dropped;
  }

  [[nodiscard]] std::optional<u32> free_slots(u32 n) const {
    u32 run = 0;
    for (usize i = 0; i < taken.size(); ++i) {
      run = taken[i] ? 0 : run + 1;
      if (run == n) return static_cast<u32>(i + 1 - n);
    }
    return std::nullopt;
  }

  std::optional<u32> new_buffer(u32 slots, u64 size, bool large) {
    if (taken.empty()) taken.assign(g_range_size.load(std::memory_order_relaxed) / kLarge, false);
    const std::optional<u32> slot = free_slots(slots);
    if (!slot) {
      said_once(g_said_slots,
                "pieces: their address range is full; buffers made from now on are served from title memory (said "
                "once; counted)");
      return std::nullopt;
    }
    std::optional<Reserved> reserved;
    if (large) {
      if (g_hooks.reserved_buffer != nullptr) reserved = g_hooks.reserved_buffer(size, kChunk);
      if (!reserved && g_hooks.reserved_whole != nullptr) g_hooks.reserved_whole();
    }
    shadow::HostRef resource;
    u64 gpu = 0;
    std::shared_ptr<void> sparse;
    if (reserved) {
      resource = reserved->resource;
      gpu = reserved->gpu;
      sparse = reserved->sparse;
    } else if (g_hooks.uav_buffer != nullptr) {
      if (auto made = g_hooks.uav_buffer(size)) {
        resource = std::move(made->resource);
        gpu = made->gpu;
      }
    }
    if (!resource) {
      said_once(g_said_buffer,
                "pieces: no buffer on the card for more pieces; buffers made from now on are served from title memory "
                "(said once; counted)");
      return std::nullopt;
    }
    const u64 start = slot_address(*slot);
    const shadow::ShadowRef copy = shadow::Shadow::make_pieces(resource, gpu, start, size);
    {
      const std::unique_lock w(g_shadows_lock);
      for (u32 s = *slot; s < *slot + slots; ++s) {
        taken[s] = true;
        if (s < g_shadows.size()) g_shadows[s] = copy;
      }
    }
    stage_changed(start, start + u64{slots} * kLarge);
    Buffer b{std::move(resource), slots, std::nullopt, std::move(sparse)};
    if (large) b.free = std::map<u32, u32>{{0, kUnits}};
    buffers.emplace(*slot, std::move(b));
    return slot;
  }

  // Room for a piece of `len` bytes: its slot, offset and span.
  struct Room {
    u32 slot;
    u64 offset;
    std::shared_ptr<void> span;
  };
  std::optional<Room> room(u64 len) {
    if (len > kOwn) {
      const u64 size = round_up(len + kTail, u64{1} << 16);
      const auto slot = new_buffer(static_cast<u32>((size + kLarge - 1) / kLarge), size, false);
      if (!slot) return std::nullopt;
      return Room{*slot, 0, nullptr};
    }
    const auto n = static_cast<u32>(len / kUnit);
    std::optional<std::pair<u32, u32>> found;
    for (auto& [slot, b] : buffers) {
      if (!b.free) continue;
      if (const auto first = detail::take_units(*b.free, n)) {
        found = std::pair{slot, *first};
        break;
      }
    }
    if (!found) {
      const auto slot = new_buffer(1, kLarge, true);
      if (!slot) return std::nullopt;
      const auto first = detail::take_units(*buffers.at(*slot).free, n);
      if (!first) return std::nullopt;
      found = std::pair{*slot, *first};
    }
    const auto [slot, first] = *found;
    const u64 offset = u64{first} * kUnit;
    Buffer& b = buffers.at(slot);
    std::shared_ptr<void> span;
    if (b.sparse) {
      if (g_hooks.span != nullptr) span = g_hooks.span(b.sparse, offset, len);
      if (!span) {
        if (b.free) detail::give(*b.free, first, n);
        return std::nullopt;
      }
    }
    return Room{slot, offset, std::move(span)};
  }

  // The piece at `address` gone: its space free once the submissions started
  // now have finished.
  void release(u64 address) {
    const auto it = pieces.find(address);
    if (it == pieces.end()) return;
    Piece p = std::move(it->second);
    pieces.erase(it);
    stage_left(address, address + std::max<u64>(p.len, 1));
    for (usize part = p.system / kReach; part <= (p.system + std::max<usize>(p.used, 1) - 1) / kReach; ++part) {
      if (const auto there = by_system.find(part); there != by_system.end()) {
        std::erase(there->second, address);
        if (there->second.empty()) by_system.erase(there);
      }
    }
    if (const auto o = by_object.find(p.object); o != by_object.end() && o->second == address) by_object.erase(o);
    const u64 started = submissions().first;
    const auto b = buffers.find(p.slot);
    const bool own = b != buffers.end() && !b->second.free;
    if (own)
      resting.emplace_back(started, RestOwn{p.slot});
    else
      resting.emplace_back(started, RestUnits{p.slot, static_cast<u32>(p.offset / kUnit),
                                              static_cast<u32>(p.len / kUnit), std::move(p.span)});
    store_next_rest();
  }

  // Upload memory for `len` bytes, from what `made` holds if this needs it:
  // the cut and what it replaced, or what to make first.
  std::variant<std::pair<Cut, std::optional<Made>>, Want> cut(u64 len, std::optional<Made> made) {
    if (len > kOwnUpload) {
      if (made)
        if (auto* own = std::get_if<UploadBuffer>(&*made)) return std::pair{Cut{own->resource, 0, own->data}, std::nullopt};
      return WantOwn{len};
    }
    const u64 len16 = round_up(len, 16);
    std::optional<Made> spare = std::move(made);
    if (!upload || upload->used + len16 > kUpload) {
      if (!spare || !std::holds_alternative<Upload>(*spare)) return WantUpload{};
      std::optional<Made> old;
      if (upload) old = Made{std::move(*upload)};
      upload = std::get<Upload>(std::move(*spare));
      spare = std::move(old);
    }
    const u64 at = upload->used;
    upload->used += len16;
    return std::pair{Cut{upload->buffer, at, upload->data + at}, std::move(spare)};
  }
};

std::mutex g_lock;
std::condition_variable g_drained;
State g_state;

std::optional<Made> make_upload(const Want& want) {
  if (g_hooks.upload_buffer == nullptr) return std::nullopt;
  if (const auto* own = std::get_if<WantOwn>(&want)) {
    auto made = g_hooks.upload_buffer(own->len);
    if (!made) return std::nullopt;
    return Made{std::move(*made)};
  }
  auto made = g_hooks.upload_buffer(kUpload);
  if (!made) return std::nullopt;
  return Made{Upload{std::move(made->resource), made->data, 0}};
}

std::optional<Cut> upload(u64 len) {
  Want want;
  {
    const std::lock_guard held(g_lock);
    auto got = g_state.cut(len, std::nullopt);
    if (auto* cut = std::get_if<0>(&got)) return std::move(cut->first);
    want = std::get<Want>(got);
  }
  std::optional<Made> made = make_upload(want);
  if (!made) return std::nullopt;
  std::optional<Made> spare;
  std::optional<Cut> out;
  {
    const std::lock_guard held(g_lock);
    auto got = g_state.cut(len, std::move(made));
    if (auto* cut = std::get_if<0>(&got)) {
      out = std::move(cut->first);
      spare = std::move(cut->second);
    }
  }
  return out;  // `spare` dropped here, with no lock held
}

void wait_for_room(u64 len) {
  std::unique_lock held(g_lock);
  const auto busy = [&] { return g_state.bytes > 0 && g_state.bytes + len > kMost; };
  if (busy()) g_drained.wait_for(held, std::chrono::seconds(1), [&] { return !busy(); });
  g_state.bytes += len;
}

void release_room(u64 len) {
  const std::lock_guard held(g_lock);
  g_state.bytes -= std::min(g_state.bytes, len);
}

void reap(std::vector<std::shared_ptr<void>> dropped) {
  if (dropped.empty()) return;
  if (g_hooks.reap_now != nullptr) g_hooks.reap_now(std::move(dropped));
}

// The system copy's bytes [system, system + len) up to the piece at
// `address` (made `id`), at `at` in it.
void go_up(u64 address, u64 id, usize system, usize len, u64 at) {
  if (len == 0) return;
  wait_for_room(len);
  const std::optional<Cut> cut = upload(len);
  if (!cut) {
    said_once(g_said_upload, "pieces: no upload memory; a piece's bytes did not go up (said once; counted)");
    release_room(len);
    return;
  }
  if (g_hooks.read_title != nullptr)
    (void)g_hooks.read_title(system, cut->data, len);
  else
    std::memcpy(cut->data, reinterpret_cast<const void*>(system), len);
  const std::lock_guard held(g_lock);
  const auto p = g_state.pieces.find(address);
  const auto b = p != g_state.pieces.end() && p->second.id == id ? g_state.buffers.find(p->second.slot)
                                                                  : g_state.buffers.end();
  if (b == g_state.buffers.end()) {
    // Released meanwhile.
    g_state.bytes -= std::min<u64>(g_state.bytes, len);
    return;
  }
  g_state.copies.push_back(CopyUp{b->second.resource, cut->buffer, cut->offset, p->second.offset + at, len});
  g_has_copies.store(true, std::memory_order_release);
}

bool opened() { return g_range_size.load(std::memory_order_relaxed) != 0; }

}  // namespace

void set_pieces_hooks(const PiecesHooks& hooks) noexcept { g_hooks = hooks; }

void open(usize base, usize len) {
  const u64 slots = len / kLarge;
  g_range_base.store(base, std::memory_order_relaxed);
  g_range_size.store(slots * kLarge, std::memory_order_relaxed);
  {
    const std::unique_lock w(g_shadows_lock);
    g_shadows.assign(slots, nullptr);
  }
  log_text(Level::Debug, kModule,
           std::format("pieces: buffers of streamed memory are named by addresses in this range base={:#x} len={:#x} "
                       "slots={}",
                       base, slots * kLarge, slots));
}

void not_reserved(usize len) {
  log_text(Level::Warn, kModule,
           std::format("pieces: their address range could not be reserved; streamed buffers are served from title "
                       "memory len={:#x}",
                       len));
}

bool holds(u64 at, u64) noexcept {
  return at - g_range_base.load(std::memory_order_relaxed) < g_range_size.load(std::memory_order_relaxed);
}

void classes(usize placed, usize vertex) noexcept {
  g_classes[0].store(placed, std::memory_order_relaxed);
  g_classes[1].store(vertex, std::memory_order_relaxed);
}

std::optional<u64> make(usize object, usize, usize system, usize len, u16) {
  if (!opened()) return std::nullopt;
  if (!in_arena(system, std::max<usize>(len, 1))) {
    // An object made again outside the arena lets its piece go.
    const std::lock_guard held(g_lock);
    if (const auto old = g_state.by_object.find(object); old != g_state.by_object.end()) g_state.release(old->second);
    return std::nullopt;
  }
  const u64 plen = round_up(std::max<u64>(len, 1), kUnit);
  std::vector<std::shared_ptr<void>> settled;
  u64 address = 0, id = 0;
  {
    const std::lock_guard held(g_lock);
    State& s = g_state;
    settled = s.settle();
    if (const auto old = s.by_object.find(object); old != s.by_object.end()) s.release(old->second);
    // No room: the buffer is served from title memory.
    if (auto room = s.room(plen)) {
      address = slot_address(room->slot) + room->offset;
      id = ++s.next_id;
      s.pieces.emplace(address, Piece{id, room->slot, room->offset, plen, system, len, object, false,
                                      std::move(room->span)});
      for (usize part = system / kReach; part <= (system + std::max<usize>(len, 1) - 1) / kReach; ++part)
        s.by_system[part].push_back(address);
      s.by_object[object] = address;
    }
  }
  reap(std::move(settled));
  if (id == 0) return std::nullopt;
  go_up(address, id, system, len, 0);
  return address;
}

void unmade(u64 address) {
  const std::lock_guard held(g_lock);
  g_state.release(address);
}

void ended(usize object, usize) {
  if (!opened()) return;
  const std::lock_guard held(g_lock);
  if (const auto it = g_state.by_object.find(object); it != g_state.by_object.end()) g_state.release(it->second);
}

std::vector<CopyUp> take() {
  if (!g_has_copies.load(std::memory_order_acquire) &&
      g_next_rest.load(std::memory_order_acquire) > submissions().second)
    return {};
  std::vector<std::shared_ptr<void>> settled;
  std::vector<CopyUp> copies;
  u64 had = 0;
  {
    const std::lock_guard held(g_lock);
    settled = g_state.settle();
    copies = std::exchange(g_state.copies, {});
    g_has_copies.store(false, std::memory_order_release);
    had = std::exchange(g_state.bytes, 0);
  }
  reap(std::move(settled));
  if (had != 0) g_drained.notify_all();
  return copies;
}

void filled(usize system, usize len) {
  if (!opened() || len == 0) return;
  struct Found {
    u64 address, id;
    usize from, n;
    u64 at;
  };
  std::vector<Found> found;
  {
    const std::lock_guard held(g_lock);
    const usize a = system, b = system + len;
    for (const u64 address : g_state.meeting(a, b)) {
      const Piece& p = g_state.pieces.at(address);
      const usize from = std::max(a, p.system);
      const usize to = std::min(b, p.system + p.used);
      if (to > from) found.push_back({address, p.id, from, to - from, from - p.system});
    }
  }
  for (const Found& f : found) go_up(f.address, f.id, f.from, f.n, f.at);
}

void released(usize system, usize len) {
  if (!opened()) return;
  const std::lock_guard held(g_lock);
  for (const u64 address : g_state.meeting(system, system + std::max<usize>(len, 1))) g_state.release(address);
}

shadow::ShadowRef answer(u64 address) {
  if (!holds(address, 1)) return nullptr;
  const std::shared_lock r(g_shadows_lock);
  const u32 slot = slot_of(address);
  return slot < g_shadows.size() ? g_shadows[slot] : nullptr;
}

std::optional<u64> system(u64 address) {
  if (!holds(address, 1)) return std::nullopt;
  const std::lock_guard held(g_lock);
  const auto* p = g_state.at(address);
  if (p == nullptr) return std::nullopt;
  return u64{p->second.system} + (address - p->first);
}

u64 readable(u64 at, u64 len, Reader) {
  if (!holds(at, len)) return at;
  const std::lock_guard held(g_lock);
  const auto* p = g_state.at(at);
  return p == nullptr ? at : u64{p->second.system} + (at - p->first);
}

std::optional<u64> readable_unwritten(u64 at, u64 len, Reader) {
  if (!holds(at, len)) return at;
  const std::lock_guard held(g_lock);
  const auto* p = g_state.at(at);
  if (p == nullptr) return at;
  if (p->second.written) return std::nullopt;
  return u64{p->second.system} + (at - p->first);
}

void gpu_written(u64 address, u64) {
  const std::lock_guard held(g_lock);
  const auto* p = g_state.at(address);
  if (p != nullptr) g_state.pieces.at(p->first).written = true;
}

void refused(Refused what, u64 at, u64 len) {
  static constexpr std::string_view kRefusals[] = {"post-build sizes", "list writes", "title copies in memory"};
  static std::once_flag said[3];
  const auto i = static_cast<usize>(what);
  std::call_once(said[i], [&] {
    log_text(Level::Warn, kModule,
             std::format("pieces: a write of the layer's own at a piece's address is refused ({}; said once per kind, "
                         "counted) at={:#x} len={}",
                         kRefusals[i], at, len));
  });
}

std::optional<u64> alias_source(usize object, u64) {
  if (!opened()) return std::nullopt;
  const std::lock_guard held(g_lock);
  const auto it = g_state.by_object.find(object);
  if (it == g_state.by_object.end()) return std::nullopt;
  return it->second;
}

std::optional<u32> detail::take_units(std::map<u32, u32>& free, u32 n) {
  const auto it = std::ranges::find_if(free, [&](const auto& run) { return run.second >= n; });
  if (it == free.end()) return std::nullopt;
  const auto [first, len] = *it;
  free.erase(it);
  if (len > n) free.emplace(first + n, len - n);
  return first;
}

void detail::give(std::map<u32, u32>& free, u32 first, u32 n) {
  if (auto before = free.lower_bound(first); before != free.begin()) {
    --before;
    if (before->first + before->second == first) {
      first = before->first;
      n += before->second;
      free.erase(before);
    }
  }
  if (const auto after = free.find(first + n); after != free.end()) {
    n += after->second;
    free.erase(after);
  }
  free.emplace(first, n);
}

u64 detail::waiting() {
  const std::lock_guard held(g_lock);
  return g_state.bytes;
}

void detail::reset_for_test() {
  {
    const std::lock_guard held(g_lock);
    g_state = State{};
  }
  g_has_copies.store(false);
  g_next_rest.store(~u64{0});
  g_range_base.store(0);
  g_range_size.store(0);
  const std::unique_lock w(g_shadows_lock);
  g_shadows.clear();
}

}  // namespace larp::gpu::pieces
