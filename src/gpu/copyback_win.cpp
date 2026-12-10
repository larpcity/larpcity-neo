// larp-gpu copyback.rs and copyback/buffers.rs, in part (see copyback.h).
#include "larp/gpu/copyback.h"

#include <cstring>
#include <format>
#include <map>
#include <shared_mutex>

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::copyback {
namespace {

constexpr std::string_view kModule = "larp_gpu::copyback";
constexpr std::string_view kBuffersModule = "larp_gpu::copyback::buffers";

CopybackHooks g_hooks;

std::array<std::atomic<u64>, detail::kMaps> g_maps{};
void add_map(detail::Map i) { g_maps[i].fetch_add(1, std::memory_order_relaxed); }

void warn_once(std::once_flag& once, std::string_view module, const std::string& text) {
  std::call_once(once, [&] { log_text(Level::Warn, module, text); });
}

bool read_title(usize from, std::span<u8> into) {
  return g_hooks.read_title != nullptr && g_hooks.read_title(from, into);
}

}  // namespace

void set_copyback_hooks(const CopybackHooks& hooks) noexcept { g_hooks = hooks; }

namespace buffers {
namespace {

std::array<std::atomic<u64>, kCounts> g_ever{};
void add(usize i, u64 n) { g_ever[i].fetch_add(n, std::memory_order_relaxed); }

// Said once for each Case.
void warn_once_by(std::array<std::once_flag, kCases>& once, Case kase, const std::string& text) {
  std::call_once(once[static_cast<usize>(kase)], [&] { log_text(Level::Warn, kBuffersModule, text); });
}

// A readback buffer of the layer's, mapped from its making to its release.
struct Block {
  // One reference.
  ID3D12Resource* buffer = nullptr;
  usize data = 0;
  u64 size = 0;
};

// The one place a buffer's reference goes: retired once no submission in
// flight copies into it. A buffer of its own, its mapping goes with it.
void release(Block block) {
  add(kReleased, 1);
  add(kReleasedBytes, block.size);
  if (block.buffer == nullptr) return;
  if (g_hooks.retire != nullptr) {
    g_hooks.retire(block.buffer);
  } else {
    block.buffer->Release();
  }
}

// A buffer of `size` bytes in the readback heap, mapped, zeroed. A committed
// buffer of its own, not a piece of a heap of ours: a piece's memory outlives
// the piece and is handed out again, where a reader of a released buffer must
// find no memory.
std::optional<Block> make_block(u64 size) {
  ID3D12Device* const device = g_hooks.device != nullptr ? g_hooks.device() : nullptr;
  if (device == nullptr) return std::nullopt;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = std::max<u64>(size, 1);
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* buffer = nullptr;
  const HRESULT made = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                       D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                       __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffer));
  if (FAILED(made) || buffer == nullptr) {
    static std::once_flag once;
    warn_once(once, kBuffersModule,
              std::format("readback buffers: none could be made for a texture the card writes and the CPU reads "
                          "(said once) error={:#x} size={}",
                          static_cast<u32>(made), size));
    return std::nullopt;
  }
  void* data = nullptr;
  if (FAILED(buffer->Map(0, nullptr, &data)) || data == nullptr) {
    buffer->Release();
    return std::nullopt;
  }
  std::memset(data, 0, static_cast<usize>(size));
  // Count only resources that were successfully mapped for readback.
  hostmem::committed(hostmem::Pool::ReadBack, heap, buffer);
  add(kMade, 1);
  add(kMadeBytes, size);
  return Block{buffer, reinterpret_cast<usize>(data), size};
}

// An item's block.
struct ItemBlock {
  Block block;
  usize resource = 0;
  u32 subresource = 0;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
  // The footprint's rows (of blocks, for a block format).
  u32 rows = 0;
};

struct Kepts {
  std::map<usize, std::shared_ptr<Kept>> by_resource;
  // Asked for with a host copy already made (a write sent before the ask), or
  // owed a copy no list could take: copied once behind the next submission.
  std::vector<Work> first;
  // The blocks of live items, by address.
  std::map<usize, ItemBlock> items;
};

std::shared_mutex g_lock;
Kepts g_kepts;

// The second reference of `k`'s buffer, for its release while `k` (which
// holds its own) may live on in work in flight.
Block block_of(const Kept& k) {
  k.buffer->AddRef();
  return Block{k.buffer, k.data, k.size};
}

constexpr u32 kDepthFlag = 0x2;

}  // namespace

Kept::~Kept() {
  if (buffer != nullptr) buffer->Release();
}

u64 ever(Count which) noexcept { return g_ever[which].load(std::memory_order_relaxed); }

std::expected<usize, std::string_view> texture_buffer(usize resource, Case kase) {
  add(kAsked + static_cast<usize>(kase), 1);
  {
    const std::shared_lock held(g_lock);
    const auto it = g_kepts.by_resource.find(resource);
    if (it != g_kepts.by_resource.end()) {
      add(kAgain, 1);
      return it->second->data;
    }
  }
  const auto refused = [](std::string_view why) {
    add(kRefused, 1);
    return std::unexpected(why);
  };
  const auto self = reinterpret_cast<object::This>(resource);
  if (!resource::is_resource(self)) return refused("the texture's resource object is not one of the layer's");
  const auto memory = resource::texture_memory(self);
  if (!memory) return refused("the resource object is no texture, or one at a handle");
  const formats::ResourceDesc& desc = memory->second;
  if ((desc.flags & kDepthFlag) != 0 || desc.sample_count > 1) return refused("a depth or multisampled texture");
  // A host copy made before the ask may hold a write sent before it.
  std::shared_ptr<resource::HostTexture> before = resource::host_copy_made(self);
  std::shared_ptr<resource::HostTexture> copy = before != nullptr ? before : resource::host_copy(self);
  if (copy == nullptr) return refused("no host copy of the texture");
  // The readers find texels in the console's plain layout, rows at its pitch
  // of level 0.
  std::optional<std::pair<bool, u64>> console;
  if (const auto layout = resource::texture_layout(desc); layout && !layout->planes.empty()) {
    const auto& plane = layout->planes.front();
    if (!plane.layout.mips.empty())
      console = std::pair{plane.layout.desc.swizzle.value == 0,
                          u64{plane.layout.mips.front().pitch} * u64{plane.layout.desc.element_bytes}};
  }
  ID3D12Resource* const texture = copy->texture;
  const resource::HostTexture* const host = copy.get();
  const auto made =
      detail::make_for(resource, kase, Source{std::move(copy), texture, host}, before != nullptr, console);
  if (!made) add(kRefused, 1);
  return made;
}

std::expected<usize, std::string_view> detail::make_for(usize resource, Case kase, const Source& source, bool before,
                                                        std::optional<std::pair<bool, u64>> console) {
  ID3D12Device* const device = g_hooks.device != nullptr ? g_hooks.device() : nullptr;
  if (device == nullptr) return std::unexpected("no host");
  const D3D12_RESOURCE_DESC d = source.texture->GetDesc();
  const u32 parts = std::max<u32>(d.MipLevels, 1) *
                    (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : std::max<u32>(d.DepthOrArraySize, 1));
  if (parts > 1) {
    add(kMoreParts + static_cast<usize>(kase), 1);
    static std::array<std::once_flag, kCases> once;
    warn_once_by(once, kase,
                 std::format("a texture the card writes and the CPU reads has more than one subresource: its first "
                             "alone is copied case={} parts={}",
                             static_cast<u32>(kase), parts));
  }
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
  UINT rows = 0;
  UINT64 total = 0;
  device->GetCopyableFootprints(&d, 0, 1, 0, &footprint, &rows, nullptr, &total);
  if (total == 0 || total == ~UINT64{0}) return std::unexpected("no copyable footprint");
  // Every row whole, the last's padding included: a reader may read the last
  // row at the row pitch.
  total = std::max<u64>(total, u64{footprint.Footprint.RowPitch} * rows * std::max<u32>(footprint.Footprint.Depth, 1));
  if (console != std::optional<std::pair<bool, u64>>(std::pair{true, u64{footprint.Footprint.RowPitch}})) {
    add(kPitchDiffers + static_cast<usize>(kase), 1);
    static std::array<std::once_flag, kCases> once;
    warn_once_by(once, kase,
                 std::format("a texture the card writes and the CPU reads is not in the plain layout with rows at its "
                             "buffer's pitch (console: plain, row pitch): its readers find texels elsewhere than the "
                             "console's case={} console={} buffer={}",
                             static_cast<u32>(kase),
                             console ? std::format("({}, {})", console->first, console->second) : "none",
                             footprint.Footprint.RowPitch));
  }
  const std::optional<Block> block = make_block(total);
  if (!block) return std::unexpected("no read-back buffer");
  auto k = std::make_shared<Kept>(kase, block->buffer, block->data, block->size, footprint);
  const usize data = k->data;
  {
    std::unique_lock held(g_lock);
    if (const auto other = g_kepts.by_resource.find(resource); other != g_kepts.by_resource.end()) {
      // Asked for on two threads at once: the first made stands.
      const usize stands = other->second->data;
      held.unlock();
      release(block_of(*k));
      return stands;
    }
    g_kepts.by_resource.emplace(resource, k);
    if (before) g_kepts.first.push_back(Work{k, source});
  }
  add(kMadeBy + static_cast<usize>(kase), 1);
  add(kMadeBytesBy + static_cast<usize>(kase), total);
  log_text(Level::Debug, kBuffersModule,
           std::format("readback buffers: made for a texture the card writes and the CPU reads resource={:#x} "
                       "case={} bytes={} row_pitch={}",
                       resource, static_cast<u32>(kase), total, footprint.Footprint.RowPitch));
  return data;
}

void forget(usize resource) {
  std::shared_ptr<Kept> k;
  {
    {
      const std::shared_lock held(g_lock);
      if (!g_kepts.by_resource.contains(resource)) return;
    }
    const std::unique_lock held(g_lock);
    const auto it = g_kepts.by_resource.find(resource);
    if (it == g_kepts.by_resource.end()) return;
    k = std::move(it->second);
    g_kepts.by_resource.erase(it);
    std::erase_if(g_kepts.first, [&](const Work& w) { return w.kept == k; });
  }
  release(block_of(*k));
}

std::vector<Work> written(std::span<const std::pair<usize, Source>> wrote) {
  std::vector<Work> work;
  bool any_first = false;
  {
    const std::shared_lock held(g_lock);
    if (g_kepts.by_resource.empty()) return work;
    for (const auto& [resource, source] : wrote) {
      const auto it = g_kepts.by_resource.find(resource);
      if (it == g_kepts.by_resource.end()) continue;
      if (std::ranges::any_of(work, [&](const Work& w) { return w.kept == it->second; })) continue;
      work.push_back(Work{it->second, source});
    }
    any_first = !g_kepts.first.empty();
  }
  if (any_first) {
    std::vector<Work> first;
    {
      const std::unique_lock held(g_lock);
      first = std::exchange(g_kepts.first, {});
    }
    std::erase_if(first, [&](const Work& f) {
      return std::ranges::any_of(work, [&](const Work& w) { return w.kept == f.kept; });
    });
    add(kFirstCopies, first.size());
    work.insert(work.end(), std::make_move_iterator(first.begin()), std::make_move_iterator(first.end()));
  }
  return work;
}

void record(ID3D12GraphicsCommandList* list, std::span<const Work> work) {
  for (const Work& w : work) {
    D3D12_TEXTURE_COPY_LOCATION dst{};
    dst.pResource = w.kept->buffer;
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint = w.kept->footprint;
    D3D12_TEXTURE_COPY_LOCATION src{};
    src.pResource = w.source.texture;
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = 0;
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  }
}

void sent(std::span<const Work> work, u64 frame) {
  for (const Work& w : work) {
    add(kCopiesBy + static_cast<usize>(w.kept->kase), 1);
    add(kCopyBytesBy + static_cast<usize>(w.kept->kase), w.kept->size);
    const std::lock_guard air(w.kept->air);
    w.kept->in_air.push_back(frame);
  }
}

void not_recorded(std::span<const Work> work) {
  add(kNotRecorded, work.size());
  const std::unique_lock held(g_lock);
  for (const Work& w : work) {
    const bool live = std::ranges::any_of(g_kepts.by_resource, [&](const auto& e) { return e.second == w.kept; });
    const bool owed = std::ranges::any_of(g_kepts.first, [&](const Work& f) { return f.kept == w.kept; });
    if (live && !owed) g_kepts.first.push_back(w);
  }
}

void ran(Kept& k, u64 frame) {
  {
    const std::lock_guard air(k.air);
    if (!k.in_air.empty()) k.in_air.erase(k.in_air.begin());
  }
  k.ran_sent.store(frame + 1, std::memory_order_relaxed);
  const u64 now = frame::current();
  const u64 waited = now > frame ? now - frame : 0;
  add(kRan, 1);
  add(kLatencyFrames, waited);
  u64 most = g_ever[kLatencyMost].load(std::memory_order_relaxed);
  while (waited > most && !g_ever[kLatencyMost].compare_exchange_weak(most, waited, std::memory_order_relaxed)) {
  }
}

bool card_written(usize resource) {
  const auto self = reinterpret_cast<object::This>(resource);
  if (!resource::is_resource(self)) return false;
  const auto memory = resource::texture_memory(self);
  if (!memory) return false;
  const formats::ResourceDesc& desc = memory->second;
  return (desc.flags & kDepthFlag) == 0 && desc.sample_count <= 1 &&
         (!resource::title_fills(self) || resource::host_wrote(self)) && resource::host_copy(self) != nullptr;
}

std::expected<usize, std::string_view> item_block(usize resource, u32 level, u32 slice, u32 pitch, u32 size) {
  std::shared_ptr<resource::HostTexture> copy = resource::host_copy(reinterpret_cast<object::This>(resource));
  if (copy == nullptr) return std::unexpected("no host copy of the texture");
  ID3D12Resource* const texture = copy->texture;
  const resource::HostTexture* const host = copy.get();
  return detail::item_block_for(resource, Source{std::move(copy), texture, host}, level, slice, pitch, size);
}

std::expected<usize, std::string_view> detail::item_block_for(usize resource, const Source& source, u32 level,
                                                              u32 slice, u32 pitch, u32 size) {
  ID3D12Device* const device = g_hooks.device != nullptr ? g_hooks.device() : nullptr;
  if (device == nullptr) return std::unexpected("no host");
  const D3D12_RESOURCE_DESC d = source.texture->GetDesc();
  const u32 mips = std::max<u32>(d.MipLevels, 1);
  const u32 subresource = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? level : level + slice * mips;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
  UINT rows = 0;
  device->GetCopyableFootprints(&d, subresource, 1, 0, &footprint, &rows, nullptr, nullptr);
  if (footprint.Footprint.RowPitch == 0 || rows == 0) return std::unexpected("no copyable footprint of the item's level");
  // Rows in order at the item's pitch, which its getter reads with; a pitch
  // the host's copy cannot write is said, and the host's taken.
  if (pitch >= footprint.Footprint.RowPitch && pitch % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT == 0) {
    footprint.Footprint.RowPitch = pitch;
  } else {
    add(kItemPitch, 1);
    static std::once_flag once;
    warn_once(once, kBuffersModule,
              std::format("a readback item's row pitch is not one the host's copy can write: its block's rows are at "
                          "the host's pitch={} host={}",
                          pitch, footprint.Footprint.RowPitch));
  }
  const u64 bytes = u64{footprint.Footprint.RowPitch} * rows * std::max<u32>(footprint.Footprint.Depth, 1);
  const std::optional<Block> block = make_block(std::max<u64>(bytes, size));
  if (!block) return std::unexpected("no read-back buffer");
  const usize data = block->data;
  add(kMadeBy + static_cast<usize>(Case::Item), 1);
  add(kMadeBytesBy + static_cast<usize>(Case::Item), block->size);
  add(kItems, 1);
  const std::unique_lock held(g_lock);
  g_kepts.items.insert_or_assign(data, ItemBlock{*block, resource, subresource, footprint, rows});
  return data;
}

bool item_copy(usize list, usize block) {
  ItemBlock found;
  {
    const std::shared_lock held(g_lock);
    const auto it = g_kepts.items.find(block);
    if (it == g_kepts.items.end()) return false;
    found = it->second;
    // Held for the copy's recording (an item_free meanwhile retires it).
    found.block.buffer->AddRef();
  }
  const bool recorded =
      g_hooks.copy_into_block != nullptr &&
      g_hooks.copy_into_block(reinterpret_cast<object::This>(list), reinterpret_cast<object::This>(found.resource),
                              found.subresource, found.block.buffer, found.footprint);
  found.block.buffer->Release();
  if (recorded) {
    add(kItemCopies, 1);
    add(kCopiesBy + static_cast<usize>(Case::Item), 1);
    add(kCopyBytesBy + static_cast<usize>(Case::Item), u64{found.footprint.Footprint.RowPitch} * found.rows);
  } else {
    add(kItemNotCopied, 1);
    static std::once_flag once;
    warn_once(once, kBuffersModule,
              std::format("a readback item's copy into its block was not recorded resource={:#x}", found.resource));
  }
  return true;
}

bool item_free(usize block) {
  Block gone;
  {
    const std::unique_lock held(g_lock);
    const auto it = g_kepts.items.find(block);
    if (it == g_kepts.items.end()) return false;
    gone = it->second.block;
    g_kepts.items.erase(it);
  }
  add(kItemsFreed, 1);
  release(gone);
  return true;
}

std::shared_ptr<Kept> detail::kept_for(usize resource) {
  const std::shared_lock held(g_lock);
  const auto it = g_kepts.by_resource.find(resource);
  return it == g_kepts.by_resource.end() ? nullptr : it->second;
}

void detail::reset_for_test() {
  Kepts gone;
  {
    const std::unique_lock held(g_lock);
    gone = std::exchange(g_kepts, {});
  }
  for (const auto& [resource, k] : gone.by_resource) release(block_of(*k));
  for (auto& [data, item] : gone.items) release(item.block);
}

}  // namespace buffers

namespace detail {

std::optional<u8> lock_mode(object::This resource, usize out) {
  std::array<u8, 64> lock{};
  if (out == 0 || !read_title(out, lock)) return std::nullopt;
  usize object = 0;
  std::memcpy(&object, lock.data() + 0x30, sizeof object);
  if (object == 0) return std::nullopt;
  std::array<u8, 8> d3d{};
  usize named = 0;
  if (!read_title(object + 0x20, d3d)) return std::nullopt;
  std::memcpy(&named, d3d.data(), sizeof named);
  if (named != reinterpret_cast<usize>(resource)) return std::nullopt;
  return lock[0x3C];
}

u64 map_count(Map which) noexcept { return g_maps[which].load(std::memory_order_relaxed); }

}  // namespace detail

std::optional<usize> mapped(object::This resource, usize read, usize out) {
  constexpr u8 kRead = 1;
  const std::optional<u8> mode = detail::lock_mode(resource, out);
  if (!mode) {
    add_map(detail::kMapNoLock);
    return std::nullopt;
  }
  if (*mode != kRead) {
    add_map(detail::kMapWrite);
    return std::nullopt;
  }
  if (resource::title_fills(resource) && !resource::host_wrote(resource)) {
    add_map(detail::kMapReadTitle);
    return std::nullopt;
  }
  add_map(detail::kMapRead);
  // The read range's start (D3D12_RANGE::Begin): the offset the title adds to
  // the answer.
  std::array<u8, 8> begin{};
  usize offset = 0;
  if (read != 0 && read_title(read, begin)) std::memcpy(&offset, begin.data(), sizeof offset);
  if (offset != 0) {
    add_map(detail::kMapOffset);
    static std::once_flag once;
    warn_once(once, kModule,
              std::format("a read Map of a texture the card writes adds an offset to its answer: answered with title "
                          "memory, which holds no copy of the card's resource={:#x} offset={}",
                          reinterpret_cast<usize>(resource), offset));
    return std::nullopt;
  }
  const auto address = buffers::texture_buffer(reinterpret_cast<usize>(resource), buffers::Case::ReadMap);
  if (address) {
    add_map(detail::kMapBuffer);
    return *address;
  }
  add_map(detail::kMapRefused);
  static std::once_flag once;
  warn_once(once, kModule,
            std::format("a read Map of a texture the card writes has no readback buffer: answered with title memory, "
                        "which holds no copy of the card's resource={:#x} why={}",
                        reinterpret_cast<usize>(resource), address.error()));
  return std::nullopt;
}


// ----- Readback objects -----

namespace readbacks {
namespace {

std::array<std::atomic<u64>, kCounts> g_ever{};
void add(usize i, u64 n) { g_ever[i].fetch_add(n, std::memory_order_relaxed); }

std::shared_mutex g_objects_lock;
std::map<usize, ReadbackRef> g_objects;
std::atomic<bool> g_any{false};

ID3D12Resource* card_buffer(const shadow::HostRef& buffer) {
  if (g_hooks.card_buffer != nullptr) return g_hooks.card_buffer(buffer);
  return static_cast<ID3D12Resource*>(buffer.get());
}

ID3D12Resource* new_read_back_buffer(u64 bytes) {
  if (g_hooks.read_back_buffer != nullptr) return g_hooks.read_back_buffer(bytes);
  ID3D12Device* const device = g_hooks.device != nullptr ? g_hooks.device() : nullptr;
  if (device == nullptr) return nullptr;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = std::max<u64>(bytes, 1);
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* buffer = nullptr;
  if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                             nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffer))))
    return nullptr;
  hostmem::committed(hostmem::Pool::ReadBack, heap, buffer);
  return buffer;
}

void fetch_max(std::atomic<u64>& at, u64 value) {
  u64 most = at.load(std::memory_order_relaxed);
  while (value > most && !at.compare_exchange_weak(most, value, std::memory_order_relaxed)) {
  }
}

}  // namespace

u64 ever(Count which) noexcept { return g_ever[which].load(std::memory_order_relaxed); }

Readback::~Readback() {
  for (const auto& [buffer, used] : buffers) buffer->Release();
}

ID3D12Resource* Readback::buffer(u64 number) {
  constexpr usize kMost = 4;
  const u64 finished = g_hooks.finished != nullptr ? g_hooks.finished() : 0;
  const std::lock_guard held(buffers_lock);
  for (auto& [buffer, used] : buffers)
    if (used <= finished) {
      used = number;
      buffer->AddRef();
      return buffer;
    }
  ID3D12Resource* const buffer = new_read_back_buffer(len);
  if (buffer == nullptr) return nullptr;
  add(kBuffers, 1);
  add(kBufferBytes, len);
  if (buffers.size() < kMost) {
    buffer->AddRef();
    buffers.emplace_back(buffer, number);
  }
  return buffer;
}

void Readback::begin_land() {
  seq.fetch_add(1, std::memory_order_acq_rel);
  std::atomic_thread_fence(std::memory_order_release);
}

void Readback::finish_land(std::optional<std::array<u8, 32>> h) {
  const std::lock_guard slot(hash_lock);
  hash = h;
  seq.fetch_add(1, std::memory_order_release);
}

void Readback::finish_upload(const std::array<u8, 32>& h) {
  const std::lock_guard slot(hash_lock);
  hash = h;
  seq.fetch_add(2, std::memory_order_release);
}

Compared Readback::compare_seqlocked(const std::function<std::optional<std::array<u8, 32>>()>& sample) {
  const u64 before = seq.load(std::memory_order_acquire);
  if (before % 2 != 0) return {};
  const std::optional<std::array<u8, 32>> now = sample();
  if (!now) return {};
  std::atomic_thread_fence(std::memory_order_acquire);
  const std::lock_guard slot(hash_lock);
  if (seq.load(std::memory_order_acquire) != before) return {};
  if (hash && *hash == *now) return Compared{Compared::Equal, *now, before, false};
  return Compared{Compared::Different, *now, before, hash.has_value()};
}

std::optional<std::array<u8, 32>> detail::title_hash(const Readback& rb) {
  thread_local std::vector<u8> scratch;
  scratch.resize(rb.len);
  if (!read_title(rb.start, scratch)) return std::nullopt;
  return blake3_256(scratch);
}

void created(usize start, usize len, bool coherent) {
  auto rb = std::make_shared<Readback>(start, len);
  rb->hash = detail::title_hash(*rb);
  const usize end = start + len;
  {
    const std::unique_lock held(g_objects_lock);
    // The objects it lies over are let go.
    std::vector<usize> over;
    for (auto it = g_objects.lower_bound(end); it != g_objects.begin();) {
      --it;
      if (it->first + it->second->len <= start) break;
      over.push_back(it->first);
    }
    for (const usize s : over) {
      const auto it = g_objects.find(s);
      {
        const std::lock_guard alive(it->second->alive_lock);
        it->second->alive = false;
      }
      g_objects.erase(it);
      add(kOver, 1);
    }
    g_objects.insert_or_assign(start, rb);
    g_any.store(true, std::memory_order_release);
  }
  add(kMade + (coherent ? 1 : 0), 1);
  add(kMadeBytes + (coherent ? 1 : 0), len);
  log_text(Level::Debug, kModule,
           std::format("a readback object: the GPU's, copied back behind its writers start={:#x} len={} heap={}", start,
                       len, coherent ? "coherent" : "write-combined"));
}

ReadbackRef at(usize start) {
  if (!g_any.load(std::memory_order_acquire)) return nullptr;
  const std::shared_lock held(g_objects_lock);
  const auto it = g_objects.find(start);
  return it == g_objects.end() ? nullptr : it->second;
}

ReadbackRef of(usize start, usize len) {
  ReadbackRef rb = at(start);
  return rb != nullptr && rb->len == len ? rb : nullptr;
}

bool released(usize start) {
  if (!g_any.load(std::memory_order_acquire)) return false;
  ReadbackRef rb;
  {
    const std::unique_lock held(g_objects_lock);
    const auto it = g_objects.find(start);
    if (it == g_objects.end()) return false;
    rb = std::move(it->second);
    g_objects.erase(it);
  }
  const std::lock_guard alive(rb->alive_lock);
  rb->alive = false;
  add(kReleased, 1);
  return true;
}

void Writes::insert(usize from, usize to) {
  const auto first = static_cast<usize>(
      std::ranges::partition_point(ranges, [&](const shadow::Range& r) { return r.second < from; }) - ranges.begin());
  const auto after = static_cast<usize>(
      std::ranges::partition_point(ranges, [&](const shadow::Range& r) { return r.first <= to; }) - ranges.begin());
  if (first == after) {
    ranges.insert(ranges.begin() + static_cast<std::ptrdiff_t>(first), {from, to});
  } else {
    ranges[first] = {std::min(from, ranges[first].first), std::max(to, ranges[after - 1].second)};
    ranges.erase(ranges.begin() + static_cast<std::ptrdiff_t>(first + 1),
                 ranges.begin() + static_cast<std::ptrdiff_t>(after));
  }
}

Copy::Copy(Copy&& o) noexcept
    : rb(std::move(o.rb)), copy(std::move(o.copy)), buffer(std::exchange(o.buffer, nullptr)),
      ranges(std::move(o.ranges)) {}
Copy& Copy::operator=(Copy&& o) noexcept {
  if (this != &o) {
    if (buffer != nullptr) buffer->Release();
    rb = std::move(o.rb);
    copy = std::move(o.copy);
    buffer = std::exchange(o.buffer, nullptr);
    ranges = std::move(o.ranges);
  }
  return *this;
}
Copy::~Copy() {
  if (buffer != nullptr) buffer->Release();
}
u64 Copy::bytes() const noexcept {
  u64 n = 0;
  for (const auto& [from, to] : ranges) n += to - from;
  return n;
}

std::vector<Copy> copies(std::span<const Writes> writes, u64 number) {
  std::vector<Copy> out;
  if (!g_any.load(std::memory_order_acquire)) return out;
  struct Merged {
    ReadbackRef rb;
    shadow::ShadowRef copy;
    std::vector<shadow::Range> ranges;
  };
  std::vector<Merged> merged;
  for (const Writes& w : writes) {
    if (w.copy == nullptr || !w.copy->readback || w.copy->readback_object == nullptr) continue;
    ReadbackRef rb = std::static_pointer_cast<Readback>(w.copy->readback_object);
    // Into offsets in the object, inside it.
    std::vector<shadow::Range> ranges;
    for (auto [from, to] : w.ranges) {
      from = from > rb->start ? from - rb->start : 0;
      to = std::min(to > rb->start ? to - rb->start : 0, rb->len);
      if (from < to) ranges.emplace_back(from, to);
    }
    if (ranges.empty()) continue;
    const auto it = std::ranges::find_if(merged, [&](const Merged& m) { return m.rb == rb; });
    if (it != merged.end()) {
      it->ranges.insert(it->ranges.end(), ranges.begin(), ranges.end());
    } else {
      merged.push_back(Merged{std::move(rb), w.copy, std::move(ranges)});
    }
  }
  if (!merged.empty()) add(kWriterSubmissions, 1);
  for (Merged& m : merged) {
    {
      const std::lock_guard alive(m.rb->alive_lock);
      if (!m.rb->alive) continue;
    }
    ID3D12Resource* const buffer = m.rb->buffer(number);
    if (buffer == nullptr) {
      add(kNoBuffer, 1);
      continue;
    }
    Copy c;
    c.rb = std::move(m.rb);
    c.copy = std::move(m.copy);
    c.buffer = buffer;
    c.ranges = shadow::joined(std::move(m.ranges));
    out.push_back(std::move(c));
  }
  return out;
}

void record(ID3D12GraphicsCommandList* list, std::span<const Copy> copies) {
  if (copies.empty()) return;
  // The writers' shader writes done before the copies read them.
  D3D12_RESOURCE_BARRIER uav{};
  uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  list->ResourceBarrier(1, &uav);
  for (const Copy& c : copies) {
    ID3D12Resource* const source = card_buffer(c.copy->buffer);
    for (const auto& [from, to] : c.ranges) list->CopyBufferRegion(c.buffer, from, source, from, to - from);
  }
}

void not_recorded(std::span<const Copy> copies) { add(kNoList, copies.size()); }

std::vector<Back> recorded(std::vector<Copy> copies, u64 frame) {
  std::vector<Back> backs;
  backs.reserve(copies.size());
  for (Copy& c : copies) {
    add(kCopies, 1);
    add(kCopyBytes, c.bytes());
    c.rb->sent.fetch_add(1, std::memory_order_relaxed);
    {
      const std::lock_guard air(c.rb->air);
      c.rb->in_air.push_back(frame);
    }
    backs.push_back(Back{std::move(c), frame});
  }
  return backs;
}

void land(std::vector<Back> backs) {
  const u64 now = frame::current();
  for (Back& back : backs) {
    const Copy& c = back.copy;
    Readback& rb = *c.rb;
    {
      const std::lock_guard air(rb.air);
      if (!rb.in_air.empty()) rb.in_air.pop_front();
    }
    const u64 waited = now > back.frame ? now - back.frame : 0;
    add(kLatencyFrames, waited);
    fetch_max(g_ever[kLatencyMost], waited);
    const std::lock_guard alive(rb.alive_lock);
    if (!rb.alive) {
      add(kGone, 1);
      continue;
    }
    void* data = nullptr;
    const D3D12_RANGE read{c.ranges.front().first, c.ranges.back().second};
    if (FAILED(c.buffer->Map(0, &read, &data)) || data == nullptr) {
      add(kNotMapped, 1);
      static std::once_flag once;
      warn_once(once, kModule, "a readback object's read-back buffer could not be mapped: not written");
      continue;
    }
    rb.begin_land();
    for (const auto& [from, to] : c.ranges) {
      const usize at = rb.start + from;
      const usize len = to - from;
      struct Write {
        usize at;
        const u8* from;
        usize len;
      } w{at, static_cast<const u8*>(data) + from, len};
      const auto write = [](void* context) {
        const auto& x = *static_cast<const Write*>(context);
        if (g_hooks.write_mapped != nullptr) {
          g_hooks.write_mapped(x.at, x.from, x.len);
        } else {
          std::memcpy(reinterpret_cast<void*>(x.at), x.from, x.len);
        }
      };
      if (g_hooks.our_write != nullptr) {
        g_hooks.our_write(at, len, write, &w);
      } else {
        write(&w);
      }
    }
    const D3D12_RANGE none{};
    c.buffer->Unmap(0, &none);
    rb.finish_land(detail::title_hash(rb));
    rb.landed_sent.store(back.frame + 1, std::memory_order_relaxed);
    add(kLanded, 1);
    add(kLandedBytes, c.bytes());
  }
}

void sent_up(Readback& rb, std::span<const u8> bytes) { rb.finish_upload(blake3_256(bytes)); }

void locked(Readback& rb, bool read) {
  if (!read) {
    add(kWriteLocks, 1);
    static std::once_flag once;
    std::call_once(once, [&] {
      log_text(Level::Debug, kModule,
               std::format("readback objects: a lock that may write on one (its close sends a CPU write up; said "
                           "once; counted) start={:#x} len={}",
                           rb.start, rb.len));
    });
    return;
  }
  bool in_air = false;
  {
    const std::lock_guard air(rb.air);
    in_air = !rb.in_air.empty();
  }
  const u64 landed = rb.landed_sent.load(std::memory_order_relaxed);
  const u64 now = frame::current();
  if (landed == 0) {
    add(in_air ? kReadNothing : kReadNever, 1);
  } else if (in_air) {
    const u64 age = std::clamp<u64>(now > landed - 1 ? now - (landed - 1) : 0, 1, 3);
    add(kReadInAir + static_cast<usize>(age) - 1, 1);
  } else {
    add(kReadCurrent, 1);
  }
}

void closing(Readback& rb) {
  add(kCloses, 1);
  const Compared found = rb.compare_seqlocked([&] { return detail::title_hash(rb); });
  if (found.kind == Compared::NotJudged) {
    add(kCloseNotJudged, 1);
    return;
  }
  if (found.kind == Compared::Equal) {
    add(kCloseUnchanged, 1);
    return;
  }
  add(kCpuWrites, 1);
  add(kCpuWriteBytes, rb.len);
  {
    const std::lock_guard air(rb.air);
    if (!rb.in_air.empty()) add(kCpuWritesInAir, 1);
  }
  if (g_hooks.readback_written == nullptr || !g_hooks.readback_written(rb.start)) add(kCpuWritesNoCopy, 1);
}

void detail::reset_for_test() {
  std::map<usize, ReadbackRef> gone;
  {
    const std::unique_lock held(g_objects_lock);
    gone = std::exchange(g_objects, {});
  }
  for (auto& [start, rb] : gone) {
    const std::lock_guard alive(rb->alive_lock);
    rb->alive = false;
  }
}

}  // namespace readbacks

// ----- The list behind -----

Behind behind(std::span<const std::pair<usize, buffers::Source>> wrote, std::span<const readbacks::Writes> writes,
              u64 number, std::vector<usize>& moved,
              const std::function<ID3D12CommandList*(const std::function<void(ID3D12GraphicsCommandList*)>&)>&
                  record_behind) {
  Behind out;
  // The textures read through a buffer that the runs' lists wrote.
  std::vector<buffers::Work> kept = buffers::written(wrote);
  // The readback objects the runs' lists wrote.
  std::vector<readbacks::Copy> buffer_copies = readbacks::copies(writes, number);
  if (kept.empty() && buffer_copies.empty()) return out;
  const u64 now = frame::current();
  // Every host texture copied, once: taken to where a copy reads it, where
  // the lists do not leave it there, and back.
  std::vector<barriers::Texture> to, from;
  for (usize i = 0; i < kept.size(); ++i) {
    if (!detail::first_pointer(std::span<const buffers::Work>(kept), i,
                               [](const buffers::Work& w) { return reinterpret_cast<usize>(w.source.texture); }))
      continue;
    const resource::HostTexture* const host = kept[i].source.host;
    if (host == nullptr) continue;
    auto [there, back] = barriers::bracket(*host, barriers::kAccessCopySource);
    if (!there.empty()) moved.push_back(reinterpret_cast<usize>(host));
    to.insert(to.end(), there.begin(), there.end());
    from.insert(from.end(), back.begin(), back.end());
  }
  ID3D12CommandList* const list = record_behind([&](ID3D12GraphicsCommandList* l) {
    barriers::record_textures(l, to);
    buffers::record(l, kept);
    barriers::record_textures(l, from);
    readbacks::record(l, buffer_copies);
  });
  if (list == nullptr) {
    buffers::not_recorded(kept);
    readbacks::not_recorded(buffer_copies);
    return out;
  }
  out.list = list;
  out.frame = now;
  out.readback_backs = readbacks::recorded(std::move(buffer_copies), now);
  buffers::sent(kept, now);
  out.texture_backs = std::move(kept);
  return out;
}

void ran(std::span<buffers::Work> backs, u64 frame) {
  for (buffers::Work& w : backs) buffers::ran(*w.kept, frame);
}

}  // namespace larp::gpu::copyback
