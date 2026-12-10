// Textures the GPU writes and the title's CPU reads (copyback.rs and
// copyback/buffers.rs, in part): the write states, the read Map's lock and
// its mode read from title memory, and, on a host device, a texture's
// readback buffer made, owed its first copy, filled by a recorded copy that
// runs on the card, owed again when not recorded and released with its
// texture; an item's block at the item's pitch, its copy and its freeing.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/core/hash.h"
#include "larp/gpu/copyback.h"

#define CHK(...) CHECK((__VA_ARGS__))

using namespace larp;
namespace cb = larp::gpu::copyback;
namespace bf = larp::gpu::copyback::buffers;

namespace {

ID3D12Device* g_device = nullptr;
int g_retired = 0;

bool host_device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  return create != nullptr &&
         SUCCEEDED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device)));
}

void hooks() {
  cb::CopybackHooks h;
  h.device = [] { return g_device; };
  h.retire = [](ID3D12Resource* r) {
    ++g_retired;
    r->Release();
  };
  h.read_title = [](usize from, std::span<u8> into) {
    std::memcpy(into.data(), reinterpret_cast<const void*>(from), into.size());
    return true;
  };
  cb::set_copyback_hooks(h);
}

ID3D12Resource* texture(u32 width, u32 height, u16 mips = 1) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = width;
  d.Height = height;
  d.DepthOrArraySize = 1;
  d.MipLevels = mips;
  d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  d.SampleDesc.Count = 1;
  ID3D12Resource* t = nullptr;
  g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                    __uuidof(ID3D12Resource), reinterpret_cast<void**>(&t));
  return t;
}

// A source held as a host copy is: by a reference of its own.
bf::Source source_of(ID3D12Resource* t) {
  t->AddRef();
  return bf::Source{std::shared_ptr<const void>(t, [](const void* p) {
                      const_cast<ID3D12Resource*>(static_cast<const ID3D12Resource*>(p))->Release();
                    }),
                    t};
}

}  // namespace

TEST(gpu_copyback_write_states_and_first_pointers) {
  CHK(cb::writes(0x4) && cb::writes(0x8) && cb::writes(0x10) && cb::writes(0x400) && cb::writes(0x1000));
  CHK(!cb::writes(0) && !cb::writes(0x40) && !cb::writes(0x800) && !cb::writes(0x80));
  const std::array<int, 3> a{7, 8, 7};
  const auto ptr = [](const int& v) { return static_cast<usize>(v); };
  CHK(cb::detail::first_pointer(std::span<const int>(a), 0, ptr));
  CHK(cb::detail::first_pointer(std::span<const int>(a), 1, ptr));
  CHK(!cb::detail::first_pointer(std::span<const int>(a), 2, ptr));
}

TEST(gpu_copyback_a_maps_lock_and_its_mode_are_read_from_title_memory) {
  hooks();
  const auto resource = reinterpret_cast<gpu::object::This>(usize{0x1234'0000});
  std::array<u8, 0x40> title_texture{};
  const usize r = reinterpret_cast<usize>(resource);
  std::memcpy(title_texture.data() + 0x20, &r, 8);
  std::array<u8, 64> lock{};
  const usize object = reinterpret_cast<usize>(title_texture.data());
  std::memcpy(lock.data() + 0x30, &object, 8);
  lock[0x3C] = 1;
  const usize out = reinterpret_cast<usize>(lock.data());
  CHK(cb::detail::lock_mode(resource, out) == std::optional<u8>(1));
  lock[0x3C] = 2;
  CHK(cb::detail::lock_mode(resource, out) == std::optional<u8>(2));
  // Another resource's lock, no texture in it, no out pointer: no mode.
  CHK(!cb::detail::lock_mode(reinterpret_cast<gpu::object::This>(usize{0x9999'0000}), out));
  CHK(!cb::detail::lock_mode(resource, 0));
  std::array<u8, 64> empty{};
  CHK(!cb::detail::lock_mode(resource, reinterpret_cast<usize>(empty.data())));
  // Maps answered with title memory: a write lock, and no lock of tex_lock's.
  const u64 write = cb::detail::map_count(cb::detail::kMapWrite);
  const u64 none = cb::detail::map_count(cb::detail::kMapNoLock);
  CHK(!cb::mapped(resource, 0, out));
  CHK(!cb::mapped(resource, 0, reinterpret_cast<usize>(empty.data())));
  CHK(cb::detail::map_count(cb::detail::kMapWrite) == write + 1);
  CHK(cb::detail::map_count(cb::detail::kMapNoLock) == none + 1);
}

TEST(gpu_copyback_a_textures_buffer_is_filled_by_the_copy_behind) {
  if (!host_device()) {
    std::puts("  (no D3D12 device: skipped)");
    return;
  }
  hooks();
  bf::detail::reset_for_test();
  constexpr u32 kWidth = 64, kHeight = 4;
  ID3D12Resource* const t = texture(kWidth, kHeight);
  REQUIRE(t != nullptr);
  constexpr usize kResource = 0x5000'0000;
  // Made with a host copy that existed before: owed a first copy. The console
  // is plain at the buffer's pitch here (256 bytes): no premise broken.
  const u64 differs = bf::ever(bf::kPitchDiffers);
  const auto made = bf::detail::make_for(kResource, bf::Case::ReadMap, source_of(t), true, std::pair{true, u64{256}});
  REQUIRE(made.has_value());
  CHK(bf::ever(bf::kPitchDiffers) == differs);
  const auto k = bf::detail::kept_for(kResource);
  REQUIRE(k != nullptr);
  CHK(k->data == *made && k->size >= 256 * kHeight && k->footprint.Footprint.RowPitch == 256);
  // Zeros until its first copy.
  std::vector<u8> zeros(256 * kHeight, 0);
  CHK(std::memcmp(reinterpret_cast<const void*>(k->data), zeros.data(), zeros.size()) == 0);
  // Asked again on another thread meanwhile: the first made stands.
  CHK(bf::detail::make_for(kResource, bf::Case::ReadMap, source_of(t), false, std::nullopt) == made);
  // The copies behind: the texture written in the runs' lists, and the first
  // copy owed, once.
  const std::vector<std::pair<usize, bf::Source>> wrote = {{kResource, source_of(t)}, {0x7777, source_of(t)}};
  const u64 firsts = bf::ever(bf::kFirstCopies);
  std::vector<bf::Work> work = bf::written(wrote);
  CHK(work.size() == 1 && work[0].kept == k && bf::ever(bf::kFirstCopies) == firsts);
  CHK(bf::written({}).empty());
  // Not recorded: owed behind the next.
  bf::not_recorded(work);
  work = bf::written({});
  CHK(work.size() == 1 && bf::ever(bf::kFirstCopies) == firsts + 1);

  // Fill the texture, then record the copy behind and run it.
  ID3D12CommandQueue* queue = nullptr;
  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  REQUIRE(SUCCEEDED(g_device->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&queue))));
  ID3D12CommandAllocator* alloc = nullptr;
  ID3D12GraphicsCommandList* list = nullptr;
  g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator),
                                   reinterpret_cast<void**>(&alloc));
  g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, __uuidof(ID3D12GraphicsCommandList),
                              reinterpret_cast<void**>(&list));
  REQUIRE(list != nullptr);
  D3D12_HEAP_PROPERTIES up{};
  up.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = 256 * kHeight;
  bd.Height = 1;
  bd.DepthOrArraySize = 1;
  bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* upload = nullptr;
  g_device->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                    __uuidof(ID3D12Resource), reinterpret_cast<void**>(&upload));
  REQUIRE(upload != nullptr);
  u8* bytes = nullptr;
  upload->Map(0, nullptr, reinterpret_cast<void**>(&bytes));
  for (usize i = 0; i < 256 * kHeight; ++i) bytes[i] = static_cast<u8>(i * 7 + 3);
  D3D12_TEXTURE_COPY_LOCATION dst{};
  dst.pResource = t;
  dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  D3D12_TEXTURE_COPY_LOCATION src{};
  src.pResource = upload;
  src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  src.PlacedFootprint = k->footprint;
  list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = t;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
  b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
  list->ResourceBarrier(1, &b);
  bf::record(list, work);
  REQUIRE(SUCCEEDED(list->Close()));
  ID3D12CommandList* lists[] = {list};
  queue->ExecuteCommandLists(1, lists);
  bf::sent(work, 5);
  CHK(k->in_air == std::vector<u64>{5});
  ID3D12Fence* fence = nullptr;
  g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&fence));
  queue->Signal(fence, 1);
  const HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  fence->SetEventOnCompletion(1, done);
  WaitForSingleObject(done, 10'000);
  CloseHandle(done);
  // The buffer holds the texture's bytes, rows at its pitch.
  CHK(std::memcmp(reinterpret_cast<const void*>(k->data), bytes, 256 * kHeight) == 0);
  const u64 ran = bf::ever(bf::kRan);
  bf::ran(*k, 5);
  CHK(k->in_air.empty() && k->ran_sent.load() == 6 && bf::ever(bf::kRan) == ran + 1);
  fence->Release();
  upload->Release();
  list->Release();
  alloc->Release();
  queue->Release();
  work.clear();

  // Released with its texture: retired once, and no longer kept.
  const int retired = g_retired;
  const u64 released = bf::ever(bf::kReleased);
  bf::forget(kResource);
  CHK(g_retired == retired + 1 && bf::ever(bf::kReleased) == released + 1 && !bf::detail::kept_for(kResource));
  bf::forget(kResource);
  CHK(g_retired == retired + 1);
  CHK(bf::written(wrote).empty());
  // A texture of more than one subresource: its first alone, said.
  ID3D12Resource* const mipped = texture(32, 32, 3);
  REQUIRE(mipped != nullptr);
  const u64 more = bf::ever(bf::kMoreParts);
  CHK(bf::detail::make_for(kResource + 1, bf::Case::RegionMap, source_of(mipped), false, std::nullopt).has_value());
  CHK(bf::ever(bf::kMoreParts) == more + 1);
  bf::detail::reset_for_test();
  mipped->Release();
  t->Release();
}

TEST(gpu_copyback_an_items_block_is_at_the_items_pitch) {
  if (!host_device()) return;
  hooks();
  bf::detail::reset_for_test();
  ID3D12Resource* const t = texture(64, 8, 2);
  REQUIRE(t != nullptr);
  // Level 1 (32 x 4): the host's pitch is 256; the item's 512 is taken.
  const auto block = bf::detail::item_block_for(0x6000, source_of(t), 1, 0, 512, 100);
  REQUIRE(block.has_value());
  // A pitch the copy cannot write: the host's, said.
  const u64 bad = bf::ever(bf::kItemPitch);
  const auto other = bf::detail::item_block_for(0x6000, source_of(t), 0, 0, 100, 0);
  REQUIRE(other.has_value());
  CHK(bf::ever(bf::kItemPitch) == bad + 1);
  static u32 seen_pitch = 0, seen_sub = 0;
  cb::CopybackHooks h;
  h.device = [] { return g_device; };
  h.retire = [](ID3D12Resource* r) {
    ++g_retired;
    r->Release();
  };
  h.copy_into_block = [](gpu::object::This, gpu::object::This, u32 sub, ID3D12Resource* buffer,
                         const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& f) {
    seen_pitch = f.Footprint.RowPitch;
    seen_sub = sub;
    return buffer != nullptr;
  };
  cb::set_copyback_hooks(h);
  const u64 copies = bf::ever(bf::kItemCopies);
  CHK(bf::item_copy(0x1, *block) && seen_pitch == 512 && seen_sub == 1 && bf::ever(bf::kItemCopies) == copies + 1);
  CHK(!bf::item_copy(0x1, 0x42));
  const int retired = g_retired;
  CHK(bf::item_free(*block) && !bf::item_free(*block) && g_retired == retired + 1);
  CHK(bf::item_free(*other));
  t->Release();
}

// ----- Readback objects -----

namespace rb = larp::gpu::copyback::readbacks;

namespace {

std::shared_ptr<rb::Readback> test_readback(std::span<const u8> buf) {
  auto r = std::make_shared<rb::Readback>(reinterpret_cast<usize>(buf.data()), buf.size());
  r->hash = blake3_256(buf);
  return r;
}

}  // namespace

TEST(gpu_copyback_seqlock_detects_cpu_write_and_rejects_mid_check_landing) {
  std::vector<u8> buf(4096, 0x11);
  const auto r = test_readback(buf);
  const auto hash_of = [](std::span<const u8> b) { return std::optional<std::array<u8, 32>>(blake3_256(b)); };
  const auto initial = blake3_256(buf);
  CHK(r->compare_seqlocked([&] { return hash_of(buf); }) == rb::Compared{rb::Compared::Equal, initial, 0, false});
  // While a landing is under way (odd seq): not judged.
  r->begin_land();
  CHK(r->compare_seqlocked([&] { return hash_of(buf); }).kind == rb::Compared::NotJudged);
  std::ranges::fill(buf, 0x22);
  const auto h22 = blake3_256(buf);
  r->finish_land(h22);
  CHK(r->compare_seqlocked([&] { return hash_of(buf); }) == rb::Compared{rb::Compared::Equal, h22, 2, false});
  // A landing completing between the sample and the hash's lock: not judged,
  // not a false CPU write.
  std::vector<u8> next(4096, 0x33);
  const auto h33 = blake3_256(next);
  CHK(r->compare_seqlocked([&] {
         const auto sampled = hash_of(buf);
         r->begin_land();
         r->finish_land(h33);
         return sampled;
       }).kind == rb::Compared::NotJudged);
  // A real CPU write after the landing: different.
  next[0] ^= 0xFF;
  const auto cpu = blake3_256(next);
  CHK(r->compare_seqlocked([&] { return std::optional(cpu); }) == rb::Compared{rb::Compared::Different, cpu, 4, true});
}

TEST(gpu_copyback_seqlock_concurrent_land_and_upload_never_produce_false_different) {
  constexpr usize kLen = 256;
  std::vector<std::atomic<u8>> storage(kLen);
  const std::vector<u8> init(kLen, 0);
  const auto r = test_readback(init);
  std::atomic<bool> done{false};
  std::atomic<usize> equal{0}, not_judged{0}, false_diff{0};
  std::vector<std::thread> readers;
  for (int i = 0; i < 2; ++i)
    readers.emplace_back([&] {
      std::array<u8, kLen> local{};
      while (!done.load(std::memory_order_acquire)) {
        const auto outcome = r->compare_seqlocked([&] {
          for (usize k = 0; k < kLen; ++k) local[k] = storage[k].load(std::memory_order_relaxed);
          return std::optional(blake3_256(local));
        });
        if (outcome.kind == rb::Compared::Equal) ++equal;
        else if (outcome.kind == rb::Compared::NotJudged) ++not_judged;
        else ++false_diff;
      }
    });
  std::array<u8, kLen> scratch{};
  for (u32 step = 1; step <= 20'000; ++step) {
    const u8 byte = static_cast<u8>(step & 0xFF);
    scratch.fill(byte);
    const auto hash = blake3_256(scratch);
    r->begin_land();
    for (auto& d : storage) d.store(byte, std::memory_order_relaxed);
    r->finish_land(hash);
    if (step % 16 == 0) r->finish_upload(hash);
  }
  // Give the readers a judged look at the final, settled state too.
  const auto settled = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
  while (equal.load() == 0 && std::chrono::steady_clock::now() < settled) std::this_thread::yield();
  done.store(true, std::memory_order_release);
  for (auto& t : readers) t.join();
  CHK(false_diff.load() == 0);
  CHK(equal.load() > 0);
}

TEST(gpu_copyback_readback_writes_stay_sorted_and_joined) {
  rb::Writes w;
  w.insert(10, 20);
  w.insert(40, 50);
  w.insert(25, 30);
  CHK(w.ranges == std::vector<gpu::shadow::Range>{{10, 20}, {25, 30}, {40, 50}});
  // Touching joins; overlapping across several joins them all.
  w.insert(20, 25);
  CHK(w.ranges == std::vector<gpu::shadow::Range>{{10, 30}, {40, 50}});
  w.insert(5, 45);
  CHK(w.ranges == std::vector<gpu::shadow::Range>{{5, 50}});
  w.insert(60, 61);
  w.insert(0, 1);
  CHK(w.ranges == std::vector<gpu::shadow::Range>{{0, 1}, {5, 50}, {60, 61}});
}

TEST(gpu_copyback_a_readback_objects_writes_land_behind_their_submission) {
  if (!host_device()) return;
  hooks();
  rb::detail::reset_for_test();
  constexpr usize kSize = 4096;
  // The title's memory of the object, and an object over part of it first.
  std::vector<u8> title(kSize, 0x11);
  const usize start = reinterpret_cast<usize>(title.data());
  rb::created(start + 64, 64, false);
  const u64 over = rb::ever(rb::kOver);
  rb::created(start, kSize, true);
  CHK(rb::ever(rb::kOver) == over + 1 && rb::at(start + 64) == nullptr);
  const auto object = rb::of(start, kSize);
  REQUIRE(object != nullptr);
  CHK(rb::of(start, 8) == nullptr && object->hash == blake3_256(title));

  // Its copy: a card buffer holding what shaders wrote (0x42 everywhere).
  D3D12_HEAP_PROPERTIES up{};
  up.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = kSize;
  bd.Height = 1;
  bd.DepthOrArraySize = 1;
  bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* card = nullptr;
  g_device->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                    __uuidof(ID3D12Resource), reinterpret_cast<void**>(&card));
  REQUIRE(card != nullptr);
  u8* bytes = nullptr;
  card->Map(0, nullptr, reinterpret_cast<void**>(&bytes));
  std::memset(bytes, 0x42, kSize);
  auto copy = std::make_shared<gpu::shadow::Shadow>();
  copy->readback = true;
  copy->readback_object = object;
  copy->buffer = gpu::shadow::HostRef(card, [](void* p) { static_cast<ID3D12Resource*>(p)->Release(); });

  // A list wrote [16, 32) and [100, 200) of it, and something past its end.
  rb::Writes w{copy, {}};
  w.insert(start + 16, start + 32);
  w.insert(start + 100, start + 200);
  w.insert(start + kSize - 8, start + kSize + 64);
  const std::vector<rb::Writes> writes = {w};

  ID3D12CommandQueue* queue = nullptr;
  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  REQUIRE(SUCCEEDED(g_device->CreateCommandQueue(&qd, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&queue))));
  ID3D12CommandAllocator* alloc = nullptr;
  ID3D12GraphicsCommandList* list = nullptr;
  g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator),
                                   reinterpret_cast<void**>(&alloc));
  g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, __uuidof(ID3D12GraphicsCommandList),
                              reinterpret_cast<void**>(&list));
  REQUIRE(list != nullptr);
  // Nothing to copy: no list behind.
  std::vector<usize> moved;
  int recordings = 0;
  const auto record_behind = [&](const std::function<void(ID3D12GraphicsCommandList*)>& fill) -> ID3D12CommandList* {
    ++recordings;
    fill(list);
    list->Close();
    return list;
  };
  CHK(cb::behind({}, {}, 1, moved, record_behind).list == nullptr && recordings == 0);
  const u64 copies = rb::ever(rb::kCopies);
  gpu::copyback::Behind b = cb::behind({}, writes, 1, moved, record_behind);
  REQUIRE(b.list != nullptr);
  CHK(recordings == 1 && b.readback_backs.size() == 1 && b.texture_backs.empty() && moved.empty());
  CHK(rb::ever(rb::kCopies) == copies + 1 && b.readback_backs[0].copy.bytes() == 16 + 100 + 8);
  CHK(object->in_air.size() == 1 && object->sent.load() == 1);
  ID3D12CommandList* lists[] = {b.list};
  queue->ExecuteCommandLists(1, lists);
  ID3D12Fence* fence = nullptr;
  g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&fence));
  queue->Signal(fence, 1);
  const HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  fence->SetEventOnCompletion(1, done);
  WaitForSingleObject(done, 10'000);
  CloseHandle(done);

  // A read lock before the landing: a copy in the air, none landed.
  const u64 nothing = rb::ever(rb::kReadNothing);
  rb::locked(*object, true);
  CHK(rb::ever(rb::kReadNothing) == nothing + 1);
  // Landed: the ranges written, the rest as it was; the hash noted.
  const u64 landed = rb::ever(rb::kLanded);
  rb::land(std::move(b.readback_backs));
  CHK(rb::ever(rb::kLanded) == landed + 1 && object->in_air.empty() && object->landed_sent.load() != 0);
  bool right = true;
  for (usize i = 0; i < kSize; ++i) {
    const bool written = (i >= 16 && i < 32) || (i >= 100 && i < 200) || i >= kSize - 8;
    right = right && title[i] == (written ? 0x42 : 0x11);
  }
  CHK(right && object->hash == blake3_256(title) && object->seq.load() == 2);
  const u64 current = rb::ever(rb::kReadCurrent);
  rb::locked(*object, true);
  CHK(rb::ever(rb::kReadCurrent) == current + 1);
  // A close with title memory as the layer left it: unchanged; after a CPU
  // write: found (and no copy took it, with no hook).
  const u64 unchanged = rb::ever(rb::kCloseUnchanged);
  rb::closing(*object);
  CHK(rb::ever(rb::kCloseUnchanged) == unchanged + 1);
  title[3] = 0x99;
  const u64 cpu = rb::ever(rb::kCpuWrites), no_copy = rb::ever(rb::kCpuWritesNoCopy);
  rb::closing(*object);
  CHK(rb::ever(rb::kCpuWrites) == cpu + 1 && rb::ever(rb::kCpuWritesNoCopy) == no_copy + 1);
  // Sent up whole: equal again.
  rb::sent_up(*object, title);
  rb::closing(*object);
  CHK(rb::ever(rb::kCloseUnchanged) == unchanged + 2);

  // Released: a copy of it in flight lands nowhere.
  list->Reset(alloc, nullptr);
  b = cb::behind({}, writes, 2, moved, record_behind);
  REQUIRE(b.list != nullptr);
  CHK(rb::released(start) && !rb::released(start) && rb::at(start) == nullptr);
  CHK(cb::behind({}, writes, 3, moved, record_behind).list == nullptr);
  const u64 gone = rb::ever(rb::kGone);
  title[20] = 0x77;
  rb::land(std::move(b.readback_backs));
  CHK(rb::ever(rb::kGone) == gone + 1 && title[20] == 0x77);

  fence->Release();
  list->Release();
  alloc->Release();
  queue->Release();
  copy.reset();
  rb::detail::reset_for_test();
}
