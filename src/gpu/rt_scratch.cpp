// larp-gpu rt.rs: a build's scratch and a top level's instance array (see
// rt_scratch.h).
#include "larp/gpu/rt_scratch.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/rt_map.h"

namespace larp::gpu::rt {
namespace {

constexpr std::string_view kModule = "larp_gpu::rt";

ScratchHooks g_hooks;
std::atomic<u64> g_none{0}, g_not_owned{0}, g_unaligned{0};

}  // namespace

void set_scratch_hooks(const ScratchHooks& hooks) noexcept { g_hooks = hooks; }

std::optional<Scratch> title_scratch(u64 dest, u64 at, std::span<const u64> all) {
  const auto refuse = [&](std::atomic<u64>& why) -> std::optional<Scratch> {
    why.fetch_add(1, std::memory_order_relaxed);
    (void)gone(dest);
    return std::nullopt;
  };
  if (at == 0) return refuse(g_none);
  auto copy = g_hooks.find != nullptr ? g_hooks.find(at) : std::nullopt;
  if (!copy || !copy->owned) {
    static std::once_flag said;
    std::call_once(said, [&] {
      log_text(Level::Warn, kModule,
               std::format("host ray tracing: a build's scratch is not in memory the card owns; refused at={:#x}", at));
    });
    return refuse(g_not_owned);
  }
  u64 range = copy->left;
  u64 next = ~u64{0};
  for (const u64 s : all)
    if (s > at) next = std::min(next, s);
  if (next != ~u64{0}) range = std::min(next - at, copy->left);
  // D3D12 wants a build's scratch on 256 bytes; the title's are, so the
  // host's are when the copy begins where the title's buffer does.
  if (copy->gpu % 256 != 0) return refuse(g_unaligned);
  return Scratch{copy->gpu, range, std::move(copy->copy)};
}

std::optional<std::pair<std::shared_ptr<void>, u32>> instance_array(u64 dest, u32 count) {
  const u64 len = u64{count} * 4;
  if (auto r = array_with_offset(dest, len)) return r;
  // (the title's arena entries take a lock of its own: with none of ours held)
  const u64 given = g_hooks.given != nullptr ? g_hooks.given(dest) : 0;
  const u32 most = g_hooks.most_asked != nullptr ? g_hooks.most_asked(given) : 0;
  const u64 want = u64{std::max(most, count)} * 4;
  auto made = g_hooks.allocate != nullptr ? g_hooks.allocate(want) : std::nullopt;
  if (!made) {
    (void)gone(dest);
    return std::nullopt;
  }
  array_put(dest, made->first, (std::max<u64>(want, 16) + 15) / 16 * 16, made->second);
  return made;
}

ScratchCounts scratch_counts() { return {g_none.load(), g_not_owned.load(), g_unaligned.load()}; }

void detail::reset_scratch_for_test() {
  g_none = 0;
  g_not_owned = 0;
  g_unaligned = 0;
  g_hooks = {};
}

}  // namespace larp::gpu::rt
