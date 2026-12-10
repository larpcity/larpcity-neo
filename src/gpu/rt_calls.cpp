// larp-gpu rt.rs: the jobs of the title's build and rehydrate calls (see
// rt_calls.h).
#include "larp/gpu/rt_calls.h"

#include <algorithm>
#include <atomic>

namespace larp::gpu::rt {
namespace {

constexpr u32 kPerformUpdate = 0x20;

std::atomic<u64> g_builds{0}, g_rehydrates{0}, g_over{0};

std::optional<u64> read_u64(const ReadTitle& read, u64 at) {
  u64 v = 0;
  if (at == 0 || !read(at, &v, sizeof v)) return std::nullopt;
  return v;
}

}  // namespace

std::vector<CallJob> build_call(const BuildCall& call, u32 count, u64 descs, std::vector<CopyUse>& copies) {
  ++g_builds;
  const u64 n = std::min(count, kMostDescs);
  // Every description's scratch address: each build's range ends where the
  // next of the call begins.
  std::vector<u64> scratches(n);
  for (u64 i = 0; i < n; ++i) scratches[i] = read_u64(call.read, descs + i * kBuildDesc + 0x28).value_or(0);
  std::vector<CallJob> jobs;
  for (u64 i = 0; i < n; ++i) {
    const u64 d = descs + i * kBuildDesc;
    const auto dest = read_u64(call.read, d);
    if (!dest || *dest == 0) continue;
    auto posts = post_asks(call.read, d);
    auto j = job(call.read, *dest, d + 8, copies);
    if (!j) continue;
    j->posts = std::move(posts);
    size_job(call.info, call.stand_in, *j);
    // An update writes where its source stands and needs its bytes; one with
    // no structure to update is made a full build and needs a full build's.
    const std::optional<u64> standing =
        (j->flags & kPerformUpdate) != 0 && call.standing ? call.standing(*dest, j->top) : std::nullopt;
    const auto [need, what] = build_need(*j, standing);
    auto placement = call.placed ? call.placed(*dest, need, what) : std::nullopt;
    if (!placement) continue;
    auto scratch = call.title_scratch ? call.title_scratch(*dest, scratches[i], scratches) : std::nullopt;
    if (!scratch) continue;
    jobs.push_back(CallJob{std::move(*j), std::move(*placement), need, *scratch});
  }
  return jobs;
}

std::vector<Job> rehydrate_call(const RehydrateCall& call, u32 count, u64 descs, std::vector<CopyUse>& copies) {
  ++g_rehydrates;
  const u64 n = std::min(count, kMostDescs);
  std::vector<std::pair<u64, u64>> dests;  // (description, destination)
  for (u64 i = 0; i < n; ++i) {
    const u64 d = descs + i * kRehydrateDesc;
    if (const auto dest = read_u64(call.read, d); dest && *dest != 0) dests.emplace_back(d, *dest);
  }
  // A rehydrate where a structure stands: the title rehydrates a blob again
  // while its resource is loaded (or names one whose memory was not seen
  // taken back).
  if (call.stands) g_over += std::ranges::count_if(dests, [&](const auto& e) { return call.stands(e.second); });
  std::vector<Job> jobs;
  for (const auto& [d, dest] : dests) {
    auto j = job(call.read, dest, d + 8, copies);
    if (!j) continue;
    j->flags &= ~kPerformUpdate;
    size_job(call.info, call.stand_in, *j);
    jobs.push_back(std::move(*j));
  }
  return jobs;
}

CallCounts call_counts() { return {g_builds.load(), g_rehydrates.load(), g_over.load()}; }

void detail::reset_calls_for_test() {
  g_builds = 0;
  g_rehydrates = 0;
  g_over = 0;
}

}  // namespace larp::gpu::rt
