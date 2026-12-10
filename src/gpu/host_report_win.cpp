// host.rs's report lines on Windows (gpu/host_report.h): the process's memory counters, VKD3D_CONFIG as the
// Rust's std::env::var reads it, the pipelines' removal note and the card's clock's threads.
#include <windows.h>

#include <d3d12.h>
#include <psapi.h>

#include <string>

#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/pipeline.h"

namespace larp::gpu::host {

namespace detail {

std::string pipeline_removal_note() { return pipeline::removal_note(); }

// std::env::var: nullopt when unset or not valid Unicode.
std::optional<std::string> vkd3d_config_env() {
  const wchar_t* const name = L"VKD3D_CONFIG";
  const DWORD size = GetEnvironmentVariableW(name, nullptr, 0);
  if (size == 0) return std::nullopt;
  std::wstring wide(size, L'\0');
  const DWORD got = GetEnvironmentVariableW(name, wide.data(), size);
  if (got >= size) return std::nullopt;
  wide.resize(got);
  if (wide.empty()) return std::string();
  const int bytes = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), static_cast<int>(wide.size()),
                                        nullptr, 0, nullptr, nullptr);
  if (bytes <= 0) return std::nullopt;
  std::string out(static_cast<usize>(bytes), '\0');
  WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide.data(), static_cast<int>(wide.size()), out.data(), bytes,
                      nullptr, nullptr);
  return out;
}

}  // namespace detail

namespace {

// PROCESS_MEMORY_COUNTERS_EX2: cb, the page faults, six sizes (the working set's and the quotas'),
// PagefileUsage, its peak and PrivateUsage, PrivateWorkingSetSize, SharedCommitUsage.
struct Counters {
  DWORD cb;
  DWORD page_faults;
  SIZE_T before[6];
  SIZE_T pagefile;
  SIZE_T between[2];
  SIZE_T private_working_set;
  ULONG64 shared_commit;
};

// stall::doing(Doing::Idle, 0) for as long as it lives.
struct Idle {
  Idle() {
    if (auto f = report_hooks().stall_idle) f(true);
  }
  ~Idle() {
    if (auto f = report_hooks().stall_idle) f(false);
  }
  Idle(const Idle&) = delete;
  Idle& operator=(const Idle&) = delete;
};

u64 clock_now() { return report_hooks().now ? report_hooks().now() : now_us(); }

}  // namespace

u64 private_bytes() {
  PROCESS_MEMORY_COUNTERS c{};
  c.cb = sizeof(c);
  K32GetProcessMemoryInfo(GetCurrentProcess(), &c, c.cb);
  return static_cast<u64>(c.PagefileUsage);
}

u64 private_resident() {
  Counters c{};
  c.cb = sizeof(Counters);
  // The structure begins as the short form does and `cb` says its whole size, which is what the call may fill.
  const bool filled =
      K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c), c.cb) != 0;
  if (const std::optional<u64> resident = private_resident_from(filled, static_cast<u64>(c.private_working_set))) {
    return *resident;
  }
  // The short form, which every system fills.
  c = Counters{};
  c.cb = sizeof(PROCESS_MEMORY_COUNTERS);
  K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c), c.cb);
  return static_cast<u64>(c.pagefile);
}

void card_clock_watch(CardClock& clock, usize queue) {
  const HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  if (event == nullptr) {
    if (auto log = report_hooks().log) {
      log(Level::Warn, "card's clock: no event to wait on; its idle times stay 0");
    } else {
      log_text(Level::Warn, "larp_gpu::host", "card's clock: no event to wait on; its idle times stay 0");
    }
    return;
  }
  report_counters().card_clock_watched[queue].store(true, std::memory_order_relaxed);
  u64 seen = 0;
  for (;;) {
    u64 target = 0;
    {
      std::unique_lock lock(clock.lock);
      const Idle noted;
      clock.sent[queue].wait(lock, [&] { return clock.state.sent[queue] != seen; });
      target = clock.state.sent[queue];
    }
    if (SUCCEEDED(clock.fences[queue]->SetEventOnCompletion(target, event))) WaitForSingleObject(event, INFINITE);
    seen = target;
    const std::scoped_lock lock(clock.lock);
    card_clock_reached(clock.state, queue, target, clock_now());
  }
}

void card_clock_held(CardClock& clock, usize queue) {
  const HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  if (event == nullptr) return;
  const auto reached = [&](ID3D12Fence* fence, u64 value) {
    if (fence->GetCompletedValue() < value && SUCCEEDED(fence->SetEventOnCompletion(value, event))) {
      WaitForSingleObject(event, INFINITE);
    }
  };
  const usize other = 1 - queue;
  for (;;) {
    std::pair<u64, u64> wait;
    {
      std::unique_lock lock(clock.lock);
      const Idle noted;
      clock.waits[queue].wait(lock, [&] { return !clock.state.waits[queue].empty(); });
      wait = clock.state.waits[queue].front();
      clock.state.waits[queue].pop_front();
    }
    const auto [before, value] = wait;
    reached(clock.fences[queue], before);
    if (clock.host[other]->GetCompletedValue() >= value) continue;
    {
      const std::scoped_lock lock(clock.lock);
      card_clock_held_from(clock.state, queue, clock_now());
    }
    reached(clock.host[other], value);
    const std::scoped_lock lock(clock.lock);
    card_clock_held_until(clock.state, queue, clock_now());
  }
}

}  // namespace larp::gpu::host
