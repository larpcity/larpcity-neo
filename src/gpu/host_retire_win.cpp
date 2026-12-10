// The reaper's priority (host.rs's reaper_tx): below the title's threads.
#include <windows.h>

namespace larp::gpu::host::detail {

void reaper_below_normal() noexcept { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL); }

}  // namespace larp::gpu::host::detail
