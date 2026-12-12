// The plugin hosts of the Rust source this program is built with (mods.h, `release_hosts`): the names
// cmake/Mods.cmake read from that source's apps/larp/src/mods.rs into mod_hosts.inc, each as a
// `std::string_view` and a comma. The released list's for a source without such a list (the AMD line's, or
// none: the C++ GPU layer).
#include <string_view>

#include "mods.h"

namespace larp::app::mods {

namespace {

using namespace std::string_view_literals;

// The first entry only keeps the array from being empty.
constexpr std::string_view kHosts[] = {
    ""sv,
#include "mod_hosts.inc"
};

}  // namespace

std::span<const std::string_view> release_hosts() noexcept { return std::span<const std::string_view>(kHosts).subspan(1); }

}  // namespace larp::app::mods
