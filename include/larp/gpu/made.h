// larp_gpu made.rs: host objects made, counted by who asked.
//
// On Microsoft's runtime a committed buffer, a heap, a command allocator or
// a command list made on its own is an allocation of the graphics kernel's,
// with paging work on the card, and NVIDIA's driver then has every queue of
// the device wait on one fence at a later submission. So what a frame makes
// is said by its maker, to be kept and used again instead.
//
// Every call site the ported modules already name (allocators, heaps,
// host_buffers, texheap) reaches this through their `made_at` hooks;
// `install()` fills them. The line is written by `log`, beside the frame line,
// in every build.
#pragma once

#include <source_location>
#include <string>
#include <string_view>

#include "larp/core/base.h"

namespace larp::gpu::made {

// One host object of kind `what`, `bytes` long, was made at `caller` (the
// caller's site by default, as Rust's `#[track_caller]`). `what` is a literal
// that lives for the run, as the Rust's `&'static str`.
void at(const char* what, u64 bytes,
        const std::source_location& caller = std::source_location::current());

// Says what was made since the last line, per frame, most made first.
void log(double frames);

// Fills allocators, heaps, host_buffers and texheap's `made_at` hooks.
void install();

namespace detail {

// The line `log` writes, taking what was counted (tests).
[[nodiscard]] std::string line(double frames);

// The last component of a source file's path, as the Rust's `short()` takes
// it (both separators).
[[nodiscard]] std::string_view file_name(std::string_view file) noexcept;

// Forgets what was counted (tests).
void reset();

}  // namespace detail

}  // namespace larp::gpu::made
