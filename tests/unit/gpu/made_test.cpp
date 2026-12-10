// larp_gpu made.rs: host objects counted by their site, and the line they
// make (made.h).
#include <format>
#include <source_location>
#include <string>
#include <string_view>

#include "check.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/heaps.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/made.h"
#include "larp/gpu/texheap.h"

using namespace larp;
namespace made = larp::gpu::made;

TEST(gpu_made_counts_by_site_and_resets_each_line) {
  made::detail::reset();
  const auto card = std::source_location::current();
  made::at("card buffer", 100, card);
  made::at("card buffer", 300, card);
  const auto heap = std::source_location::current();
  made::at("heap of placed buffers", 1u << 20, heap);

  const std::string line = made::detail::line(2.0);
  CHECK(line.starts_with("host objects made a frame: 1.5 (0.52 MB) at 2 places: card buffer at "));
  CHECK(line.find(std::format("at made_test.cpp:{} 1.00 (0 KiB each)", card.line())) != std::string::npos);
  CHECK(line.find(std::format("heap of placed buffers at made_test.cpp:{} 0.50 (1024 KiB each)", heap.line())) !=
        std::string::npos);
  CHECK(line.find("buffers placed in heaps of ours since the start:") != std::string::npos);

  // The line takes what was counted: the next one is empty.
  const std::string again = made::detail::line(1.0);
  CHECK(again.starts_with("host objects made a frame: 0.0 (0.00 MB) at 0 places: ; buffers placed"));
}

TEST(gpu_made_takes_the_caller_by_default) {
  made::detail::reset();
  const auto here = std::source_location::current();
  made::at("card buffer", 10);
  const std::string line = made::detail::line(1.0);
  CHECK(line.find(std::format("at made_test.cpp:{} 1.00", here.line() + 1)) != std::string::npos);
}

TEST(gpu_made_install_fills_every_made_at_hook) {
  made::install();
  CHECK(gpu::allocators::allocators_hooks().made_at != nullptr);
  CHECK(gpu::heaps::heaps_hooks().made_at != nullptr);
  CHECK(gpu::host::buffer_calls().made_at != nullptr);
  CHECK(gpu::texheap::texheap_hooks().made_at != nullptr);

  made::detail::reset();
  const auto here = std::source_location::current();
  gpu::heaps::heaps_hooks().made_at("heap of placed buffers", 2u << 20, here);
  const std::string line = made::detail::line(1.0);
  CHECK(line.starts_with("host objects made a frame: 1.0 (2.10 MB) at 1 places: heap of placed buffers at "));
  CHECK(line.find("1.00 (2048 KiB each)") != std::string::npos);
}

TEST(gpu_made_file_name_is_the_last_component) {
  CHECK(made::detail::file_name("C:\\verify\\larpcity-neo\\src\\gpu\\made.cpp") == "made.cpp");
  CHECK(made::detail::file_name("crates/larp-gpu/src/made.rs") == "made.rs");
  CHECK(made::detail::file_name("made.cpp") == "made.cpp");
  CHECK(made::detail::file_name("") == "");
}
