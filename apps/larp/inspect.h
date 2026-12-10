// `larp inspect <FILE> [--imports] [--exports]` (port of apps/larp inspect.rs
// `run` at 06c7b857): one PE image's identity, headers, sections, imports,
// TLS callbacks and exports, in the Rust's text. The file is read through a
// read-only mapping and nothing of it is run. `lib-exports`, the other
// command of inspect.rs, is not ported.
#pragma once

#include <span>
#include <string>
#include <string_view>

#include "cli.h"
#include "larp/core/base.h"
#include "larp/pe/image.h"

namespace larp::app::inspect {

// What the command prints for a parsed image: `file` is the image's bytes
// (for its BLAKE3) and `shown` the path as it was given.
[[nodiscard]] std::string summary(const pe::ImageInfo& info, std::span<const u8> file, std::string_view shown,
                                  bool list_imports, bool list_exports);

// The command. The process's exit code: 1 for a file that cannot be read or
// is no PE32+ image, said on stderr as the Rust says it.
int run(const InspectArgs& args);

}  // namespace larp::app::inspect
