# The mods loader of `larp run` (apps/larp/mods.h, host_name.h: ports of the release's mods.rs and
# host_name.rs). Included after cmake/RustGpu.cmake, which says which Rust source the program is built with.
#
# - The loader's sources, in the program whatever its GPU layer, and its plain parts in the unit tests.
# - mod_hosts.inc (apps/larp/mods_hosts.cpp): the plugin hosts that load the `.asi` files beside them
#   themselves, read from the `ASI_HOSTS` line of the Rust source's own apps/larp/src/mods.rs, so that
#   each flavor leaves to a host what its release leaves. A build with no such line to read (the C++ GPU
#   layer's has no mods.rs, the AMD line's mods.rs predates the line) takes the released list's names,
#   written in `larp_mod_hosts` below (issue #300). In the unit tests too.
# - `winmm.dll` is delay-loaded, as the release's build.rs has it: a `winmm.dll` proxy beside the program
#   is then loaded by `mods::load_all`, under LARP_HOST_NAME, and not while Windows starts the process.
#   The program imports nothing of `winmm.dll` today (LNK4199 says so and is passed over); the option
#   keeps the proxy out of the process' start should an import of it ever come in with a library.

# larp_mod_hosts(<mods.rs> <out_hosts> <out_from>): the plugin hosts, each a quoted lowercase file name, and
# where they came from. The names of the `ASI_HOSTS` line of <mods.rs> when it has one, an empty line giving
# none; else (no file, or no such line) the released list's. Run in script mode by
# tests/unit/mod_hosts_test.cmake.
function(larp_mod_hosts mods_rs out_hosts out_from)
  set(hosts "\"vicehook.dll\"")
  set(from "the released list (no ASI_HOSTS line to read)")
  if(mods_rs AND EXISTS "${mods_rs}")
    file(STRINGS "${mods_rs}" line REGEX "^const ASI_HOSTS: &\\[&str\\] = &\\[.*\\];")
    if(line)
      # Lowercase file names only: anything else in the line stops the configure step.
      string(REGEX REPLACE "^const ASI_HOSTS: &\\[&str\\] = &\\[([^]]*)\\].*$" "\\1" names "${line}")
      string(REGEX MATCHALL "\"[a-z0-9_.-]+\"" hosts "${names}")
      string(REGEX REPLACE "\"[a-z0-9_.-]+\"|[, ]" "" rest "${names}")
      if(NOT rest STREQUAL "")
        message(FATAL_ERROR "cmake/Mods.cmake: the ASI_HOSTS line of ${mods_rs} is not a list of lowercase file names")
      endif()
      set(from "the Rust source's mods.rs")
    endif()
  endif()
  set(${out_hosts} "${hosts}" PARENT_SCOPE)
  set(${out_from} "${from}" PARENT_SCOPE)
endfunction()

if(TARGET larp OR TARGET larp_unit)
  set(larp_mods_rs "")
  if(LARP_RUST_GPU AND (LARP_RUST_SRC STREQUAL "release" OR LARP_RUST_SRC STREQUAL "amd"))
    set(larp_mods_rs "${LARP_RUST_RELEASE_DIR}/apps/larp/src/mods.rs")
  elseif(LARP_RUST_GPU)
    set(larp_mods_rs "${PROJECT_SOURCE_DIR}/ref/src/apps/larp/src/mods.rs")
  endif()
  if(larp_mods_rs AND EXISTS "${larp_mods_rs}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${larp_mods_rs}")
  endif()
  larp_mod_hosts("${larp_mods_rs}" larp_mod_hosts larp_mod_hosts_from)
  set(larp_mod_hosts_text "")
  foreach(host IN LISTS larp_mod_hosts)
    string(APPEND larp_mod_hosts_text "${host}sv,\n")
  endforeach()
  list(LENGTH larp_mod_hosts larp_mod_hosts_count)
  message(STATUS "mods: ${larp_mod_hosts_count} plugin host(s) from ${larp_mod_hosts_from}")
  set(larp_mods_generated "${PROJECT_BINARY_DIR}/generated/mods")
  # Written only when it changed, so a configure step alone rebuilds nothing.
  file(CONFIGURE OUTPUT "${larp_mods_generated}/mod_hosts.inc" CONTENT "${larp_mod_hosts_text}" @ONLY)
endif()

if(TARGET larp)
  target_sources(larp PRIVATE apps/larp/mods.cpp apps/larp/mods_text.cpp apps/larp/host_name.cpp
    apps/larp/mods_layer_rust.cpp apps/larp/mods_hosts.cpp)
  target_include_directories(larp PRIVATE "${larp_mods_generated}")

  target_link_options(larp PRIVATE /DELAYLOAD:winmm.dll /IGNORE:4199)
  target_link_libraries(larp PRIVATE delayimp)
endif()

if(TARGET larp_unit)
  # mods_hosts.cpp with this build's mod_hosts.inc: the tests of the hosts the program is built with.
  target_sources(larp_unit PRIVATE tests/unit/apps/mods_test.cpp tests/unit/apps/host_name_test.cpp
    apps/larp/mods.cpp apps/larp/mods_text.cpp apps/larp/host_name.cpp apps/larp/mods_hosts.cpp)
  target_include_directories(larp_unit PRIVATE "${larp_mods_generated}")
  add_test(NAME mod_hosts COMMAND ${CMAKE_COMMAND} -DLARP_SOURCE_ROOT=${PROJECT_SOURCE_DIR}
    -DWORK=${PROJECT_BINARY_DIR}/mod_hosts_test -P ${PROJECT_SOURCE_DIR}/tests/unit/mod_hosts_test.cmake)
endif()
