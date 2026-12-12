# cmake/Mods.cmake `larp_mod_hosts`: the plugin hosts of a mods.rs with an `ASI_HOSTS` line, with an empty one,
# without one and without the file (the AMD line's and the C++ GPU layer's builds, issue #300), and the line
# that stops the configure step. cmake -DLARP_SOURCE_ROOT=<tree> -DWORK=<scratch folder> -P mod_hosts_test.cmake
include("${LARP_SOURCE_ROOT}/cmake/Mods.cmake")

if(DEFINED BAD)
  # Run by the last case below, in a process of its own: the configure step stops here.
  larp_mod_hosts("${BAD}" hosts from)
  return()
endif()

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
set(failures 0)

# check(<name> <mods.rs text, or NONE for no file> <expected hosts>)
function(check name text expected)
  set(rs "${WORK}/${name}.rs")
  if(NOT text STREQUAL "NONE")
    file(WRITE "${rs}" "// apps/larp/src/mods.rs\n${text}\nfn main() {}\n")
  endif()
  larp_mod_hosts("${rs}" hosts from)
  if(hosts STREQUAL expected)
    message(STATUS "mod_hosts ${name}: ok (${from})")
  else()
    message(SEND_ERROR "mod_hosts ${name}: [${hosts}] from ${from}, wanted [${expected}]")
  endif()
endfunction()

check(listed "const ASI_HOSTS: &[&str] = &[\"vicehook.dll\"];" "\"vicehook.dll\"")
check(two "const ASI_HOSTS: &[&str] = &[\"one.dll\", \"two_2.dll\"];" "\"one.dll\";\"two_2.dll\"")
check(empty "const ASI_HOSTS: &[&str] = &[];" "")
check(no_line "const OTHER: &[&str] = &[\"one.dll\"];" "\"vicehook.dll\"")
check(no_file NONE "\"vicehook.dll\"")
larp_mod_hosts("" hosts from)
if(NOT hosts STREQUAL "\"vicehook.dll\"")
  message(SEND_ERROR "mod_hosts no mods.rs: [${hosts}] from ${from}, wanted [\"vicehook.dll\"]")
endif()

file(WRITE "${WORK}/bad.rs" "const ASI_HOSTS: &[&str] = &[\"Bad Name.dll\"];\n")
execute_process(COMMAND "${CMAKE_COMMAND}" -DLARP_SOURCE_ROOT=${LARP_SOURCE_ROOT} -DBAD=${WORK}/bad.rs
  -P "${CMAKE_CURRENT_LIST_FILE}" RESULT_VARIABLE rc OUTPUT_QUIET ERROR_VARIABLE err)
string(REGEX REPLACE "[ \t\r\n]+" " " err "${err}")  # CMake wraps its messages
if(rc EQUAL 0 OR NOT err MATCHES "not a list of lowercase file names")
  message(SEND_ERROR "mod_hosts bad: exited ${rc}, wanted the configure step stopped: ${err}")
endif()
