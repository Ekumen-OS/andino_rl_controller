# Copyright 2026 Ekumen Inc.
# SPDX-License-Identifier: BSD-3-Clause

# Checks that every source file starts with the copyright line followed by the SPDX identifier.
# Usage: cmake -DROOT=<package dir> -P check_spdx_header.cmake

cmake_minimum_required(VERSION 3.16)

file(GLOB_RECURSE files RELATIVE "${ROOT}"
  "${ROOT}/CMakeLists.txt"
  "${ROOT}/*.cmake"
  "${ROOT}/include/*.hpp"
  "${ROOT}/src/*.cpp"
  "${ROOT}/test/*.cpp"
  "${ROOT}/test/*.hpp")

set(failed "")
foreach(f IN LISTS files)
  file(STRINGS "${ROOT}/${f}" head LIMIT_COUNT 2)
  list(LENGTH head n)
  set(ok FALSE)
  if(n EQUAL 2)
    list(GET head 0 l0)
    list(GET head 1 l1)
    if(l0 MATCHES "^(//|#) Copyright [0-9]+ Ekumen Inc\\.$"
        AND l1 MATCHES "^(//|#) SPDX-License-Identifier: BSD-3-Clause$")
      set(ok TRUE)
    endif()
  endif()
  if(NOT ok)
    list(APPEND failed "${f}")
  endif()
endforeach()

list(LENGTH files checked)
if(failed)
  message(FATAL_ERROR "Missing copyright/SPDX header in: ${failed}")
endif()
message(STATUS "SPDX header present in ${checked} files")
