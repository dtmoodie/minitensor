cmake_minimum_required(VERSION 3.10)

project(minitensor)


option(BUILD_TESTS ON "Build tests")

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT TARGET ct)
    find_package(ct QUIET)
endif()

file(GLOB_RECURSE hdr "include/*.hpp")
add_library(minitensor
  INTERFACE
  ${hdr}
)

target_include_directories(minitensor
  INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>
)

target_link_libraries(minitensor
    INTERFACE
        ct
)


export(TARGETS minitensor
    FILE minitensor-targets.cmake
)

install(TARGETS minitensor
      EXPORT minitensor
      DESTINATION lib
) # ignored

install(EXPORT minitensor FILE minitensor-config.cmake
    DESTINATION share/minitensor
)
install(DIRECTORY include/minitensor DESTINATION include)

if(BUILD_TESTS)
  set(CMAKE_CXX_STANDARD 11)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(MINITENSOR_OWN_GTEST OFF)
  if(NOT TARGET gtest)
    ADD_SUBDIRECTORY (googletest)
    set(MINITENSOR_OWN_GTEST ON)
  endif()
  enable_testing()
  set(GTEST_INCLUDE googletest/googletest/include)

  file(GLOB_RECURSE test_src "tests/*.cpp")

  add_executable(test_minitensor ${test_src})
  target_link_libraries(test_minitensor minitensor gtest gtest_main)
  if(MINITENSOR_OWN_GTEST)
    # Only use the vendored gtest headers when we built them ourselves. When the
    # gtest target comes from elsewhere (e.g. ct's googletest in a combined
    # build) the headers must match that target's library -- mixing versions is
    # an ABI mismatch (gtest 1.11 headers vs a 1.17 lib fail to link).
    target_include_directories(test_minitensor SYSTEM PRIVATE ${GTEST_INCLUDE})
  endif()
endif(BUILD_TESTS)



