cmake_minimum_required(VERSION 3.20)
project(teleop_sim CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Sanitizers: -DSANITIZE=address,undefined or -DSANITIZE=thread (one build folder each).
set(SANITIZE "" CACHE STRING "Value passed to -fsanitize=")

find_package(Threads REQUIRED)

# Header-only library: carries the include path and flags to both executables.
add_library(teleop INTERFACE)
target_include_directories(teleop INTERFACE include)
target_compile_options(teleop INTERFACE -Wall -Wextra -Wshadow)
target_link_libraries(teleop INTERFACE Threads::Threads)
if(SANITIZE)
  target_compile_options(teleop INTERFACE
    -fsanitize=${SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_link_options(teleop INTERFACE -fsanitize=${SANITIZE})
endif()

add_executable(teleop_sim src/main.cpp)
target_link_libraries(teleop_sim PRIVATE teleop)

enable_testing()
add_executable(teleop_tests tests/test_main.cpp)
target_link_libraries(teleop_tests PRIVATE teleop)
add_test(NAME teleop_tests COMMAND teleop_tests)
