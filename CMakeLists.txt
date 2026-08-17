cmake_minimum_required(VERSION 3.18)
project(InferForge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# for compile_commands.json
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/sanitizers.cmake)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
)
FetchContent_MakeAvailable(googletest)

add_subdirectory(src/tensor)

add_executable(inferforge_bin src/main.cpp)
target_link_libraries(inferforge_bin PRIVATE tensor_lib)