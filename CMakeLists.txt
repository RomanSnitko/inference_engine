cmake_minimum_required(VERSION 3.20)
project(InferForge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(inferforge_engine
  src/tensor.cpp
  src/graph.cpp
  src/kernels.cpp
  src/optimizer.cpp
  src/plan.cpp
  src/plan_json.cpp
)
target_include_directories(inferforge_engine PUBLIC src)

add_executable(inferforge src/main.cpp)
target_link_libraries(inferforge PRIVATE inferforge_engine)

add_executable(inferforge_bench tools/benchmark.cpp)
target_link_libraries(inferforge_bench PRIVATE inferforge_engine)
target_compile_definitions(inferforge_bench PRIVATE
  INFERFORGE_BUILD_CONFIG="$<CONFIG>"
  INFERFORGE_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
)

include(CTest)
if(BUILD_TESTING)
  add_executable(inferforge_tests tests/engine_tests.cpp)
  target_link_libraries(inferforge_tests PRIVATE inferforge_engine)
  add_test(NAME engine COMMAND inferforge_tests "${CMAKE_CURRENT_SOURCE_DIR}/examples")

  find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME optimizer_pipeline
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/pipeline_test.py"
              "$<TARGET_FILE:inferforge>" "$<TARGET_FILE:inferforge_bench>"
              "${CMAKE_CURRENT_SOURCE_DIR}" "$<CONFIG>")
    add_test(NAME web_contract
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/web_test.py"
              "$<TARGET_FILE:inferforge>" "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME mnist_offline
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/mnist_test.py"
              "$<TARGET_FILE:inferforge>" "${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME mnist_comparison
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/mnist_compare_test.py"
              "$<TARGET_FILE:inferforge>" "$<TARGET_FILE:inferforge_bench>"
              "${CMAKE_CURRENT_SOURCE_DIR}" "$<CONFIG>")
  endif()
endif()
