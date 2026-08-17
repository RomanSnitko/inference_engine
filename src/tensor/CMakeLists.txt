add_library(tensor_lib STATIC
    tensor.cpp
)

target_include_directories(tensor_lib PUBLIC include)

add_sanitizers(tensor_lib)