#include "include/tensor.hpp"
#include <algorithm>
#include <cstring>

#if defined(_MSC_VER)
#include <malloc.h>
#else
#include <cstdlib>
#endif

namespace inferforge {

Tensor::Tensor(std::initializer_list<int64_t> dims, DType dtype) :
    rank(dims.size()), dtype(dtype) {
    std::copy(dims.begin(),dims.end(), shape);
    calculate_strides();
    allocate_data();
}

Tensor::Tensor(const std::vector<int64_t>& dims, DType dtype) 
    : rank(dims.size()), dtype(dtype) {
    std::copy(dims.begin(), dims.end(), shape);
    calculate_strides();
    allocate_data();
}


Tensor::~Tensor() {
//     if (owns_memory && data) {
// #if defined(_MSC_VER)
//         _aligned_free(data);
// #else
//         free(data);
// #endif
//     }

    if (owns_memory && data) {
        free(data);
    }
}

Tensor::Tensor(Tensor&& other) noexcept {
    // TODO
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    // TODO
    return *this;
}

void Tensor::calculate_strides() {
    // TODO
}

void Tensor::allocate_data() {
    // TODO
}

void Tensor::reshape(std::initializer_list<int64_t> new_dims) {
    // TODO
}

Tensor Tensor::view(std::initializer_list<int64_t> new_dims, int64_t view_offset) {
    Tensor v;
    // TODO
    return v;
}

}