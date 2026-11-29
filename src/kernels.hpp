#pragma once

#include "tensor.hpp"

namespace inferforge
{
  // The prepared plan guarantees compatible shapes and distinct output storage.
  void matMul(const Tensor& left, const Tensor& right, Tensor& output);
  void addBias(const Tensor& input, const Tensor& bias, Tensor& output);
  void relu(const Tensor& input, Tensor& output);
  void fusedMatMulAddRelu(const Tensor& left,
                          const Tensor& right,
                          const Tensor& bias,
                          Tensor& output);
}  // namespace inferforge
