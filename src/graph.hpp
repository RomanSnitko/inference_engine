#pragma once

#include "tensor.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace inferforge
{
  enum class Op
  {
    MatMul,
    Add,
    Relu
  };

  struct Value
  {
    std::string name;
    Shape shape;
    std::optional<Tensor> constant;
  };

  struct Node
  {
    Op op;
    std::size_t left;
    std::size_t right;
    std::size_t output;
  };

  struct Graph
  {
    std::vector<Value> values;
    std::vector<Node> nodes;
    std::size_t input;
    std::size_t output;
  };

  const char* opName(Op op);
  Graph loadModel(const std::filesystem::path& path);
  Tensor loadTensor(const std::filesystem::path& path);
}  // namespace inferforge
