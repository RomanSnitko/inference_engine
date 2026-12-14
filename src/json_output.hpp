#pragma once

#include "tensor.hpp"

#include <iosfwd>
#include <string_view>

namespace inferforge
{
  void writeJsonString(std::ostream& output, std::string_view value);
  void writeShapeJson(std::ostream& output, Shape shape);
  void writeTensorJson(std::ostream& output, const Tensor& tensor);
}  // namespace inferforge
