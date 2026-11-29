#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace inferforge
{
  struct Shape
  {
    std::size_t rows;
    std::size_t cols;

    bool operator==(const Shape&) const = default;
    std::size_t elements() const;
  };

  class Tensor
  {
   public:
    explicit Tensor(Shape shape);
    Tensor(Shape shape, std::vector<float> values);

    Shape shape() const;
    std::span<float> values();
    std::span<const float> values() const;

   private:
    Shape shape_;
    std::vector<float> values_;
  };

  bool nearlyEqual(const Tensor& left, const Tensor& right);
}  // namespace inferforge
