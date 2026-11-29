#include "tensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace inferforge
{
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

  std::size_t Shape::elements() const
  {
    if(rows == 0 || cols == 0)
    {
      throw std::runtime_error("tensor dimensions must be positive");
    }

    if(cols > std::vector<float>{}.max_size() / rows)
    {
      throw std::runtime_error("tensor size overflow");
    }

    return rows * cols;
  }

  Tensor::Tensor(Shape shape) : shape_{shape}, values_{std::vector<float>(shape.elements())}
  {
  }

  Tensor::Tensor(Shape shape, std::vector<float> values)
    : shape_{shape}, values_{std::move(values)}
  {
    if(values_.size() != shape_.elements())
    {
      throw std::runtime_error("incorrect number of tensor values");
    }
  }

  Shape Tensor::shape() const
  {
    return shape_;
  }

  std::span<float> Tensor::values()
  {
    return values_;
  }

  std::span<const float> Tensor::values() const
  {
    return values_;
  }

  bool nearlyEqual(const Tensor& left, const Tensor& right)
  {
    return left.shape() == right.shape() &&
      std::ranges::equal(left.values(), right.values(), [](float a, float b)
      {
        const float tolerance{1e-5f + 1e-5f * std::max(std::abs(a), std::abs(b))};
        return a == b || (std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance);
      });
  }
}  // namespace inferforge
