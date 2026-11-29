#include "kernels.hpp"

#include <algorithm>
#include <array>

namespace inferforge
{
  namespace
  {
    constexpr std::size_t block_width{64};

    template<bool Fused>
    void multiply(const Tensor& left,
                  const Tensor& right,
                  std::span<const float> bias,
                  Tensor& output)
    {
      const auto [rows, depth]{left.shape()};
      const std::size_t columns{right.shape().cols};
      const float* left_data{left.values().data()};
      const float* right_data{right.values().data()};
      float* output_data{output.values().data()};

      for(std::size_t m{}; m < rows; ++m)
      {
        for(std::size_t start{}; start < columns; start += block_width)
        {
          const std::size_t width{std::min(block_width, columns - start)};
          std::array<float, block_width> sums{};

          for(std::size_t k{}; k < depth; ++k)
          {
            const float left_value{left_data[m * depth + k]};
            const float* right_row{right_data + k * columns + start};

            for(std::size_t n{}; n < width; ++n)
            {
              sums[n] += left_value * right_row[n];
            }
          }

          float* destination{output_data + m * columns + start};

          if constexpr(Fused)
          {
            for(std::size_t n{}; n < width; ++n)
            {
              destination[n] = std::max(0.0f, sums[n] + bias[start + n]);
            }
          }
          else
          {
            std::copy_n(sums.begin(), width, destination);
          }
        }
      }
    }
  }  // namespace

  void matMul(const Tensor& left, const Tensor& right, Tensor& output)
  {
    multiply<false>(left, right, {}, output);
  }

  void addBias(const Tensor& input, const Tensor& bias, Tensor& output)
  {
    const auto [rows, cols]{input.shape()};
    const auto source{input.values()};
    const auto offsets{bias.values()};
    const auto destination{output.values()};

    for(std::size_t row{}; row < rows; ++row)
    {
      for(std::size_t col{}; col < cols; ++col)
      {
        const std::size_t index{row * cols + col};
        destination[index] = source[index] + offsets[col];
      }
    }
  }

  void relu(const Tensor& input, Tensor& output)
  {
    std::ranges::transform(input.values(), output.values().begin(), [](float value)
    {
      return std::max(0.0f, value);
    });
  }

  void fusedMatMulAddRelu(const Tensor& left,
                          const Tensor& right,
                          const Tensor& bias,
                          Tensor& output)
  {
    multiply<true>(left, right, bias.values(), output);
  }
}  // namespace inferforge
