#pragma once

#include <charconv>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace inferforge
{
  template<typename T>
  T parseNumber(std::string_view token, std::string_view field)
  {
    T value{};
    const auto result{std::from_chars(token.data(), token.data() + token.size(), value)};

    if(result.ec != std::errc{} || result.ptr != token.data() + token.size())
    {
      throw std::runtime_error("invalid " + std::string{field} + ": " + std::string{token});
    }

    return value;
  }

  inline float parseFloat(std::string_view token)
  {
    const float value{parseNumber<float>(token, "float32 value")};

    if(!std::isfinite(value))
    {
      throw std::runtime_error("float32 value must be finite");
    }

    return value;
  }
}  // namespace inferforge
