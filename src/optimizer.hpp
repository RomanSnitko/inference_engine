#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace inferforge
{
  using Features = std::array<std::size_t, 3>;
  inline constexpr std::array feature_names{"M", "K", "N"};

  enum class Strategy
  {
    Separate,
    Fused
  };

  const char* strategyName(Strategy strategy);

  class OptimizerTree
  {
   public:
    static OptimizerTree load(const std::filesystem::path& path);
    Strategy predict(const Features& shape, std::string* trace = nullptr) const;

   private:
    OptimizerTree() = default;

    struct Branch
    {
      std::size_t feature;
      std::size_t threshold;
      std::size_t left;
      std::size_t right;
    };

    struct Node
    {
      bool leaf;
      Strategy strategy;
      Branch branch;
    };

    std::vector<Node> nodes_;
  };
}  // namespace inferforge
