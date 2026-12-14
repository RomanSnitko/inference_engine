#pragma once

#include "graph.hpp"
#include "optimizer.hpp"

#include <iosfwd>

namespace inferforge
{
  enum class Mode
  {
    Separate,
    Fused,
    Learned
  };

  class Plan
  {
   public:
    // Takes ownership of a graph validated by loadModel.
    static Plan prepare(Graph graph, Mode mode, const OptimizerTree* optimizer = nullptr);

    // Reference stays valid while this plan stays in place. The next run overwrites its data.
    const Tensor& run(const Tensor& input);
    void print(std::ostream& output) const;
    void printJson(std::ostream& output, bool include_large_constants = true) const;

   private:
    struct Step
    {
      Node node;
      std::optional<std::size_t> fused_bias;
      std::array<std::size_t, 3> sources;
    };

    struct FusionCandidate
    {
      std::array<std::size_t, 3> nodes;
      Features shape;
      std::vector<std::size_t> blocking_values;
      Strategy strategy;
      std::string trace;
    };

    Plan(Graph graph, Mode mode);

    Graph graph_;
    Mode mode_;
    std::vector<Step> steps_;
    std::vector<std::optional<Tensor>> buffers_;
    std::vector<FusionCandidate> candidates_;
  };
}  // namespace inferforge
