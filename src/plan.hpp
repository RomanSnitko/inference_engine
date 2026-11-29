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

   private:
    struct Step
    {
      Node node;
      std::optional<std::size_t> fused_bias;
    };

    explicit Plan(Graph graph);

    Graph graph_;
    std::vector<Step> steps_;
    std::vector<std::optional<Tensor>> buffers_;
    std::vector<std::string> decisions_;
  };
}  // namespace inferforge
