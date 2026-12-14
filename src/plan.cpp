#include "plan.hpp"

#include "kernels.hpp"

#include <algorithm>
#include <ostream>
#include <stdexcept>
#include <utility>

namespace inferforge
{
  Plan::Plan(Graph graph, Mode mode)
    : graph_{std::move(graph)},
      mode_{mode},
      buffers_{std::vector<std::optional<Tensor>>(graph_.values.size())}
  {
  }

  Plan Plan::prepare(Graph graph, Mode mode, const OptimizerTree* optimizer)
  {
    if(mode == Mode::Learned && !optimizer)
    {
      throw std::runtime_error("learned mode requires an optimizer tree");
    }

    Plan plan{std::move(graph), mode};
    const auto& [values, nodes, input, output]{plan.graph_};
    const std::size_t missing{nodes.size()};
    std::vector<std::size_t> producer{std::vector<std::size_t>(values.size(), missing)};
    std::vector<std::size_t> uses{std::vector<std::size_t>(values.size())};
    std::vector<bool> skipped{std::vector<bool>(nodes.size())};
    std::vector<std::optional<Step>> replacements{
      std::vector<std::optional<Step>>(nodes.size())
    };

    // Graph output is an additional consumer, even if no node reads it.
    ++uses[output];

    for(std::size_t index{}; index < nodes.size(); ++index)
    {
      const Node& node{nodes[index]};
      producer[node.output] = index;
      ++uses[node.left];

      if(node.op != Op::Relu)
      {
        ++uses[node.right];
      }
    }

    for(std::size_t index{}; index < nodes.size(); ++index)
    {
      const Node& activation{nodes[index]};
      const std::size_t sum_index{producer[activation.left]};

      if(activation.op != Op::Relu || sum_index == missing || nodes[sum_index].op != Op::Add)
      {
        continue;
      }

      const Node& sum{nodes[sum_index]};
      const std::size_t product_index{producer[sum.left]};

      if(product_index == missing || nodes[product_index].op != Op::MatMul)
      {
        continue;
      }

      const Node& product{nodes[product_index]};
      const Features shape{
        values[product.left].shape.rows,
        values[product.left].shape.cols,
        values[product.right].shape.cols
      };
      FusionCandidate candidate{{product_index, sum_index, index}, shape, {},
                                Strategy::Separate, {}};

      for(const auto intermediate : {product.output, sum.output})
      {
        if(uses[intermediate] != 1)
        {
          candidate.blocking_values.push_back(intermediate);
        }
      }

      if(candidate.blocking_values.empty())
      {
        if(mode == Mode::Fused)
        {
          candidate.strategy = Strategy::Fused;
        }
        else if(mode == Mode::Learned)
        {
          candidate.strategy = optimizer->predict(shape, &candidate.trace);
        }

        if(candidate.strategy == Strategy::Fused)
        {
          // Replace at ReLU so the weights and bias are ready even across independent nodes.
          skipped[product_index] = true;
          skipped[sum_index] = true;
          replacements[index] = Step{
            {Op::MatMul, product.left, product.right, activation.output}, sum.right,
            candidate.nodes
          };
        }
      }

      plan.candidates_.push_back(std::move(candidate));
    }

    plan.buffers_[input].emplace(values[input].shape);

    for(std::size_t index{}; index < nodes.size(); ++index)
    {
      if(!skipped[index])
      {
        const Step step{replacements[index].value_or(Step{nodes[index], std::nullopt, {index}})};
        plan.steps_.push_back(step);
        plan.buffers_[step.node.output].emplace(values[step.node.output].shape);
      }
    }

    return plan;
  }

  const Tensor& Plan::run(const Tensor& input)
  {
    Tensor& input_buffer{*buffers_[graph_.input]};

    if(input.shape() != input_buffer.shape())
    {
      throw std::runtime_error("input tensor shape does not match model input");
    }

    if(&input != &input_buffer)
    {
      std::ranges::copy(input.values(), input_buffer.values().begin());
    }

    const auto read{[&](std::size_t index) -> const Tensor&
    {
      const auto& constant{graph_.values[index].constant};
      return constant ? *constant : *buffers_[index];
    }};

    for(const Step& step : steps_)
    {
      const Node& node{step.node};
      const Tensor& left{read(node.left)};
      Tensor& output{*buffers_[node.output]};

      if(step.fused_bias)
      {
        fusedMatMulAddRelu(left, read(node.right), read(*step.fused_bias), output);
        continue;
      }

      switch(node.op)
      {
        case Op::MatMul:
          matMul(left, read(node.right), output);
          break;

        case Op::Add:
          addBias(left, read(node.right), output);
          break;

        case Op::Relu:
          relu(left, output);
          break;
      }
    }

    return read(graph_.output);
  }

  void Plan::print(std::ostream& output) const
  {
    const auto print_node{[&](const Node& node, std::optional<std::size_t> bias)
    {
      const auto& values{graph_.values};
      const Value& left{values[node.left]};
      const Value& right{values[node.right]};
      output << "  " << values[node.output].name << " = "
             << (bias ? "FusedMatMulAddReLU" : opName(node.op)) << "(" << left.name;

      if(node.op != Op::Relu)
      {
        output << ", " << right.name;
      }

      if(bias)
      {
        output << ", " << values[*bias].name;
      }

      output << ")";

      if(node.op == Op::MatMul)
      {
        output << " [M=" << left.shape.rows << " K=" << left.shape.cols
               << " N=" << right.shape.cols << "]";
      }

      output << '\n';
    }};

    output << "Graph nodes\n";

    for(const Node& node : graph_.nodes)
    {
      print_node(node, std::nullopt);
    }

    output << "Fusion candidates\n";

    if(candidates_.empty())
    {
      output << "  none\n";
    }

    for(const FusionCandidate& candidate : candidates_)
    {
      for(std::size_t index{}; index < candidate.nodes.size(); ++index)
      {
        const Node& node{graph_.nodes[candidate.nodes[index]]};
        output << (index == 0 ? "  " : " -> ") << graph_.values[node.output].name;
      }

      const auto [m, k, n]{candidate.shape};
      output << " [M=" << m << " K=" << k << " N=" << n << "] ";

      if(!candidate.blocking_values.empty())
      {
        output << "separate (intermediate has another consumer)";
      }
      else
      {
        output << (candidate.trace.empty() ? strategyName(candidate.strategy) : candidate.trace);
      }

      output << '\n';
    }

    output << "Execution steps\n";

    for(const Step& step : steps_)
    {
      print_node(step.node, step.fused_bias);
    }
  }
}  // namespace inferforge
