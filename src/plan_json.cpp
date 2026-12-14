#include "json_output.hpp"
#include "plan.hpp"

#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace inferforge
{
  namespace
  {
    const char* modeName(Mode mode)
    {
      switch(mode)
      {
        case Mode::Separate:
          return "separate";
        case Mode::Fused:
          return "fused";
        case Mode::Learned:
          return "learned";
      }

      throw std::logic_error("invalid mode");
    }

    const char* kernelName(Op op, bool fused)
    {
      if(fused)
      {
        return "fusedMatMulAddRelu";
      }

      switch(op)
      {
        case Op::MatMul:
          return "matMul";
        case Op::Add:
          return "addBias";
        case Op::Relu:
          return "relu";
      }

      throw std::logic_error("invalid kernel operation");
    }

    void writeIds(std::ostream& output, std::span<const std::size_t> ids)
    {
      output << '[';

      for(std::size_t index{}; index < ids.size(); ++index)
      {
        output << (index == 0 ? "" : ",") << ids[index];
      }

      output << ']';
    }

    void writeNode(std::ostream& output, const Node& node, std::optional<std::size_t> bias)
    {
      const std::array inputs{node.left, node.right, bias.value_or(0)};
      const std::size_t input_count{bias ? 3u : node.op == Op::Relu ? 1u : 2u};
      output << "\"operation\":";
      writeJsonString(output, bias ? "FusedMatMulAddReLU" : opName(node.op));
      output << ",\"inputs\":";
      writeIds(output, std::span{inputs}.first(input_count));
      output << ",\"output\":" << node.output;
    }
  }  // namespace

  void writeJsonString(std::ostream& output, std::string_view value)
  {
    constexpr std::string_view hex{"0123456789abcdef"};
    output << '"';

    for(const unsigned char byte : value)
    {
      if(byte == '"' || byte == '\\')
      {
        output << '\\' << static_cast<char>(byte);
      }
      else if(byte < 32)
      {
        output << "\\u00" << hex[byte >> 4] << hex[byte & 15];
      }
      else
      {
        output << static_cast<char>(byte);
      }
    }

    output << '"';
  }

  void writeShapeJson(std::ostream& output, Shape shape)
  {
    output << '[' << shape.rows << ',' << shape.cols << ']';
  }

  void writeTensorJson(std::ostream& output, const Tensor& tensor)
  {
    output << "{\"shape\":";
    writeShapeJson(output, tensor.shape());
    output << ",\"values\":[" << std::setprecision(std::numeric_limits<float>::max_digits10);
    const auto values{tensor.values()};

    for(std::size_t index{}; index < values.size(); ++index)
    {
      const float value{values[index]};
      output << (index == 0 ? "" : ",");

      if(std::isfinite(value))
      {
        output << value;
      }
      else
      {
        writeJsonString(output, std::isnan(value) ? "NaN" : value < 0 ? "-Infinity" : "Infinity");
      }
    }

    output << "]}";
  }

  void Plan::printJson(std::ostream& output, bool include_large_constants) const
  {
    const auto& [values, nodes, input, result]{graph_};
    output << "{\"mode\":";
    writeJsonString(output, modeName(mode_));
    output << ",\"graph\":{\"input\":" << input << ",\"output\":" << result << ",\"nodes\":[";

    for(std::size_t index{}; index < nodes.size(); ++index)
    {
      output << (index == 0 ? "{" : ",{") << "\"id\":" << index << ',';
      writeNode(output, nodes[index], std::nullopt);
      output << '}';
    }

    output << "],\"tensors\":[";
    std::size_t workspace_bytes{};

    for(std::size_t index{}; index < values.size(); ++index)
    {
      const Value& value{values[index]};
      const std::size_t bytes{value.shape.elements() * sizeof(float)};
      output << (index == 0 ? "{" : ",{") << "\"id\":" << index << ",\"name\":";
      writeJsonString(output, value.name);
      output << ",\"shape\":";
      writeShapeJson(output, value.shape);
      output << ",\"bytes\":" << bytes << ",\"storage\":";
      writeJsonString(output, value.constant ? "constant" : buffers_[index] ? "workspace" :
                      "elided");

      if(value.constant && (include_large_constants || value.shape.elements() <= 256))
      {
        output << ",\"constant\":";
        writeTensorJson(output, *value.constant);
      }

      if(buffers_[index])
      {
        workspace_bytes += bytes;
      }

      output << '}';
    }

    output << "]},\"workspaceBytes\":" << workspace_bytes << ",\"steps\":[";

    for(std::size_t index{}; index < steps_.size(); ++index)
    {
      const Step& step{steps_[index]};
      output << (index == 0 ? "{" : ",{") << "\"id\":" << index << ',';
      writeNode(output, step.node, step.fused_bias);
      output << ",\"kernel\":";
      writeJsonString(output, kernelName(step.node.op, step.fused_bias.has_value()));
      output << ",\"sourceNodes\":";
      writeIds(output, std::span{step.sources}.first(step.fused_bias ? 3 : 1));
      output << '}';
    }

    output << "],\"candidates\":[";

    for(std::size_t index{}; index < candidates_.size(); ++index)
    {
      const FusionCandidate& candidate{candidates_[index]};
      const bool allowed{candidate.blocking_values.empty()};
      output << (index == 0 ? "{" : ",{") << "\"nodes\":";
      writeIds(output, candidate.nodes);
      output << ",\"features\":";
      writeIds(output, candidate.shape);
      output << ",\"allowed\":" << (allowed ? "true" : "false") << ",\"blockingValues\":";
      writeIds(output, candidate.blocking_values);
      output << ",\"decisionSource\":";
      writeJsonString(output, !allowed ? "dependency" : mode_ == Mode::Learned ? "tree" : "user");
      output << ",\"strategy\":";
      writeJsonString(output, strategyName(candidate.strategy));
      output << ",\"trace\":";
      writeJsonString(output, candidate.trace);
      output << '}';
    }

    output << "]}";
  }
}  // namespace inferforge
