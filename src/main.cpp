#include "json_output.hpp"
#include "plan.hpp"
#include "text_format.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace inferforge
{
  namespace
  {
    Mode parseMode(std::string_view name)
    {
      if(name == "separate")
      {
        return Mode::Separate;
      }

      if(name == "fused")
      {
        return Mode::Fused;
      }

      if(name == "learned")
      {
        return Mode::Learned;
      }

      throw std::runtime_error("mode must be separate, fused or learned");
    }

    void printTensor(const Tensor& tensor)
    {
      const auto [rows, cols]{tensor.shape()};
      const auto values{tensor.values()};
      std::cout << "Output [" << rows << ", " << cols << "]\n"
                << std::setprecision(std::numeric_limits<float>::max_digits10);

      for(std::size_t row{}; row < rows; ++row)
      {
        for(std::size_t col{}; col < cols; ++col)
        {
          std::cout << (col == 0 ? "" : " ") << values[row * cols + col];
        }

        std::cout << '\n';
      }
    }

    void printConstant(const Graph& graph,
                       std::string_view name,
                       std::size_t row,
                       std::size_t column)
    {
      const auto found{std::ranges::find(graph.values, name, &Value::name)};

      if(found == graph.values.end() || !found->constant)
      {
        throw std::runtime_error("unknown constant: " + std::string{name});
      }

      const auto [rows, columns]{found->shape};
      if(row >= rows || column >= columns)
      {
        throw std::runtime_error("constant preview starts outside tensor");
      }

      constexpr std::size_t page_size{8};
      Tensor page{{std::min(page_size, rows - row), std::min(page_size, columns - column)}};
      const auto [page_rows, page_columns]{page.shape()};
      const auto values{found->constant->values()};

      for(std::size_t index{}; index < page_rows; ++index)
      {
        const auto source{values.subspan((row + index) * columns + column, page_columns)};
        std::ranges::copy(source, page.values().subspan(index * page_columns).begin());
      }

      writeTensorJson(std::cout, page);
      std::cout << '\n';
    }

    void printJson(Plan& plan,
                   const Tensor& input,
                   bool run,
                   const char* next_input,
                   bool include_large_constants)
    {
      // Buffer the document so a failure on the second input can't emit partial JSON.
      std::ostringstream output{};
      output << "{\"plan\":";
      plan.printJson(output, include_large_constants);
      output << ",\"input\":";
      writeTensorJson(output, input);
      output << ",\"runs\":[";

      const auto write_run{[&](const Tensor& tensor)
      {
        output << "{\"input\":";
        writeTensorJson(output, tensor);
        output << ",\"output\":";
        writeTensorJson(output, plan.run(tensor));
        output << "}";
      }};

      if(run)
      {
        write_run(input);

        if(next_input)
        {
          output << ',';
          write_run(loadTensor(next_input));
        }
      }

      output << "]}\n";
      std::cout << output.str();
    }
  }  // namespace
}  // namespace inferforge

int main(int argc, char** argv)
{
  using namespace inferforge;

  try
  {
    const std::string_view command{argc >= 2 ? argv[1] : ""};

    if(command == "constant-json" && argc == 6)
    {
      printConstant(loadModel(argv[2]), argv[3],
                    parseNumber<std::size_t>(argv[4], "row"),
                    parseNumber<std::size_t>(argv[5], "column"));
      return 0;
    }

    if(command == "predict" && argc >= 6 && (argc - 3) % 3 == 0)
    {
      const OptimizerTree tree{OptimizerTree::load(argv[2])};

      for(int index{3}; index < argc; index += 3)
      {
        Features shape{};

        for(std::size_t feature{}; feature < shape.size(); ++feature)
        {
          shape[feature] = parseNumber<std::size_t>(argv[index + feature], feature_names[feature]);

          if(shape[feature] == 0)
          {
            throw std::runtime_error("M, K and N must be positive");
          }
        }

        std::cout << strategyName(tree.predict(shape)) << '\n';
      }

      return 0;
    }

    const bool compact{command == "inspect-compact" || command == "run-json-compact"};
    const bool json{compact || command == "inspect" || command == "run-json"};
    const bool run{command == "run" || command == "run-json" || command == "run-json-compact"};
    const int mode_index{run || json ? 4 : 3};

    if((run || json || command == "plan") && argc > mode_index)
    {
      const Mode mode{parseMode(argv[mode_index])};
      const bool learned{mode == Mode::Learned};
      const int argument_count{mode_index + (learned ? 2 : 1)};
      const bool with_next{json && run && argc == argument_count + 1};

      if(argc != argument_count && !with_next)
      {
        throw std::runtime_error("provide an optimizer tree file only in learned mode");
      }

      const auto optimizer{learned ?
        std::optional{OptimizerTree::load(argv[mode_index + 1])} : std::nullopt};
      Graph graph{loadModel(argv[2])};

      if(run || json)
      {
        const Tensor input{loadTensor(argv[3])};

        if(input.shape() != graph.values[graph.input].shape)
        {
          throw std::runtime_error("input tensor shape does not match model input");
        }

        Plan plan{Plan::prepare(std::move(graph), mode, optimizer ? &*optimizer : nullptr)};

        if(json)
        {
          printJson(plan, input, run, with_next ? argv[argument_count] : nullptr, !compact);
        }
        else
        {
          printTensor(plan.run(input));
        }
      }
      else
      {
        Plan plan{Plan::prepare(std::move(graph), mode, optimizer ? &*optimizer : nullptr)};
        plan.print(std::cout);
      }

      return 0;
    }

    std::cerr << "Usage:\n"
              << "  inferforge run MODEL INPUT MODE [OPTIMIZER_TREE]\n"
              << "  inferforge plan MODEL MODE [OPTIMIZER_TREE]\n"
              << "  inferforge predict OPTIMIZER_TREE M K N [M K N ...]\n"
              << "  inferforge inspect MODEL INPUT MODE [OPTIMIZER_TREE]\n"
              << "  inferforge run-json MODEL INPUT MODE [OPTIMIZER_TREE] [NEXT_INPUT]\n"
              << "  inferforge inspect-compact | run-json-compact (same arguments)\n"
              << "  inferforge constant-json MODEL TENSOR ROW COLUMN\n"
              << "MODE: separate | fused | learned\n";
    return 2;
  }
  catch(const std::exception& error)
  {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
