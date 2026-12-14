#include "json_output.hpp"
#include "kernels.hpp"
#include "plan.hpp"
#include "text_format.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace inferforge
{
  namespace
  {
    using Clock = std::chrono::steady_clock;
    using Nanoseconds = std::chrono::duration<double, std::nano>;

    struct Measurement
    {
      std::size_t runs;
      double ns_per_run;
    };

    struct Settings
    {
      std::size_t series;
      double target_ns;
    };

    template<typename Run>
    double elapsed(const Run& run, const float* output, std::size_t runs)
    {
      const auto start{Clock::now()};

      for(std::size_t index{}; index < runs; ++index)
      {
        run();

        // Make every run's writes visible to the optimizer, including under LTO.
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" : : "r"(output) : "memory");
#else
        volatile float observed{*output};
        static_cast<void>(observed);
#endif
      }

      return Nanoseconds{Clock::now() - start}.count();
    }

    template<typename Run>
    std::size_t calibrate(const Run& run, const float* output, double target_ns)
    {
      elapsed(run, output, 3);
      std::size_t runs{1};

      while(elapsed(run, output, runs) < target_ns && runs < (1u << 22))
      {
        runs *= 2;
      }

      return runs;
    }

    template<typename Run>
    Measurement measure(const Run& run, const float* output, std::size_t runs)
    {
      return {runs, elapsed(run, output, runs) / static_cast<double>(runs)};
    }

    void fill(Tensor& tensor, std::mt19937& random)
    {
      for(float& value : tensor.values())
      {
        value = static_cast<float>(static_cast<int>(random() % 257) - 128) / 128.0f;
      }
    }

    void writeFragmentHeader(std::ostream& csv)
    {
      csv << "M,K,N,series,first,separate_ns,fused_ns,separate_runs,fused_runs\n";
    }

    void benchmarkFragment(std::ostream& csv,
                           const Tensor& input,
                           const Tensor& weights,
                           const Tensor& bias,
                           std::size_t first_phase,
                           const Settings& settings)
    {
      const auto [m, k]{input.shape()};
      const std::size_t n{weights.shape().cols};
      Tensor product{{m, n}};
      Tensor sum{{m, n}};
      Tensor separate_output{{m, n}};
      Tensor fused_output{{m, n}};

      const auto separate{[&]
      {
        matMul(input, weights, product);
        addBias(product, bias, sum);
        relu(sum, separate_output);
      }};
      const auto fused{[&]
      {
        fusedMatMulAddRelu(input, weights, bias, fused_output);
      }};

      separate();
      fused();

      if(!nearlyEqual(separate_output, fused_output))
      {
        throw std::runtime_error("kernel mismatch for " + std::to_string(m) + "x" +
                                 std::to_string(k) + "x" + std::to_string(n));
      }

      const float* separate_data{separate_output.values().data()};
      const float* fused_data{fused_output.values().data()};
      const std::size_t runs{std::max(calibrate(separate, separate_data, settings.target_ns),
                                      calibrate(fused, fused_data, settings.target_ns))};

      for(std::size_t series{}; series < settings.series; ++series)
      {
        const bool separate_first{(first_phase + series) % 2 == 0};
        Measurement a{};
        Measurement b{};

        if(separate_first)
        {
          a = measure(separate, separate_data, runs);
          b = measure(fused, fused_data, runs);
        }
        else
        {
          b = measure(fused, fused_data, runs);
          a = measure(separate, separate_data, runs);
        }

        csv << m << ',' << k << ',' << n << ',' << series << ','
            << (separate_first ? "separate" : "fused") << ',' << a.ns_per_run << ','
            << b.ns_per_run << ',' << a.runs << ',' << b.runs << '\n';
      }
    }

    void benchmarkLayer(std::ostream& csv,
                        const char* model_path,
                        const char* input_path,
                        std::string_view product_name,
                        const Settings& settings)
    {
      const Graph graph{loadModel(model_path)};
      const Tensor input{loadTensor(input_path)};
      const auto& values{graph.values};

      if(input.shape() != values[graph.input].shape)
      {
        throw std::runtime_error("input tensor shape does not match model input");
      }

      const auto product{std::ranges::find_if(graph.nodes, [&](const Node& node)
      {
        return node.op == Op::MatMul && values[node.output].name == product_name &&
          node.left == graph.input && values[node.right].constant.has_value();
      })};

      if(product == graph.nodes.end())
      {
        throw std::runtime_error("layer needs a named MatMul from the graph input and weights");
      }

      const auto sum{std::ranges::find_if(graph.nodes, [&](const Node& node)
      {
        return node.op == Op::Add && node.left == product->output &&
          values[node.right].constant.has_value();
      })};

      const auto is_activation{[&](const Node& node)
      {
        return node.op == Op::Relu && node.left == sum->output;
      }};

      if(sum == graph.nodes.end() || !std::ranges::any_of(graph.nodes, is_activation))
      {
        throw std::runtime_error("layer needs Add with constant bias followed by ReLU");
      }

      writeFragmentHeader(csv);
      benchmarkFragment(csv, input, *values[product->right].constant,
                        *values[sum->right].constant, 0, settings);
    }

    void benchmarkFragments(std::ostream& csv,
                            unsigned seed,
                            std::size_t count,
                            const Settings& settings)
    {
      constexpr std::array rows{1u, 2u, 4u, 8u, 16u, 32u, 64u};
      constexpr std::array sizes{4u, 8u, 12u, 16u, 24u, 32u, 48u, 64u, 96u,
                                 128u, 192u, 256u, 384u};
      std::vector<Features> shapes{};

      for(const auto m : rows)
      {
        for(const auto k : sizes)
        {
          for(const auto n : sizes)
          {
            shapes.push_back({m, k, n});
          }
        }
      }

      if(count > shapes.size())
      {
        throw std::runtime_error("requested more than 1183 unique shapes");
      }

      std::mt19937 random{seed};
      std::ranges::shuffle(shapes, random);
      writeFragmentHeader(csv);

      for(std::size_t index{}; index < count; ++index)
      {
        const auto [m, k, n]{shapes[index]};
        Tensor input{{m, k}};
        Tensor weights{{k, n}};
        Tensor bias{{1, n}};
        fill(input, random);
        fill(weights, random);
        fill(bias, random);

        benchmarkFragment(csv, input, weights, bias, index, settings);
      }
    }

    constexpr std::array names{"separate", "fused", "learned"};
    using NetworkPlans = std::array<Plan, names.size()>;

    struct NetworkSample
    {
      std::size_t mode;
      std::size_t series;
      std::size_t position;
      Measurement timing;
    };

    NetworkPlans prepareNetwork(const Graph& graph, const OptimizerTree& tree)
    {
      return {Plan::prepare(graph, Mode::Separate),
              Plan::prepare(graph, Mode::Fused),
              Plan::prepare(graph, Mode::Learned, &tree)};
    }

    std::vector<NetworkSample> measureNetwork(NetworkPlans& plans,
                                              const Tensor& input,
                                              const Settings& settings)
    {
      constexpr std::array order{
        std::array{0u, 1u, 2u}, std::array{1u, 2u, 0u}, std::array{2u, 0u, 1u},
        std::array{2u, 1u, 0u}, std::array{0u, 2u, 1u}, std::array{1u, 0u, 2u}
      };
      std::array<const float*, names.size()> outputs{};
      std::size_t runs{};

      for(std::size_t index{}; index < plans.size(); ++index)
      {
        outputs[index] = plans[index].run(input).values().data();
        const auto run{[&]
        {
          plans[index].run(input);
        }};
        runs = std::max(runs, calibrate(run, outputs[index], settings.target_ns));
      }

      std::vector<NetworkSample> samples{};

      for(std::size_t series{}; series < settings.series; ++series)
      {
        for(std::size_t position{}; position < plans.size(); ++position)
        {
          const std::size_t index{order[series % order.size()][position]};
          const auto run{[&]
          {
            plans[index].run(input);
          }};
          samples.push_back({index, series, position, measure(run, outputs[index], runs)});
        }
      }

      return samples;
    }

    void benchmarkNetwork(std::ostream& csv,
                          const char* model_path,
                          const char* input_path,
                          const char* tree_path,
                          const Settings& settings)
    {
      const Graph graph{loadModel(model_path)};
      const Tensor input{loadTensor(input_path)};
      const OptimizerTree tree{OptimizerTree::load(tree_path)};
      auto plans{prepareNetwork(graph, tree)};
      const Tensor& reference{plans[0].run(input)};

      for(std::size_t index{1}; index < plans.size(); ++index)
      {
        if(!nearlyEqual(reference, plans[index].run(input)))
        {
          throw std::runtime_error("network output mismatch");
        }
      }

      csv << "mode,series,position,ns_per_run,runs\n";

      for(const auto& [mode, series, position, timing] : measureNetwork(plans, input, settings))
      {
        csv << names[mode] << ',' << series << ',' << position << ','
            << timing.ns_per_run << ',' << timing.runs << '\n';
      }
    }

    void compareNetwork(std::ostream& output,
                        const char* model_path,
                        const char* input_path,
                        const char* tree_path,
                        const Settings& settings)
    {
      const Graph graph{loadModel(model_path)};
      const Tensor input{loadTensor(input_path)};
      const OptimizerTree tree{OptimizerTree::load(tree_path)};
      auto plans{prepareNetwork(graph, tree)};
      const auto samples{measureNetwork(plans, input, settings)};

      output << "{\"build\":";
      writeJsonString(output, INFERFORGE_BUILD_CONFIG);
      output << ",\"compiler\":";
      writeJsonString(output, INFERFORGE_COMPILER);
      output << ",\"runs\":[";

      for(std::size_t index{}; index < plans.size(); ++index)
      {
        output << (index == 0 ? "{" : ",{") << "\"plan\":";
        plans[index].printJson(output, false);
        output << ",\"output\":";
        writeTensorJson(output, plans[index].run(input));
        output << '}';
      }

      output << "],\"samples\":[";

      for(const auto& sample : samples)
      {
        const auto& [mode, series, position, timing]{sample};
        output << (&sample == &samples.front() ? "{" : ",{") << "\"mode\":";
        writeJsonString(output, names[mode]);
        output << ",\"series\":" << series << ",\"position\":" << position
               << ",\"runs\":" << timing.runs << ",\"ns_per_run\":" << timing.ns_per_run << '}';
      }
      output << "]}\n";
    }

    Settings parseSettings(const char* series_arg, const char* target_arg)
    {
      const auto series{parseNumber<std::size_t>(series_arg, "series count")};
      const auto target_us{parseNumber<unsigned>(target_arg, "target microseconds")};

      if(series < 3 || target_us == 0)
      {
        throw std::runtime_error("require at least 3 series and positive target microseconds");
      }

      return {series, 1000.0 * target_us};
    }
  }  // namespace
}  // namespace inferforge

int main(int argc, char** argv)
{
  using namespace inferforge;

  try
  {
    const std::string_view command{argc > 1 ? argv[1] : ""};
    const bool fragments{command == "fragments" && argc == 7};
    const bool network{command == "network" && argc == 8};
    const bool layer{command == "layer" && argc == 8};
    const bool compare{command == "compare" && argc == 7};

    if(!fragments && !network && !layer && !compare)
    {
      std::cerr << "Usage:\n"
                << "  inferforge_bench fragments CSV SEED SHAPES SERIES TARGET_US\n"
                << "  inferforge_bench network CSV MODEL INPUT TREE SERIES TARGET_US\n"
                << "  inferforge_bench layer CSV MODEL INPUT MATMUL_OUTPUT SERIES TARGET_US\n"
                << "  inferforge_bench compare MODEL INPUT TREE SERIES TARGET_US\n";
      return 2;
    }

    if(std::string_view{INFERFORGE_BUILD_CONFIG} != "Release")
    {
      throw std::runtime_error("build the benchmark in Release");
    }

    const Settings settings{parseSettings(argv[argc - 2], argv[argc - 1])};
    if(compare)
    {
      compareNetwork(std::cout, argv[2], argv[3], argv[4], settings);
      return 0;
    }

    std::ofstream csv{argv[2]};
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << std::setprecision(9);

    if(fragments)
    {
      const auto count{parseNumber<std::size_t>(argv[4], "shape count")};

      if(count == 0)
      {
        throw std::runtime_error("shape count must be positive");
      }

      benchmarkFragments(csv, parseNumber<unsigned>(argv[3], "seed"), count, settings);
    }
    else if(layer)
    {
      benchmarkLayer(csv, argv[3], argv[4], argv[5], settings);
    }
    else
    {
      benchmarkNetwork(csv, argv[3], argv[4], argv[5], settings);
    }

    csv.close();
    std::cout << "Wrote " << argv[2] << '\n';
    return 0;
  }
  catch(const std::exception& error)
  {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
