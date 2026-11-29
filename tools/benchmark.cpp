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
      csv << "M,K,N,series,first,separate_ns,fused_ns,separate_runs,fused_runs\n";

      for(std::size_t index{}; index < count; ++index)
      {
        const auto [m, k, n]{shapes[index]};
        Tensor input{{m, k}};
        Tensor weights{{k, n}};
        Tensor bias{{1, n}};
        Tensor product{{m, n}};
        Tensor sum{{m, n}};
        Tensor separate_output{{m, n}};
        Tensor fused_output{{m, n}};
        fill(input, random);
        fill(weights, random);
        fill(bias, random);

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
          const bool separate_first{(index + series) % 2 == 0};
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
      std::array plans{Plan::prepare(graph, Mode::Separate),
                       Plan::prepare(graph, Mode::Fused),
                       Plan::prepare(graph, Mode::Learned, &tree)};
      constexpr std::array names{"separate", "fused", "learned"};
      const Tensor& reference{plans[0].run(input)};
      std::array<const float*, plans.size()> outputs{};
      std::size_t runs{};

      for(std::size_t index{}; index < plans.size(); ++index)
      {
        const Tensor& output{plans[index].run(input)};

        if(!nearlyEqual(reference, output))
        {
          throw std::runtime_error("network output mismatch");
        }

        outputs[index] = output.values().data();
        const auto run{[&]
        {
          plans[index].run(input);
        }};
        runs = std::max(runs, calibrate(run, outputs[index], settings.target_ns));
      }

      csv << "mode,series,position,ns_per_run,runs\n";

      for(std::size_t series{}; series < settings.series; ++series)
      {
        for(std::size_t position{}; position < plans.size(); ++position)
        {
          const std::size_t index{(series + position) % plans.size()};
          const auto run{[&]
          {
            plans[index].run(input);
          }};
          const Measurement timing{measure(run, outputs[index], runs)};
          csv << names[index] << ',' << series << ',' << position << ','
              << timing.ns_per_run << ',' << timing.runs << '\n';
        }
      }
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

    if(!fragments && !network)
    {
      std::cerr << "Usage:\n"
                << "  inferforge_bench fragments CSV SEED SHAPES SERIES TARGET_US\n"
                << "  inferforge_bench network CSV MODEL INPUT TREE SERIES TARGET_US\n";
      return 2;
    }

    if(std::string_view{INFERFORGE_BUILD_CONFIG} != "Release")
    {
      throw std::runtime_error("build the benchmark in Release");
    }

    const Settings settings{parseSettings(argv[argc - 2], argv[argc - 1])};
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
