#include "kernels.hpp"
#include "plan.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace inferforge
{
  namespace
  {
    void check(bool condition, std::string_view message)
    {
      if(!condition)
      {
        throw std::runtime_error(std::string{message});
      }
    }

    template<typename Action>
    void expectError(const Action& action, std::string_view message)
    {
      try
      {
        action();
      }
      catch(const std::runtime_error& error)
      {
        check(std::string_view{error.what()}.find(message) != std::string_view::npos,
              std::string{"unexpected error: "} + error.what());
        return;
      }

      throw std::runtime_error("expected error containing: " + std::string{message});
    }

    class FixtureDirectory
    {
     public:
      FixtureDirectory()
        : path_{std::filesystem::temp_directory_path() /
                ("inferforge-" + std::to_string(
                  std::chrono::steady_clock::now().time_since_epoch().count()))}
      {
        check(std::filesystem::create_directory(path_), "cannot create fixture directory");
      }

      ~FixtureDirectory()
      {
        std::error_code error{};
        std::filesystem::remove_all(path_, error);
      }

      std::filesystem::path write(std::string_view name, std::string_view contents) const
      {
        const auto path{path_ / name};
        std::ofstream file{path};
        file << contents;
        file.close();
        check(static_cast<bool>(file), "cannot write fixture");
        return path;
      }

     private:
      std::filesystem::path path_;
    };

    void testKernels()
    {
      const Tensor left{{2, 3}, {1, 2, 3, 4, 5, 6}};
      const Tensor weights{{3, 2}, {7, 8, 9, 10, 11, 12}};
      Tensor product{{2, 2}};
      matMul(left, weights, product);
      check(nearlyEqual(product, Tensor{{2, 2}, {58, 64, 139, 154}}), "rectangular MatMul");

      const Tensor bias{{1, 2}, {-58, -150}};
      Tensor sum{{2, 2}};
      addBias(product, bias, sum);
      check(nearlyEqual(sum, Tensor{{2, 2}, {0, -86, 81, 4}}), "row broadcast Add");

      Tensor output{{2, 2}};
      relu(sum, output);
      check(nearlyEqual(output, Tensor{{2, 2}, {0, 0, 81, 4}}), "ReLU with mixed signs");
    }

    void testDemo(const std::filesystem::path& examples)
    {
      const Graph graph{loadModel(examples / "demo.model")};
      const Tensor input{loadTensor(examples / "demo.input")};
      const Tensor expected{loadTensor(examples / "demo.expected")};
      const Tensor zeros{{2, 4}};

      for(const Mode mode : {Mode::Separate, Mode::Fused})
      {
        Plan plan{Plan::prepare(graph, mode)};
        check(nearlyEqual(plan.run(input), expected), "demo output");
        check(nearlyEqual(plan.run(zeros), Tensor{{2, 3}, {2, -0.5f, 2.5f, 2, -0.5f, 2.5f}}),
              "reuse plan with a different input");
        check(nearlyEqual(plan.run(input), expected), "repeat the first input");
        expectError([&]
        {
          plan.run(Tensor{{1, 4}});
        }, "input tensor shape");
      }
    }

    void testFusion(const FixtureDirectory& fixtures)
    {
      const std::string prefix{
        "inferforge-model 1\ninput x 2 2\nconst w 2 2 1 0 0 1\nconst b 1 2 -1 2\n"
        "node MatMul p x w\n"
      };
      const std::string suffix{"node Add s p b\nnode ReLU z s\n"};
      const Tensor input{{2, 2}, {-2, 3, 4, -5}};
      const std::array blocked_models{
        prefix + suffix + "node ReLU second_consumer p\noutput z\n",
        prefix + suffix + "node ReLU second_consumer s\noutput z\n",
        prefix + suffix + "output p\n",
        prefix + suffix + "output s\n"
      };

      for(const std::string& model : blocked_models)
      {
        const Graph graph{loadModel(fixtures.write("branch.model", model))};
        Plan separate{Plan::prepare(graph, Mode::Separate)};
        Plan fused{Plan::prepare(graph, Mode::Fused)};
        std::ostringstream description{};
        fused.print(description);
        check(description.str().find("another consumer") != std::string::npos,
              "shared or observed intermediate must block fusion");
        check(description.str().find("FusedMatMulAddReLU") == std::string::npos,
              "blocked plan must remain separate");
        check(nearlyEqual(separate.run(input), fused.run(input)), "blocked plan output");
      }

      const Graph graph{loadModel(fixtures.write(
        "interleaved.model", prefix + "node ReLU ready_bias b\n"
        "node Add s p ready_bias\nnode ReLU z s\noutput z\n"))};
      Plan plan{Plan::prepare(graph, Mode::Fused)};
      std::ostringstream description{};
      plan.print(description);
      check(description.str().find("Execution steps\n  ready_bias = ReLU(b)\n"
                                   "  z = FusedMatMulAddReLU(x, w, ready_bias)") !=
              std::string::npos,
            "fuse interconnected steps after the independent bias producer");
      check(nearlyEqual(plan.run(input), Tensor{{2, 2}, {0, 5, 4, 0}}),
            "output with a computed bias");
    }

    void testEquivalence()
    {
      for(const auto [m, k, n] : {Features{1, 5, 3}, Features{6, 3, 9}, Features{3, 7, 129}})
      {
        Tensor input{{m, k}};
        Tensor weights{{k, n}};
        Tensor bias{{1, n}};
        Tensor product{{m, n}};
        Tensor sum{{m, n}};
        Tensor separate{{m, n}};
        Tensor fused{{m, n}};

        for(Tensor* tensor : {&input, &weights, &bias})
        {
          int index{};

          for(float& value : tensor->values())
          {
            value = static_cast<float>((index++ % 11) - 5) / 7.0f;
          }
        }

        matMul(input, weights, product);
        addBias(product, bias, sum);
        relu(sum, separate);
        fusedMatMulAddRelu(input, weights, bias, fused);
        check(nearlyEqual(separate, fused), "fused and separate kernel equivalence");
      }
    }

    void testInvalidFiles(const FixtureDirectory& fixtures)
    {
      const std::string prefix{"inferforge-model 1\ninput x 2 3\n"};
      const auto invalid_model{[&](std::string_view declarations, std::string_view error)
      {
        const auto path{fixtures.write("bad.model", prefix + std::string{declarations})};
        expectError([&]
        {
          loadModel(path);
        }, error);
      }};

      invalid_model("node ReLU y later\nconst later 1 1 1\noutput y\n", "forward reference");
      invalid_model("node ReLU x x\noutput x\n", "duplicate definition");
      invalid_model("input y 2 3\noutput y\n", "exactly one input");
      invalid_model("const w 1 2 1\noutput x\n", "incorrect number");
      invalid_model("const w 1 1 1 2\noutput x\n", "incorrect number");
      invalid_model("const w 1 1 NaN\noutput x\n", "must be finite");
      invalid_model("const w 0 1\noutput x\n", "must be positive");
      invalid_model("const w 2 1 1 2\nnode MatMul y x w\noutput y\n", "MatMul shape mismatch");
      invalid_model("const b 2 3 1 2 3 4 5 6\nnode Add y x b\noutput y\n",
                    "Add shape mismatch");
      invalid_model("node Softmax y x\noutput y\n", "unsupported operation");
      invalid_model("output x extra\n", "unexpected token");
      invalid_model("output absent\n", "unknown tensor");

      const auto huge_rows{std::vector<float>{}.max_size() / 2 + 1};
      const auto overflow{fixtures.write(
        "overflow.model", "inferforge-model 1\ninput x " + std::to_string(huge_rows) +
        " 1\nconst w 1 2 1 1\nnode MatMul y x w\noutput y\n")};
      expectError([&]
      {
        loadModel(overflow);
      }, "tensor size overflow");

      const auto malformed_input{fixtures.write("bad.input", "inferforge-tensor 1\n2 2\n1 2")};
      expectError([&]
      {
        loadTensor(malformed_input);
      }, "incorrect number");

      const auto invalid_tree{[&](std::string_view nodes, std::string_view error)
      {
        const auto path{fixtures.write("bad.tree", "inferforge-tree 1\n" + std::string{nodes})};
        expectError([&]
        {
          OptimizerTree::load(path);
        }, error);
      }};
      invalid_tree("3\nsplit M 2 0 2\nleaf fused\nleaf separate\n", "child transition");
      invalid_tree("3\nsplit M 2 1 3\nleaf fused\nleaf separate\n", "child transition");
      invalid_tree("3\nsplit M 2 1 1\nleaf fused\nleaf separate\n", "child transition");
      invalid_tree("2\nleaf fused\nleaf separate\n", "unreachable");
      invalid_tree("3\nsplit X 2 1 2\nleaf fused\nleaf separate\n", "unknown tree feature");
      invalid_tree("1\nleaf\n", "unexpected end");
      invalid_tree("1\nleaf fused\nextra\n", "trailing data");
    }
  }  // namespace
}  // namespace inferforge

int main(int argc, char** argv)
{
  using namespace inferforge;

  try
  {
    check(argc == 2, "expected examples directory");
    const FixtureDirectory fixtures{};
    testKernels();
    testDemo(argv[1]);
    testFusion(fixtures);
    testEquivalence();
    testInvalidFiles(fixtures);
    std::cout << "Engine tests passed\n";
    return 0;
  }
  catch(const std::exception& error)
  {
    std::cerr << "Test failure: " << error.what() << '\n';
    return 1;
  }
}
