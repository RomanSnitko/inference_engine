#include "optimizer.hpp"
#include "text_format.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace inferforge
{
  namespace
  {
    std::string readToken(std::istream& file)
    {
      std::string token{};

      if(!(file >> token))
      {
        throw std::runtime_error("unexpected end of optimizer tree");
      }

      return token;
    }

    std::size_t readIndex(std::istream& file, const char* field)
    {
      return parseNumber<std::size_t>(readToken(file), field);
    }
  }  // namespace

  const char* strategyName(Strategy strategy)
  {
    return strategy == Strategy::Fused ? "fused" : "separate";
  }

  OptimizerTree OptimizerTree::load(const std::filesystem::path& path)
  {
    std::ifstream file{path};

    try
    {
      if(!file)
      {
        throw std::runtime_error("cannot open optimizer tree");
      }

      if(readToken(file) != "inferforge-tree" || readToken(file) != "1")
      {
        throw std::runtime_error("expected inferforge-tree 1");
      }

      const std::size_t count{readIndex(file, "node count")};

      if(count == 0 || count > 4095)
      {
        throw std::runtime_error("optimizer tree must contain 1 to 4095 nodes");
      }

      OptimizerTree tree{};
      std::vector<unsigned> parents{std::vector<unsigned>(count)};

      for(std::size_t index{}; index < count; ++index)
      {
        const std::string kind{readToken(file)};
        Node node{};

        if(kind == "leaf")
        {
          const std::string strategy{readToken(file)};

          if(strategy != "separate" && strategy != "fused")
          {
            throw std::runtime_error("invalid leaf strategy: " + strategy);
          }

          node.leaf = true;
          node.strategy = strategy == "fused" ? Strategy::Fused : Strategy::Separate;
        }
        else if(kind == "split")
        {
          const std::string feature{readToken(file)};
          const auto feature_index{std::find(feature_names.begin(), feature_names.end(),
                                             feature)};

          if(feature_index == feature_names.end())
          {
            throw std::runtime_error("unknown tree feature: " + feature);
          }

          node.branch = {
            static_cast<std::size_t>(feature_index - feature_names.begin()),
            readIndex(file, "threshold"),
            readIndex(file, "left child"),
            readIndex(file, "right child")
          };

          // Forward edges rule out cycles. Single parents rule out shared subtrees.
          for(const std::size_t child : {node.branch.left, node.branch.right})
          {
            if(child <= index || child >= count || ++parents[child] != 1)
            {
              throw std::runtime_error("invalid optimizer tree child transition");
            }
          }
        }
        else
        {
          throw std::runtime_error("unknown optimizer tree node: " + kind);
        }

        if(index != 0 && parents[index] != 1)
        {
          throw std::runtime_error("unreachable optimizer tree node");
        }

        tree.nodes_.push_back(node);
      }

      std::string extra{};

      if(file >> extra || file.bad())
      {
        throw std::runtime_error("unexpected trailing data in optimizer tree");
      }

      return tree;
    }
    catch(const std::exception& error)
    {
      throw std::runtime_error(path.string() + ": " + error.what());
    }
  }

  Strategy OptimizerTree::predict(const Features& shape, std::string* trace) const
  {
    std::size_t index{};

    while(!nodes_[index].leaf)
    {
      const Branch& branch{nodes_[index].branch};
      const std::size_t value{shape[branch.feature]};
      const bool go_left{value <= branch.threshold};

      if(trace)
      {
        *trace += feature_names[branch.feature] + std::string{"="} + std::to_string(value) +
          (go_left ? " <= " : " > ") + std::to_string(branch.threshold) + "; ";
      }

      index = go_left ? branch.left : branch.right;
    }

    const Strategy strategy{nodes_[index].strategy};

    if(trace)
    {
      *trace += strategyName(strategy);
    }

    return strategy;
  }
}  // namespace inferforge
