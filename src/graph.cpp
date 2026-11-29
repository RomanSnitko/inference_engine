#include "graph.hpp"
#include "text_format.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace inferforge
{
  namespace
  {
    std::string readToken(std::istream& line, const char* field)
    {
      std::string token{};

      if(!(line >> token))
      {
        throw std::runtime_error(std::string{"missing "} + field);
      }

      return token;
    }

    void requireEnd(std::istream& line)
    {
      std::string extra{};

      if(line >> extra)
      {
        throw std::runtime_error("unexpected token: " + extra);
      }
    }

    Shape readShape(std::istream& line)
    {
      const Shape shape{
        parseNumber<std::size_t>(readToken(line, "rows"), "rows"),
        parseNumber<std::size_t>(readToken(line, "columns"), "columns")
      };
      shape.elements();
      return shape;
    }

    Tensor readValues(std::istream& input, Shape shape)
    {
      std::vector<float> values{};
      std::string token{};
      const std::size_t count{shape.elements()};

      while(values.size() < count && input >> token)
      {
        values.push_back(parseFloat(token));
      }

      if(values.size() != count || input >> token)
      {
        throw std::runtime_error("incorrect number of tensor values");
      }

      return Tensor{shape, std::move(values)};
    }

    Op parseOp(const std::string& name)
    {
      if(name == "MatMul")
      {
        return Op::MatMul;
      }

      if(name == "Add")
      {
        return Op::Add;
      }

      if(name == "ReLU")
      {
        return Op::Relu;
      }

      throw std::runtime_error("unsupported operation: " + name);
    }

    Shape inferShape(Op op, Shape left, Shape right)
    {
      switch(op)
      {
        case Op::MatMul:
          if(left.cols != right.rows)
          {
            throw std::runtime_error("MatMul shape mismatch: left columns must equal right rows");
          }

          return {left.rows, right.cols};

        case Op::Add:
          if(right != Shape{1, left.cols})
          {
            throw std::runtime_error("Add shape mismatch: bias must be [1, left columns]");
          }

          return left;

        case Op::Relu:
          return left;
      }

      throw std::logic_error("invalid operation");
    }
  }  // namespace

  const char* opName(Op op)
  {
    switch(op)
    {
      case Op::MatMul:
        return "MatMul";
      case Op::Add:
        return "Add";
      case Op::Relu:
        return "ReLU";
    }

    throw std::logic_error("invalid operation");
  }

  Graph loadModel(const std::filesystem::path& path)
  {
    std::ifstream file{path};

    if(!file)
    {
      throw std::runtime_error("cannot open model: " + path.string());
    }

    Graph graph{};
    std::unordered_map<std::string, std::size_t> ids{};
    const auto define{[&](Value value)
    {
      const std::size_t index{graph.values.size()};

      if(!ids.emplace(value.name, index).second)
      {
        throw std::runtime_error("duplicate definition: " + value.name);
      }

      value.shape.elements();
      graph.values.push_back(std::move(value));
      return index;
    }};
    const auto resolve{[&](const std::string& name)
    {
      const auto definition{ids.find(name)};

      if(definition == ids.end())
      {
        throw std::runtime_error("unknown tensor or forward reference: " + name);
      }

      return definition->second;
    }};

    std::size_t line_number{};
    bool header{};
    bool has_input{};
    bool has_output{};
    std::string text{};

    try
    {
      while(std::getline(file, text))
      {
        ++line_number;
        text = text.substr(0, text.find('#'));
        std::istringstream line{text};
        std::string directive{};

        if(!(line >> directive))
        {
          continue;
        }

        if(!header)
        {
          if(directive != "inferforge-model" || readToken(line, "version") != "1")
          {
            throw std::runtime_error("expected inferforge-model 1");
          }

          header = true;
        }
        else if(has_output)
        {
          throw std::runtime_error("output must be the last declaration");
        }
        else if(directive == "input")
        {
          if(has_input)
          {
            throw std::runtime_error("model must declare exactly one input");
          }

          const std::string name{readToken(line, "input name")};
          graph.input = define({name, readShape(line), std::nullopt});
          has_input = true;
        }
        else if(directive == "const")
        {
          const std::string name{readToken(line, "constant name")};
          const Shape shape{readShape(line)};
          define({name, shape, readValues(line, shape)});
        }
        else if(directive == "node")
        {
          const Op op{parseOp(readToken(line, "operation"))};
          const std::string name{readToken(line, "result name")};
          const std::size_t left{resolve(readToken(line, "first operand"))};
          const std::size_t right{op == Op::Relu ? left :
            resolve(readToken(line, "second operand"))};
          const Shape shape{inferShape(op, graph.values[left].shape, graph.values[right].shape)};
          const std::size_t output{define({name, shape, std::nullopt})};
          graph.nodes.push_back({op, left, right, output});
        }
        else if(directive == "output")
        {
          graph.output = resolve(readToken(line, "output name"));
          has_output = true;
        }
        else
        {
          throw std::runtime_error("unsupported declaration: " + directive);
        }

        requireEnd(line);
      }

      if(file.bad() || !header || !has_input || !has_output)
      {
        throw std::runtime_error("expected a readable model with header, input and output");
      }
    }
    catch(const std::exception& error)
    {
      throw std::runtime_error(path.string() + ":" + std::to_string(line_number) + ": " +
                               error.what());
    }

    return graph;
  }

  Tensor loadTensor(const std::filesystem::path& path)
  {
    std::ifstream file{path};

    try
    {
      if(!file)
      {
        throw std::runtime_error("cannot open tensor");
      }

      if(readToken(file, "tensor header") != "inferforge-tensor" ||
         readToken(file, "version") != "1")
      {
        throw std::runtime_error("expected inferforge-tensor 1");
      }

      Tensor tensor{readValues(file, readShape(file))};

      if(file.bad())
      {
        throw std::runtime_error("error reading tensor");
      }

      return tensor;
    }
    catch(const std::exception& error)
    {
      throw std::runtime_error(path.string() + ": " + error.what());
    }
  }
}  // namespace inferforge
