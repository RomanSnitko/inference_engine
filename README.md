# InferForge Studio

Inference runtime для нейросетей на C++, с явным разделением на этапы компиляции графа (shape inference, optimization passes, memory planning) и этап исполнения (multi-threaded CPU executor), плюс встроенный профилировщик с экспортом трейсов в формате Chrome Tracing.

**Статус:** в разработке. Целевая платформа: CPU, x86-64, AVX2. Точность: FP32 (INT8 quantization — планируется).

---

## Содержание

- [Архитектура](#архитектура)
- [Граф зависимостей модулей](#граф-зависимостей-модулей)
- [Пайплайн исполнения](#пайплайн-исполнения)
- [Модули](#модули)
- [Модель памяти](#модель-памяти)
- [Формат весов](#формат-весов)
- [Технологический стек](#технологический-стек)
- [Сборка и тесты](#сборка-и-тесты)
- [Roadmap](#roadmap)

---

## Архитектура

Движок построен по классической compiler-style архитектуре: модель сначала превращается в промежуточное представление (граф), которое проходит через последовательность independent optimization passes, затем компилируется в memory-план, и только после этого исполняется.

```mermaid
flowchart TB
    subgraph INPUT["Входные данные"]
        WEIGHTS[("Файл весов\n(custom binary / ONNX)")]
    end

    subgraph FRONTEND["Frontend"]
        IO["io\nParsing + Graph construction"]
    end

    subgraph MIDDLEEND["Middle-end"]
        GRAPH["graph\nDAG representation\nShape inference"]
        PASSES["passes\nOperator fusion\nConstant folding\nDead code elimination"]
        MEMPLAN["memory::MemoryPlanner\nTensor lifetime analysis\nBuffer reuse"]
    end

    subgraph BACKEND["Backend"]
        EXECUTOR["executor\nTopological scheduling\nThread pool dispatch"]
        KERNELS["kernels\nOperator implementations\nNaive + SIMD variants"]
        MEMORY["memory::Allocators\nArenaAllocator\nPersistentAllocator"]
    end

    subgraph OBSERVABILITY["Observability"]
        PROFILER["profiler\nInstrumentation\nChrome Trace export"]
    end

    subgraph OUTPUT["Выход"]
        LOGITS[("Logits / Generated tokens")]
        TRACE[("trace.json")]
    end

    WEIGHTS --> IO --> GRAPH
    GRAPH --> PASSES --> MEMPLAN
    MEMPLAN --> EXECUTOR
    EXECUTOR <--> KERNELS
    EXECUTOR <--> MEMORY
    EXECUTOR --> PROFILER
    EXECUTOR --> LOGITS
    PROFILER --> TRACE

    classDef frontend fill:#2d3748,stroke:#718096,color:#e2e8f0
    classDef middleend fill:#2c5282,stroke:#63b3ed,color:#e2e8f0
    classDef backend fill:#276749,stroke:#68d391,color:#e2e8f0
    classDef obs fill:#744210,stroke:#f6ad55,color:#e2e8f0
    classDef io fill:#4a5568,stroke:#a0aec0,color:#e2e8f0

    class IO frontend
    class GRAPH,PASSES,MEMPLAN middleend
    class EXECUTOR,KERNELS,MEMORY backend
    class PROFILER obs
    class WEIGHTS,LOGITS,TRACE io
```

---

## Граф зависимостей модулей

Каждый модуль — отдельный CMake-таргет (статическая библиотека). Зависимости строго однонаправленные, циклов нет — это гарантируется структурой build-системы, а не соглашением.

```mermaid
flowchart BT
    tensor["tensor"]
    graph["graph"]
    kernels["kernels"]
    memory["memory"]
    passes["passes"]
    executor["executor"]
    io["io"]
    profiler["profiler"]

    graph --> tensor
    kernels --> tensor
    memory --> tensor
    passes --> graph
    executor --> graph
    executor --> kernels
    executor --> memory
    executor --> passes
    io --> tensor
    io --> graph
    profiler --> executor

    classDef l0 fill:#1a202c,stroke:#4a5568,color:#e2e8f0
    class tensor l0
```

| Уровень | Модули | Может зависеть от |
|---|---|---|
| L0 | `tensor` | — |
| L1 | `graph`, `kernels`, `memory` | `tensor` |
| L2 | `passes` | `graph` |
| L3 | `executor`, `io` | L0–L2 (`executor`: `graph`, `kernels`, `memory`, `passes`; `io`: `tensor`, `graph`) |
| L4 | `profiler` | `executor` |

---

## Пайплайн исполнения

Последовательность вызовов при запуске инференса на одном входе, от чтения файла весов до получения логитов.

```mermaid
sequenceDiagram
    participant User
    participant IO as io
    participant Graph as graph
    participant Passes as passes
    participant Planner as memory::MemoryPlanner
    participant Executor as executor
    participant Kernels as kernels
    participant Alloc as memory::Allocator
    participant Profiler as profiler

    User->>IO: LoadModel(path)
    IO->>Graph: BuildGraph(weights)
    Graph-->>IO: Graph (unoptimized)
    IO-->>User: Graph

    User->>Passes: Optimize(graph)
    Passes->>Passes: FuseOps() / ConstantFold() / DCE()
    Passes-->>User: Graph (optimized)

    User->>Planner: Plan(graph)
    Planner->>Planner: LifetimeAnalysis() + IntervalScheduling()
    Planner-->>User: MemoryPlan (tensor -> offset)

    User->>Executor: Execute(graph, plan, inputs)
    Executor->>Alloc: Allocate(activations)
    loop для каждого узла в topological order
        Executor->>Kernels: op.Compute(inputs, output)
        Kernels-->>Executor: output tensor
        Executor->>Profiler: RecordEvent(op_name, duration)
    end
    Executor->>Alloc: Reset()
    Executor-->>User: output logits

    User->>Profiler: ExportTrace("trace.json")
```

---

## Модули

| Модуль | Ответственность | Тестовая стратегия |
|---|---|---|
| `tensor` | Хранение данных: raw buffer, shape, strides, dtype. Владеющие тензоры и views. | Unit: индексация, view-семантика, move-семантика. |
| `graph` | DAG-представление модели: узлы, рёбра, shape inference, топологическая сортировка. | Unit: корректность топологической сортировки, обнаружение некорректных ссылок. |
| `kernels` | Реализации операторов: `MatMul`, `Add`, `LayerNorm`, `Softmax`, `GELU`, `Embedding`, `Transpose`, `Reshape`. Naive и SIMD-варианты за одним интерфейсом. | Unit: числовое сравнение с PyTorch reference (tolerance 1e-4). |
| `memory` | `ArenaAllocator` (bump allocator для активаций), `PersistentAllocator` (веса, KV-cache), `MemoryPlanner` (interval scheduling для reuse буферов). | Unit: изолированно от графа — синтетические lifetime-интервалы. |
| `passes` | Graph-to-graph трансформации: operator fusion, constant folding, dead code elimination. | Unit: сравнение "граф до / граф после" + инвариантность численного результата. |
| `executor` | Обход графа в topological order, dispatch операторов, thread pool, интеграция с `memory` и `passes`. | Integration: полный forward pass против PyTorch reference; correctness под многопоточностью (детерминированность результата независимо от числа потоков). |
| `io` | Парсинг custom binary формата весов (и, в перспективе, ONNX subset), построение `Graph`. | Unit: round-trip сериализация/десериализация, обработка повреждённых файлов. |
| `profiler` | Instrumentation-профилирование: тайминги операторов, экспорт в Chrome Trace Event Format. | Unit: полнота трейса (все узлы графа представлены), консистентность суммарного времени. |

---

## Модель памяти

Две области аллокации с принципиально разным временем жизни данных.

```mermaid
flowchart LR
    subgraph PERSISTENT["PersistentAllocator — lifetime = сессия"]
        direction TB
        W["Веса модели\n(load-once, immutable)"]
        KV["KV-cache\n(pre-allocated: max_seq_len)"]
    end

    subgraph ARENA["ArenaAllocator — lifetime = один forward pass"]
        direction TB
        A1["Activation buffer 1"]
        A2["Activation buffer 2"]
        A3["Activation buffer N"]
        RESET["Reset() после каждого прогона"]
        A1 -.-> RESET
        A2 -.-> RESET
        A3 -.-> RESET
    end

    PLANNER["MemoryPlanner\nInterval scheduling:\nнепересекающиеся lifetime -> общий offset"]
    PLANNER -.вычисляет offsets заранее.-> ARENA
```

`MemoryPlanner` выполняется один раз на этапе компиляции графа (не в рантайме) — это статический анализ времён жизни тензоров, аналогичный register allocation в компиляторах.

---

## Формат весов

Custom binary формат для этапа MVP (до подключения ONNX subset):

```
[header]
  magic: uint32           // 0x494E4652 ("INFR")
  version: uint32
  num_tensors: uint32

[per tensor, repeated num_tensors times]
  name_len: uint32
  name: char[name_len]
  dtype: uint8            // enum: FP32 = 0, ...
  ndim: uint32
  shape: int64[ndim]
  data: raw bytes         // row-major, size = product(shape) * sizeof(dtype)
```

---

## Технологический стек

| Категория | Выбор |
|---|---|
| Язык | C++20 |
| Сборка | CMake ≥ 3.20 |
| Тесты | GoogleTest (via `FetchContent`) |
| Бенчмарки | Google Benchmark (via `FetchContent`) |
| SIMD | AVX2 intrinsics |
| Sanitizers | ASan, UBSan, TSan (взаимоисключающие сборочные конфигурации) |
| Формат трейсов | Chrome Trace Event Format (JSON) |
| Экспорт весов | Python-скрипты (`tools/export_weights`), PyTorch как источник reference-значений для тестов |

---

## Сборка и тесты

```bash
# Обычная сборка
cmake -B build -DBUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure

# Сборка с AddressSanitizer
cmake -B build-asan -DENABLE_ASAN=ON
cmake --build build-asan
ctest --test-dir build-asan

# Бенчмарки
cmake -B build-bench -DBUILD_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench
./build-bench/benchmarks/inferforge_bench
```

---

## Roadmap

- [x] Этап 0 — окружение: CMake-скелет, sanitizers, тестовая инфраструктура
- [ ] Этап 1 — `tensor` + `graph` + 8 базовых операторов, сверка с PyTorch
- [ ] Этап 2 — naive single-threaded `executor`, end-to-end прогон одного transformer-блока
- [ ] Этап 3 — `memory`: `ArenaAllocator`, `PersistentAllocator`, `MemoryPlanner`
- [ ] Этап 4 — SIMD-ядра (AVX2 GEMM), operator fusion passes
- [ ] Этап 5 — thread pool, параллельный `executor`
- [ ] Этап 6 — KV-cache, авторегрессивная генерация
- [ ] Этап 7 — `profiler`, Chrome Trace export, сравнение с PyTorch baseline

Целевая модель для MVP: GPT-2 (124M, 12 слоёв), веса экспортируются из HuggingFace `transformers` в custom binary формат.
