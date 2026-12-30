# qsim-omp

[Source Code](https://github.com/MS70766/QSim) | [Tags](https://github.com/MS70766/QSim/tags) | [Author: MS70766](https://github.com/MS70766)

`qsim-omp` is a zero-dependency C++17 state-vector quantum circuit simulator accelerated with OpenMP. It models exact double-precision complex amplitudes for an `N`-qubit register (`2^N` amplitudes, `16 * 2^N` bytes), executes single- and two-qubit unitary gates, performs reproducible measurement sampling, and includes a warmup-aware strong-scaling benchmark harness with RFC 4180-safe CSV export.

The project is built as a clean command-line tool and reusable library (`qsim_core`) with strict input validation, lock-free atomic telemetry, no manual mutexes, and automated CTest coverage.

## What This Project Does

A classical state-vector simulator tracks the probability amplitude of every basis state in an `N`-qubit quantum register simultaneously:

- **1 qubit**: `2` complex amplitudes (`32 B`) for `|0>` and `|1>`
- **2 qubits (Bell state)**: `4` amplitudes (`64 B`) for `|00>`, `|01>`, `|10>`, `|11>`
- **18 qubits**: `262,144` amplitudes (`4.00 MiB`)
- **22 qubits**: `4,194,304` amplitudes (`64.00 MiB`)

When you apply a quantum gate, `qsim-omp` updates pairs of amplitudes in place using bitwise indexing and OpenMP thread teams (when the circuit is large enough to benefit). When you measure the register, it builds a normalized cumulative distribution function (CDF) and draws `shots` samples according to the Born rule (`|amplitude|^2`).

## How It Works

### Execution Flow

```text
qsim-omp.exe [CLI flags]
   |
   |-- 1. parse_cli() (src/main.cpp)
   |      Validates flags, rejects empty/invalid/negative/mismatched arguments,
   |      and validates --csv paths before running any benchmark.
   |
   |-- 2. QSimRuntime::instance()
   |      Thread-safe Meyers' singleton with lock-free std::atomic<std::uint64_t>
   |      counters (no manual mutex) tracking state lifecycle, bytes, and errors.
   |
   |-- 3. Mode execution:
   |      |-- --mode bell / ghz
   |      |     Allocates StateVector (scoped so memory frees before telemetry)
   |      |       -> Applies gates via Gates (OpenMP auto-enables at >= 18 qubits,
   |      |          or whenever --exec par is explicitly requested)
   |      |       -> Builds CDF once & samples shots (per-thread mt19937_64 in parallel)
   |      |       -> Prints frequency-sorted outcomes + optional UTC timestamp
   |      |
   |      `-- --mode bench (default)
   |            Allocates one StateVector per qubit count outside timed loops
   |              -> Runs warmup passes, then steady_clock measured runs
   |              -> Writes O(1) post-timer checksum to a thread_local volatile sink
   |              -> Prints aligned scaling table & optional escaped CSV export
   |
   `-- 4. print_telemetry()
          Prints runtime counters (Active Instances : 0, Bytes In Use : 0 B) and exits 0.
```

### Module Breakdown

| Module | Files | Responsibility |
| :--- | :--- | :--- |
| **Runtime & Telemetry** | `include/qsim/QSimRuntime.hpp`, `src/QSimRuntime.cpp` | Meyers' singleton (private constructor/destructor, deleted copy/move), lock-free atomic counters, label trimming/lowercasing, human-readable byte formatting, and thread-safe ISO-8601 UTC timestamps (`gmtime_s` / `gmtime_r`). |
| **State Storage** | `include/qsim/StateVector.hpp`, `src/StateVector.cpp` | Owns the contiguous `std::complex<double>` buffer (Rule of Five), enforces RAM/qubit safety limits (default cap `26` qubits = `1 GiB`), checks normalization, and formats big-endian basis labels (`\|01>`, `01`, `0b01`). |
| **Adaptive Parallelism** | `include/qsim/ParallelConfig.hpp`, `src/ParallelConfig.cpp` | Implements `auto`, `sequential`, and `parallel` modes. `auto` stays sequential below `18` qubits (or `10,000` shots) to avoid OpenMP fork/join overhead on small workloads and checks `omp_in_parallel()` to avoid nested oversubscription. |
| **Quantum Gate Kernels** | `include/qsim/Gates.hpp`, `src/Gates.cpp` | Stateless kernels for `X`, `Y`, `Z`, `H`, `RZ(theta)`, `CNOT`, and `CZ`, plus `prepare_bell_state()`, `prepare_ghz_state()`, and optional atomic operation receipts. |
| **Measurement Sampling** | `include/qsim/Measurements.hpp`, `src/Measurements.cpp` | Builds a normalized CDF once using `std::norm()` and samples each shot in `O(N)` with `std::upper_bound`. Uses a dense L1/L2-friendly histogram up to `12` qubits (`4,096` states) and a sparse `std::map` above `12` qubits. |
| **Benchmark Harness** | `include/qsim/Benchmark.hpp`, `src/Benchmark.cpp` | Runs `hadamard_sweep`, `entangle_chain`, or `mixed_layer` across sorted/deduplicated qubit and thread lists, reporting median/min/max latency, speedup (`T1 / Tp`), parallel efficiency, and RFC 4180-safe CSV output. |
| **CLI Entry Point** | `src/main.cpp` | Strict integer/list parsing, mode-flag compatibility checks, fail-fast CSV path validation, and scoped cleanup before printing telemetry. |

### Key Implementation Details

- **Two-case single-qubit OpenMP split (`Gates.cpp`)**: When a gate produces enough independent blocks (`num_blocks >= threads`), threads split outer blocks for contiguous cache access. For high-index qubits (where only one or a few giant blocks exist), threads split inner offsets so all cores stay utilized.
- **Branch-free gate optimizations (`Gates.cpp`)**: `apply_z` skips untouched `|0>` entries, `apply_cz` touches only the `1/4` of states where both qubits are `1`, `apply_rz` precomputes `cos/sin` and returns early on `theta == 0.0` (after validation), and `insert_two_zero_bits` maps pair indices directly without inner `if` branches.
- **Thread-safe sampling without shared state (`Measurements.cpp`)**: Parallel multi-shot sampling gives each worker its own stack-local `std::mt19937_64` RNG (seeded from `(base_seed, worker_id)`), its own output map, and its own `std::exception_ptr` slot so exceptions are rethrown cleanly after the OpenMP team joins. Results are reproducible for a fixed seed and thread count.
- **Lock-free concurrency & validation**: Zero manual `std::mutex`, `std::lock_guard`, or `std::unique_lock` calls appear in the library or CLI. All telemetry and ID counters use `std::atomic<std::uint64_t>` (checked with `is_lock_free()` at test time), and `g_checksum_sink` in `Benchmark.cpp` is `thread_local volatile double` to prevent data races during concurrent benchmark calls. Explicit `const char*` overloads catch `nullptr` before `std::string_view` creation, and failed calls validate before mutating state or burning IDs.
- **Safe CSV export (`Benchmark.cpp`)**: Escapes commas/quotes/newlines per RFC 4180, prefixes spreadsheet formula triggers (`=`, `+`, `-`, `@`) with `'`, creates missing parent directories, and rejects empty, whitespace-only, control-character, or directory paths.

## Repository Layout

```text
QSim-OMP/
|-- CMakeLists.txt
|-- .gitattributes
|-- include/qsim/
|   |-- QSimRuntime.hpp
|   |-- StateVector.hpp
|   |-- ParallelConfig.hpp
|   |-- Gates.hpp
|   |-- Measurements.hpp
|   `-- Benchmark.hpp
|-- src/
|   |-- QSimRuntime.cpp
|   |-- StateVector.cpp
|   |-- ParallelConfig.cpp
|   |-- Gates.cpp
|   |-- Measurements.cpp
|   |-- Benchmark.cpp
|   `-- main.cpp
|-- tests/
|   `-- test_simulator.cpp
`-- benchmarks/           (generated *.csv files are git-ignored)
```

## Build and Test

Prerequisites: CMake 3.20+, Ninja (or another supported generator), and a C++17 compiler with OpenMP support. On Windows, the project is built and tested with MSYS2 UCRT64 (`g++`, OpenMP, CMake, Ninja).

```powershell
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"
cmake -B build -G "Ninja" -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON `
    -DCMAKE_CXX_COMPILER="C:/msys64/ucrt64/bin/g++.exe"
cmake --build build
ctest --test-dir build --output-on-failure -V
```

Linux and macOS use the same CMake commands without the MSYS2 `PATH` or compiler override (macOS requires LLVM `libomp` if building with Apple Clang).

CTest runs 4 zero-dependency checks (`4/4` passing): `qsim_unit_tests` (46 unit assertions covering singletons, lock-free atomics, gate math, CDF sampling, adaptive thresholds, sequential-vs-parallel equivalence, nested OpenMP fallback, CSV export/escaping, concurrency, exception paths, and zero-leak cleanup), `qsim_cli_help`, `qsim_cli_bell`, and `qsim_cli_ghz`.

## CLI Usage

```powershell
# Print usage and examples
.\build\qsim-omp.exe --help

# Default strong-scaling Hadamard sweep (exports benchmarks/results.csv)
.\build\qsim-omp.exe

# Deterministic 2-qubit Bell state sampling
.\build\qsim-omp.exe --mode bell --shots 2000 --seed 42

# 4-qubit GHZ state with binary prefixes forced across 4 OpenMP threads
.\build\qsim-omp.exe --mode ghz --qubits 4 --shots 2000 --seed 42 --format 0b --exec par --threads 4

# Custom mixed_layer benchmark without writing a CSV file
.\build\qsim-omp.exe --mode bench --circuit mixed_layer --qubits 10,14,18,20 --warmups 2 --runs 7 --no-csv
```

### Supported Flags

| Option | Default | Mode | Description |
| :--- | :--- | :--- | :--- |
| `-h`, `--help` | - | Any | Print help text and exit |
| `--mode <bell\|ghz\|bench>` | `bench` | Any | Select Bell demo, GHZ demo, or scaling benchmark |
| `--no-timestamp` | timestamps on | Any | Omit ISO-8601 UTC timestamps from reports |
| `--qubits <N>` or `<N1,N2,...>` | `2` / `3` / `10,14,18,20,22` | Any | Single register size (`bell`/`ghz`) or list (`bench`) |
| `--threads <T>` or `<T1,T2,...>` | `0` (auto) / hardware ladder | Any | Thread count (`0..1024` in `bell`/`ghz`, `1..1024` in `bench`) |
| `--exec <auto\|seq\|par>` | `auto` | `bell`, `ghz` | Execution policy override |
| `--shots <N>` | `2000` | `bell`, `ghz` | Measurement shot count (`1..100000000`) |
| `--seed <U>` | unseeded | `bell`, `ghz` | Deterministic 64-bit RNG seed |
| `--format <ket\|bitstring\|0b>` | `ket` | `bell`, `ghz` | Basis-state output format |
| `--circuit <name>` | `hadamard_sweep` | `bench` | `hadamard_sweep`, `entangle_chain`, or `mixed_layer` |
| `--warmups <N>` | `1` | `bench` | Warmup iterations per `(qubits, threads)` point |
| `--runs <N>` | `3` | `bench` | Measured iterations per point (median reported) |
| `--max-qubits <N>` | `22` | `bench` | Safety ceiling for benchmark allocations |
| `--csv <path>` / `--no-csv` | `benchmarks/results.csv` | `bench` | Set CSV output path (validated upfront) or disable export |

Mismatched flags (such as `--shots` in `bench` mode or `--no-csv` in `bell` mode) and invalid paths/values fail immediately with exit code `1`.

## Strong-Scaling Benchmark Results

Measured on a 16-hardware-thread Windows host compiled as a Release build with MSYS2 UCRT64 `g++` and OpenMP enabled (`1` warmup, `3` measured runs, median reported, `hadamard_sweep`, UTC `2026-12-26T19:33:38Z`):

| Qubits | State Size | Threads | Mode | Median (ms) | Min-Max (ms) | Speedup vs 1T | Efficiency |
| ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 10 | 16.00 KiB | 1 | sequential | 0.0036 | 0.0036-0.0037 | 1.00x | 100.0% |
| 10 | 16.00 KiB | 2 | parallel | 0.2498 | 0.2203-0.3029 | 0.01x | 0.7% |
| 10 | 16.00 KiB | 4 | parallel | 0.3601 | 0.3594-0.3609 | 0.01x | 0.2% |
| 10 | 16.00 KiB | 8 | parallel | 0.7023 | 0.6517-0.7025 | 0.01x | 0.1% |
| 10 | 16.00 KiB | 16 | parallel | 1.7531 | 1.5987-2.1598 | 0.00x | 0.0% |
| 14 | 256.00 KiB | 1 | sequential | 0.0664 | 0.0664-0.0668 | 1.00x | 100.0% |
| 14 | 256.00 KiB | 2 | parallel | 0.4587 | 0.3231-0.4828 | 0.14x | 7.2% |
| 14 | 256.00 KiB | 4 | parallel | 0.6045 | 0.5897-0.6746 | 0.11x | 2.7% |
| 14 | 256.00 KiB | 8 | parallel | 1.1275 | 0.9262-1.2141 | 0.06x | 0.7% |
| 14 | 256.00 KiB | 16 | parallel | 2.1515 | 2.0695-2.1829 | 0.03x | 0.2% |
| 18 | 4.00 MiB | 1 | sequential | 1.4850 | 1.4307-1.5307 | 1.00x | 100.0% |
| 18 | 4.00 MiB | 2 | parallel | 1.8063 | 1.7836-1.9779 | 0.82x | 41.1% |
| 18 | 4.00 MiB | 4 | parallel | 1.4169 | 1.3926-1.4559 | 1.05x | 26.2% |
| 18 | 4.00 MiB | 8 | parallel | 1.6247 | 1.4970-1.7291 | 0.91x | 11.4% |
| 18 | 4.00 MiB | 16 | parallel | 2.7267 | 2.6517-2.8678 | 0.54x | 3.4% |
| 20 | 16.00 MiB | 1 | sequential | 20.1403 | 12.9956-29.8481 | 1.00x | 100.0% |
| 20 | 16.00 MiB | 2 | parallel | 14.5582 | 12.5405-16.0939 | 1.38x | 69.2% |
| 20 | 16.00 MiB | 4 | parallel | 8.3753 | 8.0417-8.8446 | 2.40x | 60.1% |
| 20 | 16.00 MiB | 8 | parallel | 6.6999 | 6.0596-6.7495 | 3.01x | 37.6% |
| 20 | 16.00 MiB | 16 | parallel | 11.4732 | 8.6464-11.7044 | 1.76x | 11.0% |
| 22 | 64.00 MiB | 1 | sequential | 119.8972 | 118.1382-124.9538 | 1.00x | 100.0% |
| 22 | 64.00 MiB | 2 | parallel | 87.4266 | 81.6718-88.1936 | 1.37x | 68.6% |
| 22 | 64.00 MiB | 4 | parallel | 75.5519 | 74.2085-78.4748 | 1.59x | 39.7% |
| 22 | 64.00 MiB | 8 | parallel | 76.1084 | 74.3234-81.7978 | 1.58x | 19.7% |
| 22 | 64.00 MiB | 16 | parallel | 77.7439 | 77.4604-87.4706 | 1.54x | 9.6% |

### Performance Takeaways

1. **Thread-launch crossover (`18` qubits)**: At 10 and 14 qubits (`16 KiB` and `256 KiB`), OpenMP fork/join overhead dominates runtime (`0.00x` to `0.14x`). Break-even appears around 18 qubits (`4.00 MiB`), which is why `kDefaultParallelThresholdQubits` is set to `18` in `auto` mode.
2. **Memory-bandwidth plateau (`22` qubits)**: Each Hadamard pair reads `32 B` and writes `32 B` (`64 B` total) for `8` FP64 arithmetic operations (`0.125 FLOP/byte` arithmetic intensity). Assuming one read and one write pass per gate across 22 gates (`~2.953 GB` total traffic), effective bandwidth rises from `~24.6 GB/s` (1 thread) to `~39.1 GB/s` (4 threads) and then flattens at `~38.8 GB/s` (8 threads) and `~38.0 GB/s` (16 threads) once RAM bandwidth typically saturates.
3. **Variance across runs**: In the Dec 26 sweep above, the 20-qubit 1-thread baseline spanned `12.9956-29.8481 ms`, likely due to background OS scheduling or CPU clock scaling (comparing 8T against the fastest 1T sample gives `~1.94x` rather than `3.01x`). A later Dec 27 `hadamard_sweep` (`2026-12-27T19:50:43Z`) showed tighter 20-qubit 1T variance (`21.9141-22.5210 ms`, reaching `9.8125 ms` / `2.25x` at 16T) and `22` qubits moving from `107.1989 ms` (1T) to `90.6101 ms` (8T, `1.18x`), while `mixed_layer` at `18` qubits reached `1.60x` at 4T (`12.6148 ms` to `7.8713 ms`). Use `--warmups 2 --runs 7` on an idle host for tighter measurements.

## Limitations and Possible Extensions

- **Exponential RAM growth**: Full state-vector simulation requires `O(2^N)` memory; safety caps (`26` qubits = `1 GiB` for `StateVector`, `22` qubits = `64 MiB` for benchmarks) guard against accidental OOM crashes.
- **Relaxed telemetry**: Independent `std::memory_order_relaxed` atomics avoid locking overhead, so concurrent snapshots can briefly show staggered values across separate fields.
- **Post-v1.0.0 technical extensions**: Gate fusion (merging consecutive single-qubit gates into fewer RAM passes to raise arithmetic intensity), explicit SIMD (`AVX2`), MPI distributed state partitioning, persisting `MeasurementFormat` on `MeasurementResult`, atomic temp-file CSV renaming, scientific-precision CSV checksums for 24+ qubits, and reducing OpenMP barriers inside upper-qubit Case B loops.

## Repository

Source repository: [MS70766/QSim on GitHub](https://github.com/MS70766/QSim) | Tags: [MS70766/QSim/tags](https://github.com/MS70766/QSim/tags)
