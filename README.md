# qsim-omp

[Source Code](https://github.com/MS70766/QSim) | [Releases & Tags](https://github.com/MS70766/QSim/tags) | [Author: MS70766](https://github.com/MS70766)

`qsim-omp` is a zero-dependency C++17 state-vector quantum circuit simulator accelerated with OpenMP. It models exact complex amplitudes for `N`-qubit registers (`2^N` double-precision complex entries), supports single- and two-qubit unitary gates, performs reproducible CDF-based measurement sampling, and includes a warmup-aware strong-scaling benchmark harness with RFC 4180-safe CSV export.

## Key Capabilities

- **Core state and runtime (`QSimRuntime`, `StateVector`)**: Enforces a thread-safe Meyers' singleton with lock-free `std::atomic<std::uint64_t>` lifecycle counters (`total_created`, `active_instances`, `bytes_in_use`, `validation_errors`), configurable RAM safety caps, Rule-of-Five ownership, case-insensitive label normalization, and ISO-8601 UTC timestamps (`gmtime_s` / `gmtime_r`).
- **Single- and two-qubit gates (`Gates`)**: Implements stateless, branch-free kernels for `X`, `Y`, `Z`, `H`, `RZ(theta)`, `CNOT`, and `CZ`, plus reusable Bell and GHZ state builders and optional atomic operation receipts. Single-qubit gates apply a two-case OpenMP decomposition (outer-block partitioning when `num_blocks >= threads`; inner-offset partitioning for high-index qubits) so cores remain utilized across all target positions.
- **Measurement sampling (`Measurements`)**: Constructs a normalized CDF once using `std::norm()` and samples each shot in `O(N)` via `std::upper_bound`. Uses an L1/L2-friendly dense histogram up to 12 qubits (`4096` states) and switches to a sparse `std::map` above 12 qubits. Parallel multi-shot sampling assigns an isolated `std::mt19937_64` RNG and output map per worker, merged after the parallel team joins.
- **Adaptive parallelism (`ParallelConfig`)**: Supports `auto`, `sequential`, and `parallel` execution modes. Default `auto` mode stays sequential below 18 qubits (or 10,000 shots) to avoid OpenMP fork/join latency on small workloads, and guards against nested OpenMP oversubscription via `omp_in_parallel()`.
- **Benchmarking and CSV export (`Benchmark`)**: Runs warmup passes prior to timing with monotonic `std::chrono::steady_clock`, allocates each `StateVector` once per register size outside timed regions, writes an `O(1)` post-timer checksum to a `volatile` sink to prevent dead-code elimination, and exports escaped CSV reports with formula-prefix neutralization.

## Repository Layout

```text
QSim-OMP/
|-- CMakeLists.txt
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

## Build and Test (Windows / MSYS2 UCRT64 + Ninja)

Prerequisites: MSYS2 UCRT64 (`g++` with OpenMP), CMake 3.20+, and Ninja.

```powershell
$env:Path = "C:\msys64\ucrt64\bin;$env:Path"
cmake -B build -G "Ninja" -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON `
    -DCMAKE_CXX_COMPILER="C:/msys64/ucrt64/bin/g++.exe"
cmake --build build
ctest --test-dir build --output-on-failure -V
```

Linux / macOS builds use the same CMake commands without the MSYS2 `PATH` override (macOS requires LLVM `libomp` if using Apple Clang).

All unit assertions (`qsim_unit_tests`) and CLI smoke tests (`qsim_cli_help`, `qsim_cli_bell`, `qsim_cli_ghz`) are registered with CTest and require no external downloads.

## CLI Usage

```powershell
.\build\qsim-omp.exe --help
```

Common workflows:

```powershell
# Default strong-scaling Hadamard sweep (exports benchmarks/results.csv)
.\build\qsim-omp.exe

# Deterministic Bell state sampling
.\build\qsim-omp.exe --mode bell --shots 4000 --seed 42

# 4-qubit GHZ state formatted with binary prefixes
.\build\qsim-omp.exe --mode ghz --qubits 4 --shots 2000 --seed 42 --format 0b

# Higher-confidence scaling sweep with 2 warmups and 7 measured runs
.\build\qsim-omp.exe --mode bench --circuit hadamard_sweep --qubits 10,14,18,20,22 --warmups 2 --runs 7 --csv benchmarks/results.csv

# Mixed gate layer sweep without writing a file
.\build\qsim-omp.exe --mode bench --circuit mixed_layer --qubits 14,18,20 --no-csv
```

Supported CLI options:

| Option | Default | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | - | Print help text and exit |
| `--mode <bell\|ghz\|bench>` | `bench` | Run Bell demo, GHZ demo, or scaling benchmark |
| `--qubits <N>` or `<N1,N2,...>` | `2` / `3` / `10,14,18,20,22` | Register size(s) |
| `--threads <T>` or `<T1,T2,...>` | `0` (auto) / hardware ladder | Thread count(s) (`1..1024`) |
| `--exec <auto\|seq\|par>` | `auto` | Execution policy for `bell`/`ghz` |
| `--shots <N>` | `2000` | Measurement shots (`1..100000000`) |
| `--seed <U>` | unseeded | Deterministic 64-bit RNG seed |
| `--format <ket\|bitstring\|0b>` | `ket` | Outcome formatting style |
| `--circuit <name>` | `hadamard_sweep` | `hadamard_sweep`, `entangle_chain`, or `mixed_layer` |
| `--warmups <N>` | `1` | Warmup runs per `(qubits, threads)` point |
| `--runs <N>` | `3` | Measured runs per point (median reported) |
| `--max-qubits <N>` | `22` | Safety ceiling for benchmark allocations |
| `--csv <path>` / `--no-csv` | `benchmarks/results.csv` | Control CSV output |
| `--no-timestamp` | enabled | Omit UTC timestamps from output reports |

## Strong-Scaling Benchmark Results (Hadamard Sweep)

Measured on a 16-hardware-thread Windows host compiled with MSYS2 UCRT64 `g++ 16.2.0` (`-O3 -DNDEBUG`, OpenMP enabled, 1 warmup, 3 measured runs, median reported, UTC `2026-12-26T19:33:38Z`):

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

### Performance Analysis

1. **Thread-launch crossover (`kDefaultParallelThresholdQubits = 18`)**: At 10 and 14 qubits (`16 KiB` and `256 KiB`), OpenMP fork/join overhead dominates compute time (`0.00x` to `0.14x`). Break-even appears at 18 qubits (`4.00 MiB`, `1.05x` at 4 threads), motivating the tuned default threshold of `18` qubits in `Auto` mode.
2. **Roofline memory-bandwidth saturation at 22 qubits (`64.00 MiB`)**: Each Hadamard pair reads 32 bytes and writes 32 bytes (64 bytes total) while performing 8 FP64 arithmetic operations, yielding an arithmetic intensity of `0.125 FLOP/byte`. Assuming one read and one write pass per gate across 22 gates (`~2.953 GB` total traffic), effective bandwidth scales from `~24.6 GB/s` (1 thread) to `~39.1 GB/s` (4 threads) and then plateaus across 8 threads (`~38.8 GB/s`) and 16 threads (`~38.0 GB/s`) once main-memory bandwidth saturates.
3. **20-qubit variance note**: The 1-thread baseline at 20 qubits spanned `12.9956-29.8481 ms`, likely due to background OS scheduling or CPU clock scaling. Comparing 8 threads (`6.6999 ms`) against the fastest 1-thread sample yields `~1.94x` rather than `3.01x` against the median. Re-running with `--warmups 2 --runs 7` on an idle host narrows this variance.

## Limitations and Possible Extensions

- **Memory scaling**: Full state-vector simulation scales as `O(2^N)` bytes (`16 * 2^N` B). The default safety cap (`26` qubits = `1 GiB` for `StateVector`, `22` qubits = `64 MiB` for benchmarks) prevents accidental out-of-memory failures.
- **Relaxed telemetry**: Counters use `std::memory_order_relaxed` on independent atomics, so concurrent snapshots may briefly observe staggered values across separate fields.
- **Next technical steps**: Gate fusion (combining consecutive single-qubit gates into one memory pass to raise arithmetic intensity), SIMD vectorization (`AVX2` intrinsics), and MPI distributed state partitioning.

## Repository

Source repository: [MS70766/QSim on GitHub](https://github.com/MS70766/QSim) | Releases/Tags: [v1.0.0](https://github.com/MS70766/QSim/tags)


- [Demo / Write-up](https://your-link-here)
