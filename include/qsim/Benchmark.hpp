#pragma once

#include "qsim/ParallelConfig.hpp"
#include "qsim/QSimRuntime.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace qsim {

// Built-in benchmark kernels for strong-scaling performance experiments.
enum class BenchmarkCircuit {
    HadamardSweep,  // H on every qubit 0..N-1 (memory-bandwidth bound)
    EntangleChain,  // H(0) followed by CNOT(q, q+1) chain (GHZ-style, requires N >= 2)
    MixedLayer      // H + RZ(0.35) layer, CNOT chain, and CZ(0, N-1) (requires N >= 2)
};

// Safety limits preventing accidental huge allocations or runaway runs.
inline constexpr std::size_t kDefaultMaxBenchmarkQubits = 22;  // 2^22 * 16 B = 64 MiB
inline constexpr std::size_t kMaxBenchmarkWarmups = 1000;
inline constexpr std::size_t kMaxBenchmarkIterations = 10000;

// Configuration bundle for scaling benchmarks.
struct BenchmarkConfig {
    std::vector<std::size_t> qubit_counts{10, 14, 18, 20, 22};
    std::vector<std::size_t> thread_counts{1, 2, 4};
    std::size_t warmup_runs{1};
    std::size_t measured_runs{3};
    BenchmarkCircuit circuit{BenchmarkCircuit::HadamardSweep};
    std::string label{"scaling_sweep"};
    std::size_t max_allowed_qubits{kDefaultMaxBenchmarkQubits};
    bool include_timestamp{true};
};

// Immutable value-copy record for one (num_qubits, threads_requested) measurement.
struct BenchmarkRow {
    std::size_t num_qubits{0};
    std::size_t state_dimension{0};
    std::uint64_t state_bytes{0};
    std::size_t threads_requested{1};
    std::size_t threads_effective{1};
    bool ran_in_parallel{false};
    double median_ms{0.0};
    double min_ms{0.0};
    double max_ms{0.0};
    double speedup_vs_1t{0.0};        // 0.0 when no 1-thread baseline row exists.
    double parallel_efficiency{0.0};  // speedup / threads_effective (0.0 if no baseline).
    double checksum{0.0};             // O(1) sanity value preventing dead-code elimination.
};

// Immutable value-copy report returned by benchmark entry points.
struct BenchmarkReport {
    std::uint64_t benchmark_id{0};
    std::string label;
    std::string circuit_name;
    std::size_t warmup_runs{0};
    std::size_t measured_runs{0};
    std::size_t hardware_threads{1};
    bool openmp_enabled{false};
    std::string captured_at_utc;  // Empty when include_timestamp == false.
    std::vector<BenchmarkRow> rows;
};

// Builds a clean power-of-two thread ladder ending at hardware_thread_count()
// (e.g., {1, 2, 4, 8} on 8 threads, {1, 2, 4, 8, 12} on 12 threads).
std::vector<std::size_t> default_benchmark_threads();

// Validation and case-insensitive, whitespace-trimmed circuit parsing.
void validate_benchmark_config(const BenchmarkConfig& config);
BenchmarkCircuit parse_benchmark_circuit(std::string_view raw_name);
BenchmarkCircuit parse_benchmark_circuit(const char* raw_name);
const char* benchmark_circuit_to_string(BenchmarkCircuit circuit) noexcept;

// Executes a full strong-scaling benchmark sweep without mutating 'config'.
BenchmarkReport run_scaling_benchmark(const BenchmarkConfig& config = {});

// Convenience API for benchmarking a single (qubits, threads, circuit) point.
BenchmarkReport run_single_benchmark(
    std::size_t num_qubits,
    std::size_t threads,
    std::string_view circuit_name,
    std::size_t measured_runs = 3,
    bool include_timestamp = false);
BenchmarkReport run_single_benchmark(
    std::size_t num_qubits,
    std::size_t threads,
    const char* circuit_name,
    std::size_t measured_runs = 3,
    bool include_timestamp = false);

// Real-world console table formatting and RFC 4180-safe CSV export.
std::string format_benchmark_report(const BenchmarkReport& report);
std::string format_benchmark_csv(const BenchmarkReport& report);

// Creates missing parent directories automatically and writes CSV safely.
void write_benchmark_csv(const BenchmarkReport& report, std::string_view file_path);
void write_benchmark_csv(const BenchmarkReport& report, const char* file_path);

// Lock-free atomic telemetry counters (zero mutex locks).
std::uint64_t total_reported_benchmarks() noexcept;
bool are_benchmark_counters_lock_free() noexcept;

}  // namespace qsim
