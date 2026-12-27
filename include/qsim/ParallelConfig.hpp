#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace qsim {

// Execution policy for gate kernels and multi-shot measurement sampling.
enum class ExecutionMode {
    Auto,        // Skips OpenMP below adaptive thresholds; parallelizes above.
    Sequential,  // Always runs on a single thread (useful for baselines/debugging).
    Parallel     // Requests OpenMP whenever >= 2 work items and >= 2 threads exist.
};

// Safety ceiling for requested_threads (also catches negative-to-unsigned wraparound).
inline constexpr std::size_t kMaxRequestedThreads = 1024;

// Default qubit threshold where Auto mode turns on OpenMP for gate kernels.
// Below 12 qubits (< 4096 amplitudes), thread-launch latency often exceeds compute time.
inline constexpr std::size_t kDefaultParallelThresholdQubits = 18;

// Default shot count threshold where Auto mode turns on OpenMP for measurement sampling.
inline constexpr std::size_t kDefaultParallelShotThreshold = 10000ULL;

// Value-type options bundle passed to gates, entanglement builders, and measurements.
struct ParallelOptions {
    ExecutionMode mode{ExecutionMode::Auto};
    std::size_t requested_threads{0};  // 0 = auto (use OpenMP max available threads).
    std::size_t parallel_threshold_qubits{kDefaultParallelThresholdQubits};
    bool include_timestamp{false};     // Off by default to avoid clock syscalls in hot loops.
};

// Immutable value-copy decision returned by resolve_parallel_plan() /
// resolve_shot_parallel_plan().
struct ParallelExecutionPlan {
    bool use_parallel{false};
    std::size_t threads_to_use{1};
    std::size_t num_qubits{0};
    std::size_t work_items{0};
    std::string mode_name;
    std::string reason;
    std::string planned_at_utc;  // Empty when include_timestamp == false.
};

// Thread-safe runtime queries (fall back cleanly to 1 / false if built without OpenMP).
bool is_openmp_enabled() noexcept;
std::size_t hardware_thread_count() noexcept;
bool is_inside_parallel_region() noexcept;

// Validation & parsing (case-insensitive, whitespace-trimmed via QSimRuntime).
// Explicit const char* overload safely catches nullptr before string_view creation.
void validate_parallel_options(const ParallelOptions& options);
ExecutionMode parse_execution_mode(std::string_view raw_name);
ExecutionMode parse_execution_mode(const char* raw_name);
const char* execution_mode_to_string(ExecutionMode mode) noexcept;

// Computes an execution decision for gate kernels (checks qubit threshold in Auto mode)
// and updates lock-free dispatch telemetry once per call.
ParallelExecutionPlan resolve_parallel_plan(
    std::size_t num_qubits,
    std::size_t work_items,
    const ParallelOptions& options = {});

// Computes an execution decision for multi-shot measurement sampling
// (checks min_shots_for_auto in Auto mode) and updates lock-free telemetry once.
ParallelExecutionPlan resolve_shot_parallel_plan(
    std::size_t shots,
    std::size_t min_shots_for_auto = kDefaultParallelShotThreshold,
    const ParallelOptions& options = {});

// Real-world multi-line formatting for plan inspection and benchmark logs.
std::string format_parallel_plan(const ParallelExecutionPlan& plan);

// Lock-free atomic telemetry counters (zero mutex locks).
std::uint64_t total_parallel_dispatches() noexcept;
std::uint64_t total_sequential_fallbacks() noexcept;
bool are_parallel_counters_lock_free() noexcept;

}  // namespace qsim