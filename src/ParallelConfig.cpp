#include "qsim/ParallelConfig.hpp"
#include "qsim/QSimRuntime.hpp"

#include <algorithm>
#include <atomic>
#include <sstream>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace qsim {
namespace {

// Function-local static atomic counters (C++11+ thread-safe initialization
// without requiring manual mutex locking).
std::atomic<std::uint64_t>& parallel_dispatch_counter() noexcept {
    static std::atomic<std::uint64_t> count{0};
    return count;
}

std::atomic<std::uint64_t>& sequential_fallback_counter() noexcept {
    static std::atomic<std::uint64_t> count{0};
    return count;
}

void record_plan_outcome(bool use_parallel) noexcept {
    if (use_parallel) {
        parallel_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
    } else {
        sequential_fallback_counter().fetch_add(1, std::memory_order_relaxed);
    }
}

// Shared helper resolving target thread count and common guardrails.
ParallelExecutionPlan build_base_plan(
    std::size_t num_qubits,
    std::size_t work_items,
    const ParallelOptions& options,
    bool below_auto_threshold,
    const char* threshold_reason) {
    validate_parallel_options(options);

    ParallelExecutionPlan plan{};
    plan.num_qubits = num_qubits;
    plan.work_items = work_items;
    plan.mode_name = execution_mode_to_string(options.mode);

    if (options.include_timestamp) {
        plan.planned_at_utc = QSimRuntime::current_utc_timestamp();
    }

    if (options.mode == ExecutionMode::Sequential) {
        plan.use_parallel = false;
        plan.threads_to_use = 1;
        plan.reason = "sequential mode explicitly requested";
        record_plan_outcome(false);
        return plan;
    }

    if (!is_openmp_enabled()) {
        plan.use_parallel = false;
        plan.threads_to_use = 1;
        plan.reason = "compiled without OpenMP support";
        record_plan_outcome(false);
        return plan;
    }

    if (is_inside_parallel_region()) {
        plan.use_parallel = false;
        plan.threads_to_use = 1;
        plan.reason = "already inside an OpenMP parallel region (avoiding nested oversubscription)";
        record_plan_outcome(false);
        return plan;
    }

    if (work_items < 2) {
        plan.use_parallel = false;
        plan.threads_to_use = 1;
        plan.reason = "fewer than 2 independent work items";
        record_plan_outcome(false);
        return plan;
    }

    if (options.mode == ExecutionMode::Auto && below_auto_threshold) {
        plan.use_parallel = false;
        plan.threads_to_use = 1;
        plan.reason = threshold_reason;
        record_plan_outcome(false);
        return plan;
    }

    const std::size_t available_threads = hardware_thread_count();
    const std::size_t desired_threads =
        (options.requested_threads == 0)
            ? available_threads
            : std::min(options.requested_threads, available_threads);

    // Never launch more threads than independent work items.
    const std::size_t chosen_threads = std::min(desired_threads, work_items);
    if (chosen_threads < 2) {
        plan.use_parallel = false;
        plan.threads_to_use = 1;
        plan.reason = "only 1 thread available or requested";
        record_plan_outcome(false);
        return plan;
    }

    plan.use_parallel = true;
    plan.threads_to_use = chosen_threads;
    plan.reason = (options.mode == ExecutionMode::Auto)
                      ? "above adaptive threshold; dispatching OpenMP team"
                      : "parallel mode explicitly requested";
    record_plan_outcome(true);
    return plan;
}

}  // namespace

bool is_openmp_enabled() noexcept {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

std::size_t hardware_thread_count() noexcept {
#ifdef _OPENMP
    const int max_threads = omp_get_max_threads();
    return (max_threads > 0) ? static_cast<std::size_t>(max_threads) : std::size_t{1};
#else
    return 1;
#endif
}

bool is_inside_parallel_region() noexcept {
#ifdef _OPENMP
    return omp_in_parallel() != 0;
#else
    return false;
#endif
}

void validate_parallel_options(const ParallelOptions& options) {
    if (options.mode != ExecutionMode::Auto &&
        options.mode != ExecutionMode::Sequential &&
        options.mode != ExecutionMode::Parallel) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Unsupported ExecutionMode value.");
    }

    if (options.requested_threads > kMaxRequestedThreads) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Requested thread count (" + std::to_string(options.requested_threads) +
            ") exceeds safety ceiling of " + std::to_string(kMaxRequestedThreads) + ".");
    }

    if (options.parallel_threshold_qubits > 63) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Parallel threshold qubits (" +
            std::to_string(options.parallel_threshold_qubits) +
            ") cannot exceed 63.");
    }
}

ExecutionMode parse_execution_mode(const char* raw_name) {
    if (raw_name == nullptr) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Execution mode name cannot be null.");
    }
    return parse_execution_mode(std::string_view(raw_name));
}

ExecutionMode parse_execution_mode(std::string_view raw_name) {
    std::string normalized;
    try {
        // Reuses QSimRuntime singleton: trims spaces, collapses interior spaces,
        // rejects control chars, and lowercases ASCII without double-counting errors.
        normalized = QSimRuntime::validate_and_normalize_label(raw_name, 32);
    } catch (const std::invalid_argument& ex) {
        throw std::invalid_argument(
            std::string("Invalid execution mode: ") + ex.what());
    }

    if (normalized == "auto" || normalized == "adaptive") {
        return ExecutionMode::Auto;
    }
    if (normalized == "seq" || normalized == "sequential" ||
        normalized == "single" || normalized == "single-threaded" ||
        normalized == "single_threaded" || normalized == "single threaded") {
        return ExecutionMode::Sequential;
    }
    if (normalized == "par" || normalized == "parallel" ||
        normalized == "omp" || normalized == "openmp" ||
        normalized == "multi" || normalized == "multi-threaded" ||
        normalized == "multi_threaded" || normalized == "multi threaded") {
        return ExecutionMode::Parallel;
    }

    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument(
        "Unknown execution mode '" + normalized +
        "'. Supported names: auto (adaptive), sequential (single, seq), "
        "parallel (omp, openmp, multi-threaded).");
}

const char* execution_mode_to_string(ExecutionMode mode) noexcept {
    switch (mode) {
        case ExecutionMode::Auto:
            return "auto";
        case ExecutionMode::Sequential:
            return "sequential";
        case ExecutionMode::Parallel:
            return "parallel";
    }
    return "unknown";
}

ParallelExecutionPlan resolve_parallel_plan(
    std::size_t num_qubits,
    std::size_t work_items,
    const ParallelOptions& options) {
    const bool below_threshold = (num_qubits < options.parallel_threshold_qubits);
    return build_base_plan(
        num_qubits,
        work_items,
        options,
        below_threshold,
        "below qubit threshold; avoiding OpenMP thread-launch latency");
}

ParallelExecutionPlan resolve_shot_parallel_plan(
    std::size_t shots,
    std::size_t min_shots_for_auto,
    const ParallelOptions& options) {
    const bool below_threshold = (shots < min_shots_for_auto);
    return build_base_plan(
        0,
        shots,
        options,
        below_threshold,
        "below shot threshold; avoiding OpenMP thread-launch latency");
}

std::string format_parallel_plan(const ParallelExecutionPlan& plan) {
    std::ostringstream out;
    out << "Parallel Execution Plan\n"
        << "  Mode          : "
        << (plan.mode_name.empty() ? "(unspecified)" : plan.mode_name) << '\n'
        << "  Use Parallel  : " << (plan.use_parallel ? "yes" : "no") << '\n'
        << "  Threads       : " << plan.threads_to_use << '\n'
        << "  Qubits        : " << plan.num_qubits << '\n'
        << "  Work Items    : " << plan.work_items << '\n'
        << "  Reason        : "
        << (plan.reason.empty() ? "(none)" : plan.reason) << '\n'
        << "  Timestamp UTC : "
        << (plan.planned_at_utc.empty() ? "omitted" : plan.planned_at_utc) << '\n';
    return out.str();
}

std::uint64_t total_parallel_dispatches() noexcept {
    return parallel_dispatch_counter().load(std::memory_order_relaxed);
}

std::uint64_t total_sequential_fallbacks() noexcept {
    return sequential_fallback_counter().load(std::memory_order_relaxed);
}

bool are_parallel_counters_lock_free() noexcept {
    return parallel_dispatch_counter().is_lock_free() &&
           sequential_fallback_counter().is_lock_free();
}

}  // namespace qsim