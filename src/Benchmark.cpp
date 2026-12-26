#include "qsim/Benchmark.hpp"
#include "qsim/Gates.hpp"
#include "qsim/StateVector.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace qsim {
namespace {

// Function-local static atomic counter (C++11+ thread-safe initialization
// without requiring a manual mutex lock). Starts at 1 so ID 0 means unassigned.
std::atomic<std::uint64_t>& benchmark_id_counter() noexcept {
    static std::atomic<std::uint64_t> next_id{1};
    return next_id;
}

std::uint64_t allocate_benchmark_id() noexcept {
    return benchmark_id_counter().fetch_add(1, std::memory_order_relaxed);
}

// Volatile sink prevents aggressive -O3 dead-code elimination of benchmark loops.
volatile double g_checksum_sink = 0.0;

// Builds a sanitized, trimmed file path and rejects null/empty/whitespace/control chars.
std::filesystem::path validate_output_path(std::string_view raw_path) {
    if (raw_path.data() == nullptr || raw_path.empty()) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Output CSV file path cannot be empty.");
    }

    std::size_t start = 0;
    while (start < raw_path.size() &&
           std::isspace(static_cast<unsigned char>(raw_path[start])) != 0) {
        ++start;
    }
    if (start == raw_path.size()) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Output CSV file path cannot be only whitespace.");
    }

    std::size_t end = raw_path.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(raw_path[end - 1])) != 0) {
        --end;
    }

    std::string cleaned;
    cleaned.reserve(end - start);
    for (std::size_t i = start; i < end; ++i) {
        const unsigned char ch = static_cast<unsigned char>(raw_path[i]);
        if (ch < 32U || ch == 127U) {
            QSimRuntime::instance().record_validation_error();
            throw std::invalid_argument(
                "Output CSV file path cannot contain control characters.");
        }
        cleaned.push_back(static_cast<char>(ch));
    }

    if (cleaned.back() == '/' || cleaned.back() == '\\') {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Output CSV file path must name a file, not a directory.");
    }

    std::filesystem::path path(cleaned);
    if (path.filename().empty()) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Output CSV file path is missing a filename.");
    }
    return path;
}

// RFC 4180 CSV escaping plus spreadsheet formula-prefix neutralization.
std::string csv_escape(const std::string& raw_value) {
    std::string safe = raw_value;
    if (!safe.empty()) {
        const char first = safe[0];
        if (first == '=' || first == '+' || first == '-' || first == '@') {
            safe.insert(safe.begin(), '\'');
        }
    }

    bool needs_quotes = false;
    for (char ch : safe) {
        if (ch == ',' || ch == '"' || ch == '\n' || ch == '\r') {
            needs_quotes = true;
            break;
        }
    }

    if (!needs_quotes) {
        return safe;
    }

    std::string escaped;
    escaped.reserve(safe.size() + 2);
    escaped.push_back('"');
    for (char ch : safe) {
        if (ch == '"') {
            escaped.push_back('"');
        }
        escaped.push_back(ch);
    }
    escaped.push_back('"');
    return escaped;
}

double compute_median(std::vector<double>& samples) {
    std::sort(samples.begin(), samples.end());
    const std::size_t n = samples.size();
    const std::size_t mid = n / 2;
    if ((n % 2) == 1) {
        return samples[mid];
    }
    return 0.5 * (samples[mid - 1] + samples[mid]);
}

// Fast O(1) 3-point checksum sampled strictly AFTER stopping the timer.
double sample_state_checksum(const StateVector& state) noexcept {
    const std::size_t dim = state.size();
    if (dim == 0) {
        return 0.0;
    }
    return std::norm(state.unsafe_at(0)) +
           std::norm(state.unsafe_at(dim >> 1U)) +
           std::norm(state.unsafe_at(dim - 1));
}

void execute_benchmark_circuit(
    StateVector& state,
    BenchmarkCircuit circuit,
    const ParallelOptions& options) {
    const std::size_t n = state.num_qubits();
    switch (circuit) {
        case BenchmarkCircuit::HadamardSweep:
            for (std::size_t q = 0; q < n; ++q) {
                apply_h(state, q, options);
            }
            return;

        case BenchmarkCircuit::EntangleChain:
            apply_h(state, 0, options);
            for (std::size_t q = 0; q + 1 < n; ++q) {
                apply_cnot(state, q, q + 1, options);
            }
            return;

        case BenchmarkCircuit::MixedLayer:
            for (std::size_t q = 0; q < n; ++q) {
                apply_h(state, q, options);
                apply_rz(state, q, 0.35, options);
            }
            for (std::size_t q = 0; q + 1 < n; ++q) {
                apply_cnot(state, q, q + 1, options);
            }
            apply_cz(state, 0, n - 1, options);
            return;
    }
    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument("Unsupported BenchmarkCircuit value.");
}

// Returns sorted, deduplicated copy of an unsigned vector.
std::vector<std::size_t> sort_and_unique(const std::vector<std::size_t>& values) {
    std::vector<std::size_t> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    return sorted;
}

}  // namespace

std::vector<std::size_t> default_benchmark_threads() {
    const std::size_t hw = hardware_thread_count();
    std::vector<std::size_t> ladder;
    std::size_t t = 1;
    while (t < hw) {
        ladder.push_back(t);
        if (t > (std::numeric_limits<std::size_t>::max() / 2)) {
            break;
        }
        t *= 2;
    }
    if (ladder.empty() || ladder.back() != hw) {
        ladder.push_back(hw);
    }
    return ladder;
}

void validate_benchmark_config(const BenchmarkConfig& config) {
    // Reuses QSimRuntime normalization (trims spaces, checks control chars, lowercases).
    (void)QSimRuntime::validate_and_normalize_label(config.label);

    if (config.circuit != BenchmarkCircuit::HadamardSweep &&
        config.circuit != BenchmarkCircuit::EntangleChain &&
        config.circuit != BenchmarkCircuit::MixedLayer) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Unsupported BenchmarkCircuit value.");
    }

    if (config.max_allowed_qubits < QSimRuntime::kMinQubits ||
        config.max_allowed_qubits > 63) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "max_allowed_qubits must be between 1 and 63.");
    }

    if (config.qubit_counts.empty()) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("qubit_counts cannot be empty.");
    }

    if (config.thread_counts.empty()) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("thread_counts cannot be empty.");
    }

    if (config.warmup_runs > kMaxBenchmarkWarmups) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "warmup_runs exceeds safety cap of " +
            std::to_string(kMaxBenchmarkWarmups) + ".");
    }

    if (config.measured_runs == 0 || config.measured_runs > kMaxBenchmarkIterations) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "measured_runs must be between 1 and " +
            std::to_string(kMaxBenchmarkIterations) + ".");
    }

    const bool requires_two_qubits =
        (config.circuit == BenchmarkCircuit::EntangleChain ||
         config.circuit == BenchmarkCircuit::MixedLayer);

    for (std::size_t q : config.qubit_counts) {
        (void)StateVector::calculate_state_size(q, config.max_allowed_qubits);
        if (requires_two_qubits && q < 2) {
            QSimRuntime::instance().record_validation_error();
            throw std::invalid_argument(
                std::string("Circuit '") +
                benchmark_circuit_to_string(config.circuit) +
                "' requires at least 2 qubits.");
        }
    }

    for (std::size_t t : config.thread_counts) {
        if (t == 0 || t > kMaxRequestedThreads) {
            QSimRuntime::instance().record_validation_error();
            throw std::invalid_argument(
                "Each thread count must be between 1 and " +
                std::to_string(kMaxRequestedThreads) + ".");
        }
    }
}

BenchmarkCircuit parse_benchmark_circuit(const char* raw_name) {
    if (raw_name == nullptr) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Benchmark circuit name cannot be null.");
    }
    return parse_benchmark_circuit(std::string_view(raw_name));
}

BenchmarkCircuit parse_benchmark_circuit(std::string_view raw_name) {
    std::string normalized;
    try {
        normalized = QSimRuntime::validate_and_normalize_label(raw_name, 32);
    } catch (const std::invalid_argument& ex) {
        throw std::invalid_argument(
            std::string("Invalid benchmark circuit name: ") + ex.what());
    }

    if (normalized == "hadamard_sweep" || normalized == "hadamard-sweep" ||
        normalized == "hadamard sweep" || normalized == "h_sweep" ||
        normalized == "h-sweep" || normalized == "hadamard") {
        return BenchmarkCircuit::HadamardSweep;
    }
    if (normalized == "entangle_chain" || normalized == "entangle-chain" ||
        normalized == "entangle chain" || normalized == "ghz" ||
        normalized == "cnot_chain" || normalized == "cnot-chain") {
        return BenchmarkCircuit::EntangleChain;
    }
    if (normalized == "mixed_layer" || normalized == "mixed-layer" ||
        normalized == "mixed layer" || normalized == "mixed") {
        return BenchmarkCircuit::MixedLayer;
    }

    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument(
        "Unknown benchmark circuit '" + normalized +
        "'. Supported names: hadamard_sweep (h_sweep), entangle_chain (ghz), mixed_layer (mixed).");
}

const char* benchmark_circuit_to_string(BenchmarkCircuit circuit) noexcept {
    switch (circuit) {
        case BenchmarkCircuit::HadamardSweep:
            return "hadamard_sweep";
        case BenchmarkCircuit::EntangleChain:
            return "entangle_chain";
        case BenchmarkCircuit::MixedLayer:
            return "mixed_layer";
    }
    return "unknown";
}

BenchmarkReport run_scaling_benchmark(const BenchmarkConfig& config) {
    // Validate everything BEFORE allocating StateVectors or burning a benchmark ID.
    validate_benchmark_config(config);

    const std::string normalized_label =
        QSimRuntime::validate_and_normalize_label(config.label);
    const std::vector<std::size_t> qubits = sort_and_unique(config.qubit_counts);
    const std::vector<std::size_t> threads = sort_and_unique(config.thread_counts);
    const std::size_t hw_threads = hardware_thread_count();
    const bool omp_enabled = is_openmp_enabled();

    BenchmarkReport report{};
    report.label = normalized_label;
    report.circuit_name = benchmark_circuit_to_string(config.circuit);
    report.warmup_runs = config.warmup_runs;
    report.measured_runs = config.measured_runs;
    report.hardware_threads = hw_threads;
    report.openmp_enabled = omp_enabled;
    report.rows.reserve(qubits.size() * threads.size());

    std::vector<double> samples_ms;
    samples_ms.reserve(config.measured_runs);

    for (std::size_t q : qubits) {
        // Allocate ONE StateVector per qubit size so allocation latency stays
        // outside the timed gate loops.
        StateVector state(
            q, "bench_" + std::to_string(q) + "q", config.max_allowed_qubits);
        const std::size_t dim = state.size();
        const std::uint64_t bytes = static_cast<std::uint64_t>(state.num_bytes());

        double baseline_1t_ms = 0.0;
        const std::size_t first_row_for_q = report.rows.size();

        for (std::size_t requested_t : threads) {
            ParallelOptions opts{};
            opts.include_timestamp = false;  // Keep clock syscalls out of timed loops.
            opts.parallel_threshold_qubits = 0;  // Explicit sweep tests every size directly.

            std::size_t effective_t = 1;
            bool ran_parallel = false;

            if (requested_t == 1 || !omp_enabled || hw_threads < 2) {
                opts.mode = ExecutionMode::Sequential;
                opts.requested_threads = 1;
                effective_t = 1;
                ran_parallel = false;
            } else {
                opts.mode = ExecutionMode::Parallel;
                opts.requested_threads = requested_t;
                effective_t = std::min(requested_t, hw_threads);
                ran_parallel = (effective_t >= 2);
            }

            // Warmup runs prime CPU frequency scaling and caches without recording time.
            for (std::size_t w = 0; w < config.warmup_runs; ++w) {
                state.reset();
                execute_benchmark_circuit(state, config.circuit, opts);
                g_checksum_sink = sample_state_checksum(state);
            }

            // Measured runs use monotonic steady_clock (immune to wall-clock jumps).
            samples_ms.clear();
            double last_checksum = 0.0;
            for (std::size_t r = 0; r < config.measured_runs; ++r) {
                state.reset();
                const auto t_start = std::chrono::steady_clock::now();
                execute_benchmark_circuit(state, config.circuit, opts);
                const auto t_end = std::chrono::steady_clock::now();

                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(t_end - t_start).count();
                samples_ms.push_back(elapsed_ms);

                last_checksum = sample_state_checksum(state);
                if (!std::isfinite(last_checksum)) {
                    QSimRuntime::instance().record_validation_error();
                    throw std::runtime_error(
                        "Non-finite state checksum encountered during benchmark.");
                }
                g_checksum_sink = last_checksum;
            }

            BenchmarkRow row{};
            row.num_qubits = q;
            row.state_dimension = dim;
            row.state_bytes = bytes;
            row.threads_requested = requested_t;
            row.threads_effective = effective_t;
            row.ran_in_parallel = ran_parallel;
            row.median_ms = compute_median(samples_ms);
            row.min_ms = samples_ms.front();
            row.max_ms = samples_ms.back();
            row.checksum = last_checksum;

            if (requested_t == 1) {
                baseline_1t_ms = row.median_ms;
            }
            report.rows.push_back(row);
        }

        // Compute strong-scaling speedup (S = T1 / Tp) and efficiency (E = S / p).
        if (baseline_1t_ms > 0.0) {
            for (std::size_t idx = first_row_for_q; idx < report.rows.size(); ++idx) {
                BenchmarkRow& row = report.rows[idx];
                if (row.median_ms > 0.0) {
                    row.speedup_vs_1t = baseline_1t_ms / row.median_ms;
                    row.parallel_efficiency =
                        row.speedup_vs_1t / static_cast<double>(row.threads_effective);
                }
            }
        }
    }

    // Assign atomic ID and optional timestamp strictly AFTER the sweep succeeds.
    report.benchmark_id = allocate_benchmark_id();
    if (config.include_timestamp) {
        report.captured_at_utc = QSimRuntime::current_utc_timestamp();
    }
    return report;
}

BenchmarkReport run_single_benchmark(
    std::size_t num_qubits,
    std::size_t threads,
    std::string_view circuit_name,
    std::size_t measured_runs,
    bool include_timestamp) {
    BenchmarkConfig cfg{};
    cfg.qubit_counts = {num_qubits};
    cfg.thread_counts = {threads};
    cfg.warmup_runs = 1;
    cfg.measured_runs = measured_runs;
    cfg.circuit = parse_benchmark_circuit(circuit_name);
    cfg.label = "single_point";
    cfg.include_timestamp = include_timestamp;
    return run_scaling_benchmark(cfg);
}

BenchmarkReport run_single_benchmark(
    std::size_t num_qubits,
    std::size_t threads,
    const char* circuit_name,
    std::size_t measured_runs,
    bool include_timestamp) {
    return run_single_benchmark(
        num_qubits,
        threads,
        std::string_view(parse_benchmark_circuit(circuit_name) ==
                                 BenchmarkCircuit::HadamardSweep
                             ? "hadamard_sweep"
                             : benchmark_circuit_to_string(
                                   parse_benchmark_circuit(circuit_name))),
        measured_runs,
        include_timestamp);
}

std::string format_benchmark_report(const BenchmarkReport& report) {
    std::ostringstream out;
    out << "Benchmark Report\n"
        << "  Benchmark ID  : " << report.benchmark_id << '\n'
        << "  Label         : "
        << (report.label.empty() ? "(unnamed)" : report.label) << '\n'
        << "  Circuit       : "
        << (report.circuit_name.empty() ? "(unspecified)" : report.circuit_name) << '\n'
        << "  Runs          : " << report.warmup_runs << " warmup, "
        << report.measured_runs << " measured (median reported)\n"
        << "  OpenMP        : " << (report.openmp_enabled ? "enabled" : "disabled")
        << " (max " << report.hardware_threads << " hardware threads)\n"
        << "  Timestamp UTC : "
        << (report.captured_at_utc.empty() ? "omitted" : report.captured_at_utc) << "\n\n";

    if (report.rows.empty()) {
        out << "  (no benchmark rows)\n";
        return out.str();
    }

    out << std::left
        << std::setw(8) << "Qubits"
        << std::setw(12) << "Memory"
        << std::setw(10) << "Threads"
        << std::setw(11) << "Mode"
        << std::right
        << std::setw(12) << "Median(ms)"
        << std::setw(12) << "Min(ms)"
        << std::setw(12) << "Max(ms)"
        << std::setw(10) << "Speedup"
        << std::setw(12) << "Efficiency" << '\n'
        << std::string(99, '-') << '\n';

    for (const BenchmarkRow& row : report.rows) {
        std::ostringstream thr_label;
        thr_label << row.threads_effective;
        if (row.threads_requested != row.threads_effective) {
            thr_label << "(req " << row.threads_requested << ')';
        }

        out << std::left
            << std::setw(8) << row.num_qubits
            << std::setw(12) << QSimRuntime::format_bytes(row.state_bytes)
            << std::setw(10) << thr_label.str()
            << std::setw(11) << (row.ran_in_parallel ? "parallel" : "sequential")
            << std::right << std::fixed
            << std::setw(12) << std::setprecision(4) << row.median_ms
            << std::setw(12) << std::setprecision(4) << row.min_ms
            << std::setw(12) << std::setprecision(4) << row.max_ms;

        if (row.speedup_vs_1t > 0.0) {
            std::ostringstream sp;
            sp << std::fixed << std::setprecision(2) << row.speedup_vs_1t << 'x';
            std::ostringstream eff;
            eff << std::fixed << std::setprecision(1)
                << (row.parallel_efficiency * 100.0) << '%';
            out << std::setw(10) << sp.str()
                << std::setw(12) << eff.str();
        } else {
            out << std::setw(10) << "n/a"
                << std::setw(12) << "n/a";
        }
        out << '\n';
    }
    return out.str();
}

std::string format_benchmark_csv(const BenchmarkReport& report) {
    std::ostringstream out;
    out << "benchmark_id,timestamp_utc,label,circuit,warmup_runs,measured_runs,"
           "num_qubits,state_dimension,state_bytes,threads_requested,"
           "threads_effective,ran_in_parallel,median_ms,min_ms,max_ms,"
           "speedup_vs_1t,parallel_efficiency,checksum\n";

    const std::string esc_ts = csv_escape(report.captured_at_utc);
    const std::string esc_label = csv_escape(report.label);
    const std::string esc_circuit = csv_escape(report.circuit_name);

    for (const BenchmarkRow& row : report.rows) {
        out << report.benchmark_id << ','
            << esc_ts << ','
            << esc_label << ','
            << esc_circuit << ','
            << report.warmup_runs << ','
            << report.measured_runs << ','
            << row.num_qubits << ','
            << row.state_dimension << ','
            << row.state_bytes << ','
            << row.threads_requested << ','
            << row.threads_effective << ','
            << (row.ran_in_parallel ? "true" : "false") << ','
            << std::fixed << std::setprecision(6)
            << row.median_ms << ','
            << row.min_ms << ','
            << row.max_ms << ','
            << std::setprecision(4)
            << row.speedup_vs_1t << ','
            << row.parallel_efficiency << ','
            << std::setprecision(6)
            << row.checksum << '\n';
    }
    return out.str();
}

void write_benchmark_csv(const BenchmarkReport& report, const char* file_path) {
    if (file_path == nullptr) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Output CSV file path cannot be null.");
    }
    write_benchmark_csv(report, std::string_view(file_path));
}

void write_benchmark_csv(const BenchmarkReport& report, std::string_view file_path) {
    const std::filesystem::path target_path = validate_output_path(file_path);

    if (std::filesystem::is_directory(target_path)) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Output CSV file path points to an existing directory: " +
            target_path.string());
    }

    if (target_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(target_path.parent_path(), ec);
        if (ec) {
            throw std::runtime_error(
                "Failed to create directory '" + target_path.parent_path().string() +
                "': " + ec.message());
        }
    }

    std::ofstream ofs(target_path, std::ios::out | std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error(
            "Failed to open CSV file for writing: " + target_path.string());
    }

    const std::string csv_content = format_benchmark_csv(report);
    ofs << csv_content;
    ofs.flush();
    if (!ofs.good()) {
        throw std::runtime_error(
            "Failed while writing CSV data to: " + target_path.string());
    }
    ofs.close();
}

std::uint64_t total_reported_benchmarks() noexcept {
    return benchmark_id_counter().load(std::memory_order_relaxed) - 1U;
}

bool are_benchmark_counters_lock_free() noexcept {
    return benchmark_id_counter().is_lock_free();
}

}  // namespace qsim