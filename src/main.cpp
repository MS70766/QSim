#include "qsim/Benchmark.hpp"
#include "qsim/Gates.hpp"
#include "qsim/Measurements.hpp"
#include "qsim/ParallelConfig.hpp"
#include "qsim/QSimRuntime.hpp"
#include "qsim/StateVector.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

struct CliOptions {
    bool show_help{false};
    std::string mode{"bench"};  // bell | ghz | bench
    std::vector<std::size_t> qubits;
    std::vector<std::size_t> threads;
    std::size_t shots{2000};
    bool use_seed{false};
    std::uint64_t seed{0};
    qsim::MeasurementFormat format{qsim::MeasurementFormat::Ket};
    qsim::ExecutionMode exec_mode{qsim::ExecutionMode::Auto};
    qsim::BenchmarkCircuit circuit{qsim::BenchmarkCircuit::HadamardSweep};
    std::size_t warmups{1};
    std::size_t runs{3};
    std::size_t max_qubits{qsim::kDefaultMaxBenchmarkQubits};
    bool write_csv{true};
    std::string csv_path{"benchmarks/results.csv"};
    bool include_timestamp{true};

    bool saw_shots{false};
    bool saw_seed{false};
    bool saw_format{false};
    bool saw_exec{false};
    bool saw_circuit{false};
    bool saw_warmups{false};
    bool saw_runs{false};
    bool saw_max_qubits{false};
    bool saw_csv{false};
    bool saw_no_csv{false};
};

std::string trim_ascii(std::string_view raw) {
    std::size_t start = 0;
    while (start < raw.size() &&
           std::isspace(static_cast<unsigned char>(raw[start])) != 0) {
        ++start;
    }
    std::size_t end = raw.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(raw[end - 1])) != 0) {
        --end;
    }
    return std::string(raw.substr(start, end - start));
}

std::string to_lower_ascii(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char ch : raw) {
        out.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::string_view require_value(
    int argc,
    char* argv[],
    int& index,
    const std::string& flag) {
    if (index + 1 >= argc || argv[index + 1] == nullptr) {
        throw std::invalid_argument("Option '" + flag + "' requires a value.");
    }
    ++index;
    return std::string_view(argv[index]);
}

std::uint64_t parse_uint64_strict(std::string_view raw, const char* option_name) {
    const std::string text = trim_ascii(raw);
    if (text.empty()) {
        throw std::invalid_argument(
            std::string("Value for '") + option_name + "' cannot be empty or whitespace.");
    }
    for (char ch : text) {
        if (ch < '0' || ch > '9') {
            throw std::invalid_argument(
                std::string("Value '") + text + "' for '" + option_name +
                "' must be a non-negative integer.");
        }
    }
    try {
        std::size_t pos = 0;
        const unsigned long long val = std::stoull(text, &pos, 10);
        if (pos != text.size()) {
            throw std::invalid_argument(
                std::string("Value '") + text + "' for '" + option_name +
                "' contains unexpected characters.");
        }
        return static_cast<std::uint64_t>(val);
    } catch (const std::out_of_range&) {
        throw std::invalid_argument(
            std::string("Value '") + text + "' for '" + option_name +
            "' overflows 64-bit unsigned integer range.");
    }
}

std::size_t parse_size_strict(std::string_view raw, const char* option_name) {
    const std::uint64_t val = parse_uint64_strict(raw, option_name);
    if (val > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::invalid_argument(
            std::string("Value for '") + option_name + "' exceeds platform size limit.");
    }
    return static_cast<std::size_t>(val);
}

std::vector<std::size_t> parse_size_list(std::string_view raw, const char* option_name) {
    const std::string trimmed = trim_ascii(raw);
    if (trimmed.empty()) {
        throw std::invalid_argument(
            std::string("Value for '") + option_name + "' cannot be empty or whitespace.");
    }
    std::vector<std::size_t> values;
    std::size_t start = 0;
    while (true) {
        const std::size_t comma = trimmed.find(',', start);
        const std::size_t end = (comma == std::string::npos) ? trimmed.size() : comma;
        const std::string_view token(trimmed.data() + start, end - start);
        values.push_back(parse_size_strict(token, option_name));
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return values;
}

void validate_csv_path_early(std::string_view raw_path) {
    if (raw_path.empty()) {
        throw std::invalid_argument("Output CSV file path cannot be empty.");
    }
    std::size_t start = 0;
    while (start < raw_path.size() &&
           std::isspace(static_cast<unsigned char>(raw_path[start])) != 0) {
        ++start;
    }
    if (start == raw_path.size()) {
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
            throw std::invalid_argument(
                "Output CSV file path cannot contain control characters.");
        }
        cleaned.push_back(static_cast<char>(ch));
    }
    if (cleaned.back() == '/' || cleaned.back() == '\\') {
        throw std::invalid_argument(
            "Output CSV file path must name a file, not a directory.");
    }
    const std::filesystem::path target_path(cleaned);
    if (target_path.filename().empty()) {
        throw std::invalid_argument("Output CSV file path is missing a filename.");
    }
    std::error_code dir_ec;
    if (std::filesystem::is_directory(target_path, dir_ec)) {
        throw std::invalid_argument(
            "Output CSV file path points to an existing directory: " +
            target_path.string());
    }
}

void validate_mode_flag_compatibility(const CliOptions& opts) {
    if (opts.mode == "bench") {
        if (opts.saw_shots) {
            throw std::invalid_argument(
                "Option '--shots' is only valid in bell or ghz mode.");
        }
        if (opts.saw_seed) {
            throw std::invalid_argument(
                "Option '--seed' is only valid in bell or ghz mode.");
        }
        if (opts.saw_format) {
            throw std::invalid_argument(
                "Option '--format' is only valid in bell or ghz mode.");
        }
        if (opts.saw_exec) {
            throw std::invalid_argument(
                "Option '--exec' is only valid in bell or ghz mode.");
        }
        return;
    }

    if (opts.saw_circuit) {
        throw std::invalid_argument("Option '--circuit' is only valid in bench mode.");
    }
    if (opts.saw_warmups) {
        throw std::invalid_argument("Option '--warmups' is only valid in bench mode.");
    }
    if (opts.saw_runs) {
        throw std::invalid_argument("Option '--runs' is only valid in bench mode.");
    }
    if (opts.saw_max_qubits) {
        throw std::invalid_argument("Option '--max-qubits' is only valid in bench mode.");
    }
    if (opts.saw_csv) {
        throw std::invalid_argument("Option '--csv' is only valid in bench mode.");
    }
    if (opts.saw_no_csv) {
        throw std::invalid_argument("Option '--no-csv' is only valid in bench mode.");
    }
}

CliOptions parse_cli(int argc, char* argv[]) {
    CliOptions opts{};

    for (int i = 1; i < argc; ++i) {
        if (argv[i] == nullptr) {
            throw std::invalid_argument("Encountered null command-line argument.");
        }
        const std::string raw_arg = trim_ascii(argv[i]);
        if (raw_arg.empty()) {
            throw std::invalid_argument("Command-line argument cannot be empty or whitespace.");
        }
        const std::string flag = to_lower_ascii(raw_arg);

        if (flag == "--help" || flag == "-h") {
            opts.show_help = true;
            return opts;
        }
        if (flag == "--mode") {
            const std::string mode =
                qsim::QSimRuntime::validate_and_normalize_label(
                    require_value(argc, argv, i, flag), 32);
            if (mode != "bell" && mode != "ghz" && mode != "bench") {
                throw std::invalid_argument(
                    "Unknown mode '" + mode + "'. Supported modes: bell, ghz, bench.");
            }
            opts.mode = mode;
            continue;
        }
        if (flag == "--qubits") {
            opts.qubits = parse_size_list(require_value(argc, argv, i, flag), "--qubits");
            continue;
        }
        if (flag == "--threads") {
            opts.threads = parse_size_list(require_value(argc, argv, i, flag), "--threads");
            continue;
        }
        if (flag == "--shots") {
            opts.saw_shots = true;
            opts.shots = parse_size_strict(require_value(argc, argv, i, flag), "--shots");
            if (opts.shots == 0 || opts.shots > qsim::kMaxMeasurementShots) {
                throw std::invalid_argument(
                    "Shot count must be between 1 and " +
                    std::to_string(qsim::kMaxMeasurementShots) + ".");
            }
            continue;
        }
        if (flag == "--seed") {
            opts.saw_seed = true;
            opts.use_seed = true;
            opts.seed = parse_uint64_strict(require_value(argc, argv, i, flag), "--seed");
            continue;
        }
        if (flag == "--format") {
            opts.saw_format = true;
            opts.format = qsim::parse_measurement_format(require_value(argc, argv, i, flag));
            continue;
        }
        if (flag == "--exec") {
            opts.saw_exec = true;
            opts.exec_mode = qsim::parse_execution_mode(require_value(argc, argv, i, flag));
            continue;
        }
        if (flag == "--circuit") {
            opts.saw_circuit = true;
            opts.circuit = qsim::parse_benchmark_circuit(require_value(argc, argv, i, flag));
            continue;
        }
        if (flag == "--warmups") {
            opts.saw_warmups = true;
            opts.warmups = parse_size_strict(require_value(argc, argv, i, flag), "--warmups");
            continue;
        }
        if (flag == "--runs") {
            opts.saw_runs = true;
            opts.runs = parse_size_strict(require_value(argc, argv, i, flag), "--runs");
            continue;
        }
        if (flag == "--max-qubits") {
            opts.saw_max_qubits = true;
            opts.max_qubits = parse_size_strict(require_value(argc, argv, i, flag), "--max-qubits");
            continue;
        }
        if (flag == "--csv") {
            opts.saw_csv = true;
            opts.write_csv = true;
            const std::string_view raw_csv = require_value(argc, argv, i, flag);
            validate_csv_path_early(raw_csv);
            opts.csv_path = trim_ascii(raw_csv);
            continue;
        }
        if (flag == "--no-csv") {
            opts.saw_no_csv = true;
            opts.write_csv = false;
            continue;
        }
        if (flag == "--no-timestamp") {
            opts.include_timestamp = false;
            continue;
        }

        throw std::invalid_argument(
            "Unknown option '" + raw_arg + "'. Run with --help for usage.");
    }

    validate_mode_flag_compatibility(opts);
    return opts;
}

void print_usage() {
    std::cout
        << "qsim-omp v1.0.0 - OpenMP-Accelerated Quantum Circuit Simulator\n\n"
        << "Usage:\n"
        << "  qsim-omp [options]\n\n"
        << "General Options:\n"
        << "  -h, --help                   Show this help text and exit\n"
        << "  --mode <bell|ghz|bench>      Operation mode (default: bench)\n"
        << "  --no-timestamp               Omit UTC timestamps from output reports\n\n"
        << "Bell / GHZ Sampling Options:\n"
        << "  --qubits <N>                 Register size (default: 2 for bell, 3 for ghz)\n"
        << "  --threads <T>                OpenMP threads (0 = auto, default: 0)\n"
        << "  --exec <auto|seq|par>        Execution policy (default: auto)\n"
        << "  --shots <N>                  Measurement shots (default: 2000)\n"
        << "  --seed <U>                   Optional deterministic 64-bit RNG seed\n"
        << "  --format <ket|bitstring|0b>  Basis output format (default: ket)\n\n"
        << "Benchmark Options (--mode bench):\n"
        << "  --circuit <name>             hadamard_sweep | entangle_chain | mixed_layer\n"
        << "  --qubits <N1,N2,...>         Qubit list (default: 10,14,18,20,22)\n"
        << "  --threads <T1,T2,...>        Thread list (default: power-of-2 hardware ladder)\n"
        << "  --warmups <N>                Warmup iterations per point (default: 1)\n"
        << "  --runs <N>                   Measured iterations per point (default: 3)\n"
        << "  --max-qubits <N>             Safety ceiling for benchmark allocations (default: 22)\n"
        << "  --csv <path>                 CSV export path (default: benchmarks/results.csv)\n"
        << "  --no-csv                     Print report without writing a CSV file\n\n"
        << "Examples:\n"
        << "  qsim-omp --mode bell --shots 4000 --seed 42\n"
        << "  qsim-omp --mode ghz --qubits 4 --shots 2000 --format 0b\n"
        << "  qsim-omp --mode bench --circuit mixed_layer --qubits 14,18,20 --runs 7\n";
}

void print_telemetry(bool include_timestamp) {
    const qsim::TelemetrySnapshot snap = qsim::QSimRuntime::instance().snapshot();
    std::cout << "[Telemetry";
    if (include_timestamp) {
        std::cout << " @ " << snap.captured_at_utc;
    }
    std::cout << "]\n"
              << "  Total States Created : " << snap.total_created << '\n'
              << "  Active Instances     : " << snap.active_instances << '\n'
              << "  Bytes In Use         : "
              << qsim::QSimRuntime::format_bytes(snap.bytes_in_use) << '\n'
              << "  Validation Errors    : " << snap.validation_errors << '\n'
              << "  Parallel Dispatches  : " << qsim::total_parallel_dispatches() << '\n'
              << "  Sequential Fallbacks : " << qsim::total_sequential_fallbacks() << '\n'
              << "  Measurements Run     : " << qsim::total_reported_measurements() << '\n'
              << "  Benchmarks Run       : " << qsim::total_reported_benchmarks() << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const CliOptions opts = parse_cli(argc, argv);
        if (opts.show_help) {
            print_usage();
            return 0;
        }

        if (opts.mode == "bell" || opts.mode == "ghz") {
            if (opts.qubits.size() > 1) {
                throw std::invalid_argument(
                    "Option '--qubits' accepts a single integer in " + opts.mode + " mode.");
            }
            if (opts.threads.size() > 1) {
                throw std::invalid_argument(
                    "Option '--threads' accepts a single integer in " + opts.mode + " mode.");
            }

            const std::size_t n =
                opts.qubits.empty()
                    ? (opts.mode == "bell" ? std::size_t{2} : std::size_t{3})
                    : opts.qubits[0];
            const std::size_t requested_threads =
                opts.threads.empty() ? std::size_t{0} : opts.threads[0];

            qsim::ParallelOptions par_opts{};
            par_opts.mode = opts.exec_mode;
            par_opts.requested_threads = requested_threads;
            par_opts.include_timestamp = false;
            qsim::validate_parallel_options(par_opts);

            qsim::MeasurementOptions meas_opts{};
            meas_opts.shots = opts.shots;
            meas_opts.use_seed = opts.use_seed;
            meas_opts.seed = opts.seed;
            meas_opts.include_timestamp = opts.include_timestamp;
            meas_opts.format = opts.format;
            meas_opts.parallel = par_opts;

            qsim::MeasurementResult res{};
            {
                qsim::StateVector sv(n, "cli_" + opts.mode);
                if (opts.mode == "bell") {
                    qsim::prepare_bell_state(sv, 0, 1, par_opts);
                } else {
                    qsim::prepare_ghz_state(sv, par_opts);
                }
                res = qsim::measure_state(sv, meas_opts);
            }

            std::cout << qsim::format_measurement_result(res, opts.format, 16) << '\n';
            print_telemetry(opts.include_timestamp);
            return 0;
        }

        if (opts.write_csv) {
            validate_csv_path_early(opts.csv_path);
        }

        qsim::BenchmarkConfig cfg{};
        cfg.label = "qsim_omp_cli_bench";
        cfg.circuit = opts.circuit;
        cfg.qubit_counts = opts.qubits.empty()
                               ? std::vector<std::size_t>{10, 14, 18, 20, 22}
                               : opts.qubits;
        cfg.thread_counts = opts.threads.empty()
                                ? qsim::default_benchmark_threads()
                                : opts.threads;
        cfg.warmup_runs = opts.warmups;
        cfg.measured_runs = opts.runs;
        cfg.max_allowed_qubits = opts.max_qubits;
        cfg.include_timestamp = opts.include_timestamp;

        std::cout << "[Running Strong-Scaling Benchmark]\n"
                  << "  OpenMP Enabled : " << (qsim::is_openmp_enabled() ? "YES" : "NO")
                  << " | Hardware Threads : " << qsim::hardware_thread_count()
                  << " | Auto Threshold : " << qsim::kDefaultParallelThresholdQubits
                  << " qubits\n\n";

        const qsim::BenchmarkReport report = qsim::run_scaling_benchmark(cfg);
        std::cout << qsim::format_benchmark_report(report) << '\n';

        if (opts.write_csv) {
            qsim::write_benchmark_csv(report, opts.csv_path);
            std::cout << "[Saved CSV] " << opts.csv_path << "\n\n";
        }

        print_telemetry(opts.include_timestamp);
        return 0;
    } catch (const std::exception& fatal) {
        std::cerr << "[ERROR] " << fatal.what() << '\n';
        return 1;
    }
}
