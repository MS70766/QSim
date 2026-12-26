#include "qsim/Measurements.hpp"
#include "qsim/QSimRuntime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace qsim {
namespace {

constexpr std::size_t kDenseHistogramMaxDim = 4096;

std::atomic<std::uint64_t>& measurement_id_counter() noexcept {
    static std::atomic<std::uint64_t> next_id{1};
    return next_id;
}

std::uint64_t allocate_measurement_id() noexcept {
    return measurement_id_counter().fetch_add(1, std::memory_order_relaxed);
}

std::atomic<std::uint64_t>& entropy_nonce_counter() noexcept {
    static std::atomic<std::uint64_t> nonce{1};
    return nonce;
}

std::uint64_t mix_seed(std::uint64_t value) noexcept {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

std::uint64_t generate_unseeded_entropy() noexcept {
    std::uint64_t hw_bits = 0;
    try {
        std::random_device rd;
        const std::uint64_t hi = static_cast<std::uint64_t>(rd());
        const std::uint64_t lo = static_cast<std::uint64_t>(rd());
        hw_bits = (hi << 32U) ^ lo;
    } catch (...) {
        hw_bits = 0;
    }

    const std::uint64_t time_bits = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::uint64_t nonce_bits =
        entropy_nonce_counter().fetch_add(1, std::memory_order_relaxed);

    return mix_seed(hw_bits ^ mix_seed(time_bits) ^ mix_seed(nonce_bits));
}

void validate_shot_count(std::size_t shots) {
    if (shots == 0) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Shot count must be at least 1.");
    }
    if (shots > kMaxMeasurementShots) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Shot count (" + std::to_string(shots) +
            ") exceeds safety limit of " + std::to_string(kMaxMeasurementShots) + ".");
    }
}

void validate_norm_tolerance(double tolerance) {
    if (!std::isfinite(tolerance) || tolerance < 0.0) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Normalization tolerance must be finite and >= 0.");
    }
}

// Samples 'shot_count' draws into a thread-private map using a thread-private RNG.
void sample_into_map(
    const std::vector<double>& cdf,
    std::size_t dim,
    std::size_t shot_count,
    std::uint64_t seed,
    std::map<std::size_t, std::size_t>& out_counts) {
    std::mt19937_64 local_rng(seed);
    if (dim <= kDenseHistogramMaxDim) {
        // Dense L1/L2-friendly histogram avoids tree lookups during hot sampling.
        std::vector<std::size_t> local_hist(dim, 0);
        for (std::size_t s = 0; s < shot_count; ++s) {
            ++local_hist[sample_index_from_cdf(cdf, local_rng)];
        }
        for (std::size_t idx = 0; idx < dim; ++idx) {
            if (local_hist[idx] > 0) {
                out_counts.emplace(idx, local_hist[idx]);
            }
        }
    } else {
        // Sparse map path avoids allocating multi-MiB zero-filled histograms.
        for (std::size_t s = 0; s < shot_count; ++s) {
            ++out_counts[sample_index_from_cdf(cdf, local_rng)];
        }
    }
}

}  // namespace

std::vector<double> build_cdf(const StateVector& state, double norm_tolerance) {
    if (state.num_qubits() == 0 || state.size() == 0) {
        QSimRuntime::instance().record_validation_error();
        throw std::logic_error("Cannot measure a moved-from StateVector.");
    }
    validate_norm_tolerance(norm_tolerance);

    const std::size_t dim = state.size();
    const Complex* data = state.raw_data();

    std::vector<double> cdf;
    try {
        cdf.assign(dim, 0.0);
    } catch (const std::bad_alloc&) {
        QSimRuntime::instance().record_validation_error();
        const std::uint64_t bytes =
            static_cast<std::uint64_t>(dim) * static_cast<std::uint64_t>(sizeof(double));
        throw std::runtime_error(
            "Out of memory while allocating measurement CDF (" +
            QSimRuntime::format_bytes(bytes) + ").");
    }

    double running_sum = 0.0;
    std::size_t last_nonzero = 0;
    bool found_nonzero = false;

    for (std::size_t i = 0; i < dim; ++i) {
        const double prob = std::norm(data[i]);
        if (!std::isfinite(prob) || prob < 0.0) {
            QSimRuntime::instance().record_validation_error();
            throw std::domain_error(
                "State vector contains non-finite or invalid probability amplitude.");
        }

        running_sum += prob;
        cdf[i] = running_sum;
        if (prob > 0.0) {
            last_nonzero = i;
            found_nonzero = true;
        }
    }

    if (!found_nonzero || !std::isfinite(running_sum) || running_sum <= 0.0) {
        QSimRuntime::instance().record_validation_error();
        throw std::domain_error("Cannot measure a zero or non-finite state vector.");
    }

    if (std::abs(running_sum - 1.0) > norm_tolerance) {
        QSimRuntime::instance().record_validation_error();
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(10)
            << "State vector is not normalized (total probability = "
            << running_sum << ", tolerance = " << norm_tolerance << ").";
        throw std::domain_error(msg.str());
    }

    if (running_sum != 1.0) {
        const double inv_sum = 1.0 / running_sum;
        for (std::size_t i = 0; i < last_nonzero; ++i) {
            cdf[i] *= inv_sum;
        }
    }

    for (std::size_t i = last_nonzero; i < dim; ++i) {
        cdf[i] = 1.0;
    }

    return cdf;
}

std::size_t sample_index_from_cdf(
    const std::vector<double>& cdf,
    std::mt19937_64& rng) {
    if (cdf.empty()) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Cannot sample from an empty CDF.");
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double u = dist(rng);

    const auto it = std::upper_bound(cdf.begin(), cdf.end(), u);
    if (it != cdf.end()) {
        return static_cast<std::size_t>(it - cdf.begin());
    }

    std::size_t idx = cdf.size() - 1;
    while (idx > 0 && cdf[idx - 1] >= cdf[idx]) {
        --idx;
    }
    return idx;
}

MeasurementResult measure_state(
    const StateVector& state,
    const MeasurementOptions& options) {
    // Validate ALL inputs first so failures never burn a measurement ID.
    validate_shot_count(options.shots);
    validate_parallel_options(options.parallel);
    const std::vector<double> cdf = build_cdf(state, options.norm_tolerance);

    const std::uint64_t seed_to_use =
        options.use_seed ? options.seed : generate_unseeded_entropy();
    const std::size_t dim = state.size();

    const ParallelExecutionPlan plan =
        resolve_shot_parallel_plan(
            options.shots, kDefaultParallelShotThreshold, options.parallel);

    MeasurementResult result{};

    if (!plan.use_parallel) {
        sample_into_map(cdf, dim, options.shots, seed_to_use, result.counts);
        result.threads_used = 1;
        result.ran_in_parallel = false;
    } else {
        const std::size_t num_workers = plan.threads_to_use;
        const int omp_threads = static_cast<int>(num_workers);
        const std::ptrdiff_t n_workers = static_cast<std::ptrdiff_t>(num_workers);

        // One isolated output map and error slot per worker (no locks, no false sharing).
        std::vector<std::map<std::size_t, std::size_t>> worker_counts(num_workers);
        std::vector<std::exception_ptr> worker_errors(num_workers);

        // Using 'omp parallel for' across [0, num_workers) guarantees every partition
        // runs even if the runtime grants fewer OS threads than requested.
        #pragma omp parallel for schedule(static) num_threads(omp_threads)
        for (std::ptrdiff_t w = 0; w < n_workers; ++w) {
            const std::size_t w_idx = static_cast<std::size_t>(w);
            try {
                const std::size_t base_shots = options.shots / num_workers;
                const std::size_t remainder = options.shots % num_workers;
                const std::size_t my_shots = base_shots + (w_idx < remainder ? 1U : 0U);

                // Deterministic per-worker seed derived from base seed and worker index.
                const std::uint64_t worker_seed =
                    mix_seed(seed_to_use ^ mix_seed(static_cast<std::uint64_t>(w_idx) + 1ULL));

                std::map<std::size_t, std::size_t> local_counts;
                sample_into_map(cdf, dim, my_shots, worker_seed, local_counts);
                worker_counts[w_idx] = std::move(local_counts);
            } catch (...) {
                // Capture safely so exceptions do not escape the OpenMP region.
                worker_errors[w_idx] = std::current_exception();
            }
        }

        // Rethrow any captured worker exception cleanly on the primary thread.
        for (const std::exception_ptr& err : worker_errors) {
            if (err) {
                std::rethrow_exception(err);
            }
        }

        // Merge private worker tallies sequentially once the parallel team joins.
        for (const auto& local_map : worker_counts) {
            for (const auto& kv : local_map) {
                result.counts[kv.first] += kv.second;
            }
        }

        result.threads_used = num_workers;
        result.ran_in_parallel = true;
    }

    result.measurement_id = allocate_measurement_id();
    result.shots = options.shots;
    result.num_qubits = state.num_qubits();
    result.seed_used = seed_to_use;
    result.deterministic_seed = options.use_seed;
    result.state_label = state.label();

    if (options.include_timestamp) {
        result.measured_at_utc = QSimRuntime::current_utc_timestamp();
    }
    return result;
}

MeasurementResult measure_state(const StateVector& state, std::size_t shots) {
    MeasurementOptions options{};
    options.shots = shots;
    options.use_seed = false;
    options.include_timestamp = true;
    return measure_state(state, options);
}

MeasurementResult measure_state(
    const StateVector& state,
    std::size_t shots,
    std::uint64_t seed,
    bool include_timestamp) {
    MeasurementOptions options{};
    options.shots = shots;
    options.use_seed = true;
    options.seed = seed;
    options.include_timestamp = include_timestamp;
    return measure_state(state, options);
}

MeasurementResult measure_state_with_format(
    const StateVector& state,
    std::size_t shots,
    std::string_view format_name,
    bool include_timestamp) {
    MeasurementOptions options{};
    options.shots = shots;
    options.use_seed = false;
    options.include_timestamp = include_timestamp;
    options.format = parse_measurement_format(format_name);
    return measure_state(state, options);
}

MeasurementResult measure_state_with_format(
    const StateVector& state,
    std::size_t shots,
    const char* format_name,
    bool include_timestamp) {
    MeasurementOptions options{};
    options.shots = shots;
    options.use_seed = false;
    options.include_timestamp = include_timestamp;
    options.format = parse_measurement_format(format_name);
    return measure_state(state, options);
}

MeasurementFormat parse_measurement_format(const char* raw_name) {
    if (raw_name == nullptr) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Measurement format name cannot be null.");
    }
    return parse_measurement_format(std::string_view(raw_name));
}

MeasurementFormat parse_measurement_format(std::string_view raw_name) {
    std::string normalized;
    try {
        normalized = QSimRuntime::validate_and_normalize_label(raw_name, 32);
    } catch (const std::invalid_argument& ex) {
        throw std::invalid_argument(
            std::string("Invalid measurement format: ") + ex.what());
    }

    if (normalized == "ket" || normalized == "dirac") {
        return MeasurementFormat::Ket;
    }
    if (normalized == "bitstring" || normalized == "bits" || normalized == "plain") {
        return MeasurementFormat::Bitstring;
    }
    if (normalized == "0b" || normalized == "binary" ||
        normalized == "binary_prefix" || normalized == "binary-prefix" ||
        normalized == "binary prefix") {
        return MeasurementFormat::BinaryPrefix;
    }

    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument(
        "Unknown measurement format '" + normalized +
        "'. Supported names: ket (dirac), bitstring (bits, plain), "
        "binary_prefix (binary, binary-prefix, 0b).");
}

const char* measurement_format_to_string(MeasurementFormat format) noexcept {
    switch (format) {
        case MeasurementFormat::Ket:
            return "ket";
        case MeasurementFormat::Bitstring:
            return "bitstring";
        case MeasurementFormat::BinaryPrefix:
            return "binary_prefix";
    }
    return "unknown";
}

std::string format_outcome_label(
    std::size_t basis_index,
    std::size_t num_qubits,
    MeasurementFormat format) {
    const std::string ket = StateVector::format_basis_state(basis_index, num_qubits);
    switch (format) {
        case MeasurementFormat::Ket:
            return ket;
        case MeasurementFormat::Bitstring:
            return ket.substr(1, ket.size() - 2);
        case MeasurementFormat::BinaryPrefix:
            return "0b" + ket.substr(1, ket.size() - 2);
    }
    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument("Unsupported MeasurementFormat value.");
}

std::string format_measurement_result(
    const MeasurementResult& result,
    MeasurementFormat format,
    std::size_t max_outcomes_to_show) {
    (void)format_outcome_label(0, 1, format);

    std::ostringstream out;
    out << "Measurement Result\n"
        << "  Measurement ID : " << result.measurement_id << '\n'
        << "  State Label    : "
        << (result.state_label.empty() ? "(unnamed)" : result.state_label) << '\n'
        << "  Qubits         : " << result.num_qubits << '\n'
        << "  Shots          : " << result.shots << '\n'
        << "  Execution      : "
        << (result.ran_in_parallel ? "parallel" : "sequential")
        << " (" << result.threads_used
        << (result.threads_used == 1 ? " thread)\n" : " threads)\n")
        << "  Seed           : " << result.seed_used
        << (result.deterministic_seed ? " (deterministic)" : " (random)") << '\n'
        << "  Format         : " << measurement_format_to_string(format) << '\n'
        << "  Timestamp UTC  : "
        << (result.measured_at_utc.empty() ? "omitted" : result.measured_at_utc) << '\n';

    if (result.shots == 0 || result.num_qubits == 0 || result.counts.empty()) {
        out << "  Outcomes       : (none)\n";
        return out.str();
    }

    if (max_outcomes_to_show == 0) {
        return out.str();
    }

    std::vector<std::pair<std::size_t, std::size_t>> ranked(
        result.counts.begin(), result.counts.end());
    std::sort(
        ranked.begin(), ranked.end(),
        [](const auto& a, const auto& b) {
            if (a.second != b.second) {
                return a.second > b.second;
            }
            return a.first < b.first;
        });

    out << "  Outcomes (sorted by frequency):\n";
    const std::size_t limit = std::min(max_outcomes_to_show, ranked.size());
    const double inv_shots = 100.0 / static_cast<double>(result.shots);

    for (std::size_t i = 0; i < limit; ++i) {
        const std::size_t basis_idx = ranked[i].first;
        const std::size_t count = ranked[i].second;
        out << "    " << format_outcome_label(basis_idx, result.num_qubits, format)
            << " : " << count << "  ("
            << std::fixed << std::setprecision(2)
            << (static_cast<double>(count) * inv_shots) << "%)\n";
    }

    if (ranked.size() > limit) {
        out << "    ... (" << (ranked.size() - limit) << " more outcomes hidden)\n";
    }
    return out.str();
}

std::string format_measurement_result(
    const MeasurementResult& result,
    std::string_view format_name,
    std::size_t max_outcomes_to_show) {
    return format_measurement_result(
        result, parse_measurement_format(format_name), max_outcomes_to_show);
}

std::string format_measurement_result(
    const MeasurementResult& result,
    const char* format_name,
    std::size_t max_outcomes_to_show) {
    return format_measurement_result(
        result, parse_measurement_format(format_name), max_outcomes_to_show);
}

std::uint64_t total_reported_measurements() noexcept {
    return measurement_id_counter().load(std::memory_order_relaxed) - 1U;
}

bool are_measurement_counters_lock_free() noexcept {
    return measurement_id_counter().is_lock_free() &&
           entropy_nonce_counter().is_lock_free();
}

}  // namespace qsim