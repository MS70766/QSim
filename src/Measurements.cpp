#include "qsim/Measurements.hpp"
#include "qsim/QSimRuntime.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace qsim {
namespace {

// Up to 2^12 = 4096 states (32 KiB histogram of size_t), count into a flat
// contiguous vector so shots do direct array increments instead of tree lookups.
// Above 4096 states, count directly into std::map to avoid huge zero-filled arrays.
constexpr std::size_t kDenseHistogramMaxDim = 4096;

// Function-local static atomic counter (C++11+ guarantees thread-safe one-time
// initialization without a manual mutex). Starts at 1 so ID 0 means "unassigned".
std::atomic<std::uint64_t>& measurement_id_counter() noexcept {
    static std::atomic<std::uint64_t> next_id{1};
    return next_id;
}

std::uint64_t allocate_measurement_id() noexcept {
    return measurement_id_counter().fetch_add(1, std::memory_order_relaxed);
}

// Separate atomic nonce used strictly for mixing unseeded entropy so two threads
// calling unseeded measure_state() in the same nanosecond receive distinct seeds.
std::atomic<std::uint64_t>& entropy_nonce_counter() noexcept {
    static std::atomic<std::uint64_t> nonce{1};
    return nonce;
}

// SplitMix64 mixing function: spreads entropy bits uniformly across all 64 bits.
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
        // Fallback smoothly to clock + atomic nonce if random_device is unavailable.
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

}  // namespace

std::vector<double> build_cdf(const StateVector& state, double norm_tolerance) {
    if (state.num_qubits() == 0 || state.size() == 0) {
        QSimRuntime::instance().record_validation_error();
        throw std::logic_error("Cannot measure a moved-from StateVector.");
    }
    validate_norm_tolerance(norm_tolerance);

    const std::size_t dim = state.size();
    const Complex* data = state.raw_data();

    // Allocate CDF once; wrap OOM cleanly with human-readable byte size.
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

    // Step 1: Accumulate probabilities using std::norm() (skips std::sqrt).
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

    // Step 2: Confirm state is non-zero and normalized within tolerance.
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

    // Step 3: Rescale once via reciprocal multiply if slightly off from 1.0.
    if (running_sum != 1.0) {
        const double inv_sum = 1.0 / running_sum;
        for (std::size_t i = 0; i < last_nonzero; ++i) {
            cdf[i] *= inv_sum;
        }
    }

    // Step 4: Pin the tail from last_nonzero through dim - 1 to exact 1.0 so:
    // - floating-point drift never drops below 1.0 at the end, and
    // - trailing 0%-probability states stay flat and cannot be selected.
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

    // std::upper_bound finds the FIRST entry strictly greater than u.
    // This naturally skips leading/interior 0%-probability flat segments.
    const auto it = std::upper_bound(cdf.begin(), cdf.end(), u);
    if (it != cdf.end()) {
        return static_cast<std::size_t>(it - cdf.begin());
    }

    // Rare defensive fallback (e.g., if a library implementation ever yields u == 1.0):
    // walk back past trailing flat 1.0 slots to land on the last non-zero state.
    std::size_t idx = cdf.size() - 1;
    while (idx > 0 && cdf[idx - 1] >= cdf[idx]) {
        --idx;
    }
    return idx;
}

MeasurementResult measure_state(
    const StateVector& state,
    const MeasurementOptions& options) {
    // Validate inputs FIRST before allocating CDF or burning a measurement ID.
    validate_shot_count(options.shots);
    const std::vector<double> cdf = build_cdf(state, options.norm_tolerance);

    // Stack-local RNG: completely isolated per call (no shared state, no locks).
    const std::uint64_t seed_to_use =
        options.use_seed ? options.seed : generate_unseeded_entropy();
    std::mt19937_64 rng(seed_to_use);

    MeasurementResult result{};
    const std::size_t dim = state.size();

    if (dim <= kDenseHistogramMaxDim) {
        // Fast L1/L2-friendly dense counting path for <= 12 qubits.
        std::vector<std::size_t> histogram(dim, 0);
        for (std::size_t shot = 0; shot < options.shots; ++shot) {
            const std::size_t outcome = sample_index_from_cdf(cdf, rng);
            ++histogram[outcome];
        }
        for (std::size_t idx = 0; idx < dim; ++idx) {
            if (histogram[idx] > 0) {
                result.counts.emplace(idx, histogram[idx]);
            }
        }
    } else {
        // Sparse map path for large states (> 12 qubits) to avoid multi-MiB histograms.
        for (std::size_t shot = 0; shot < options.shots; ++shot) {
            const std::size_t outcome = sample_index_from_cdf(cdf, rng);
            ++result.counts[outcome];
        }
    }

    // Assign ID and optional timestamp strictly AFTER sampling succeeds.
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
        // Reuses QSimRuntime singleton validation (trims, collapses spaces, lowercases).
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
    // Reuses StateVector's validated big-endian ket formatter ("|01>").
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
    // Validate format value up front.
    (void)format_outcome_label(0, 1, format);

    std::ostringstream out;
    out << "Measurement Result\n"
        << "  Measurement ID : " << result.measurement_id << '\n'
        << "  State Label    : "
        << (result.state_label.empty() ? "(unnamed)" : result.state_label) << '\n'
        << "  Qubits         : " << result.num_qubits << '\n'
        << "  Shots          : " << result.shots << '\n'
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

    // Sort a local copy by count descending, tie-breaking by basis index ascending.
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