#pragma once

#include "qsim/StateVector.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace qsim {

// Output styles for basis-state bitstrings in formatted reports.
enum class MeasurementFormat {
    Ket,           // e.g., |01>
    Bitstring,     // e.g., 01
    BinaryPrefix   // e.g., 0b01
};

// Configuration bundle for flexible measurement calls.
struct MeasurementOptions {
    std::size_t shots{1024};
    bool use_seed{false};
    std::uint64_t seed{0};
    bool include_timestamp{true};  // Set false in hot loops to skip clock syscalls.
    double norm_tolerance{QSimRuntime::kDefaultNormTolerance};
    MeasurementFormat format{MeasurementFormat::Ket};
};

// Immutable value-copy snapshot returned by measure_state().
// Returning by value avoids exposing references to shared mutable state.
struct MeasurementResult {
    std::uint64_t measurement_id{0};
    std::size_t shots{0};
    std::size_t num_qubits{0};
    std::uint64_t seed_used{0};
    bool deterministic_seed{false};
    std::string state_label;
    std::string measured_at_utc;             // Empty when include_timestamp == false.
    std::map<std::size_t, std::size_t> counts;  // basis_index -> shot count (non-zero only)
};

// Safety cap guarding against accidental negative-to-unsigned wraparound
// (e.g., passing -1 as std::size_t) or accidental multi-minute runs.
inline constexpr std::size_t kMaxMeasurementShots = 100000000ULL;

// ============================================================================
// Low-level reusable sampling kernels (best for repeated sampling hot loops)
// ============================================================================

// Builds a normalized cumulative distribution function (CDF) of length 2^N.
// Validates state health, finiteness, and normalization within norm_tolerance.
std::vector<double> build_cdf(
    const StateVector& state,
    double norm_tolerance = QSimRuntime::kDefaultNormTolerance);

// Draws a single basis index in O(N) time using binary search (std::upper_bound).
// Caller supplies its own RNG so concurrent threads never share mutable RNG state.
// Note: expects a valid CDF produced by build_cdf(); checks only cdf.empty() here
// to keep per-shot latency minimal.
std::size_t sample_index_from_cdf(
    const std::vector<double>& cdf,
    std::mt19937_64& rng);

// ============================================================================
// High-level measurement API (unambiguous overloads)
// ============================================================================
// Thread-safety:
// - Read-only access to 'state' (concurrent measurements of the same immutable
//   StateVector from multiple threads are safe).
// - No shared global RNG; every call constructs its own stack-local mt19937_64.

// Full options struct (handles shots, seeding, timestamp toggle, tolerance, format).
MeasurementResult measure_state(
    const StateVector& state,
    const MeasurementOptions& options = {});

// Convenience unseeded overload (generates a mixed per-call seed).
MeasurementResult measure_state(
    const StateVector& state,
    std::size_t shots);

// Deterministic seeded overload (kept separate from const char* format APIs so
// passing seed = 0 is never ambiguous with nullptr).
MeasurementResult measure_state(
    const StateVector& state,
    std::size_t shots,
    std::uint64_t seed,
    bool include_timestamp = true);

// Format-aware string overloads (case-insensitive, whitespace-trimmed).
// Explicit const char* overload safely catches nullptr before string_view creation.
MeasurementResult measure_state_with_format(
    const StateVector& state,
    std::size_t shots,
    std::string_view format_name,
    bool include_timestamp = true);
MeasurementResult measure_state_with_format(
    const StateVector& state,
    std::size_t shots,
    const char* format_name,
    bool include_timestamp = true);

// ============================================================================
// Parsing, formatting, and lock-free telemetry utilities
// ============================================================================
MeasurementFormat parse_measurement_format(std::string_view raw_name);
MeasurementFormat parse_measurement_format(const char* raw_name);
const char* measurement_format_to_string(MeasurementFormat format) noexcept;

std::string format_outcome_label(
    std::size_t basis_index,
    std::size_t num_qubits,
    MeasurementFormat format = MeasurementFormat::Ket);

std::string format_measurement_result(
    const MeasurementResult& result,
    MeasurementFormat format = MeasurementFormat::Ket,
    std::size_t max_outcomes_to_show = 16);
std::string format_measurement_result(
    const MeasurementResult& result,
    std::string_view format_name,
    std::size_t max_outcomes_to_show = 16);
std::string format_measurement_result(
    const MeasurementResult& result,
    const char* format_name,
    std::size_t max_outcomes_to_show = 16);

std::uint64_t total_reported_measurements() noexcept;
bool are_measurement_counters_lock_free() noexcept;

}  // namespace qsim