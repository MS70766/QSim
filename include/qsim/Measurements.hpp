#pragma once

#include "qsim/ParallelConfig.hpp"
#include "qsim/StateVector.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace qsim {

enum class MeasurementFormat {
    Ket,           // e.g., |01>
    Bitstring,     // e.g., 01
    BinaryPrefix   // e.g., 0b01
};

struct MeasurementOptions {
    std::size_t shots{1024};
    bool use_seed{false};
    std::uint64_t seed{0};
    bool include_timestamp{true};  // Set false in hot loops to skip clock syscalls.
    double norm_tolerance{QSimRuntime::kDefaultNormTolerance};
    MeasurementFormat format{MeasurementFormat::Ket};
    ParallelOptions parallel{};    // Adaptive OpenMP sampling policy.
};

struct MeasurementResult {
    std::uint64_t measurement_id{0};
    std::size_t shots{0};
    std::size_t num_qubits{0};
    std::uint64_t seed_used{0};
    bool deterministic_seed{false};
    std::size_t threads_used{1};
    bool ran_in_parallel{false};
    std::string state_label;
    std::string measured_at_utc;
    std::map<std::size_t, std::size_t> counts;
};

inline constexpr std::size_t kMaxMeasurementShots = 100000000ULL;

std::vector<double> build_cdf(
    const StateVector& state,
    double norm_tolerance = QSimRuntime::kDefaultNormTolerance);

std::size_t sample_index_from_cdf(
    const std::vector<double>& cdf,
    std::mt19937_64& rng);

MeasurementResult measure_state(
    const StateVector& state,
    const MeasurementOptions& options = {});

MeasurementResult measure_state(
    const StateVector& state,
    std::size_t shots);

MeasurementResult measure_state(
    const StateVector& state,
    std::size_t shots,
    std::uint64_t seed,
    bool include_timestamp = true);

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