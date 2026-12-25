#pragma once

#include "qsim/QSimRuntime.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace qsim {

using Complex = std::complex<double>;

// Represents an N-qubit pure quantum state as a flat contiguous array of 2^N
// complex amplitudes.
//
// Thread-safety design:
// - Separate StateVector instances share no mutable state with each other.
// - Concurrent const reads (amplitude, probability, raw_data const) are safe.
// - Concurrent writes to the SAME StateVector must be externally synchronized
//   (or restricted to disjoint indices inside OpenMP gate kernels).
// - Avoid storing StateVector as a global static variable to prevent static
//   destruction order issues with QSimRuntime.
class StateVector {
public:
    // Flexible constructors:
    // 1. Default label ("unnamed_state") and default memory cap (26 qubits).
    explicit StateVector(std::size_t num_qubits);

    // 2. Accepts std::string and std::string_view labels.
    StateVector(
        std::size_t num_qubits,
        std::string_view label,
        std::size_t max_allowed_qubits = QSimRuntime::kDefaultMaxQubits);

    // 3. Explicit const char* overload catches nullptr safely without UB.
    StateVector(
        std::size_t num_qubits,
        const char* label,
        std::size_t max_allowed_qubits = QSimRuntime::kDefaultMaxQubits);

    // Full Rule of Five so QSimRuntime's atomic counters remain exact across
    // copies, moves, assignments, and destruction.
    StateVector(const StateVector& other);
    StateVector& operator=(const StateVector& other);
    StateVector(StateVector&& other) noexcept;
    StateVector& operator=(StateVector&& other) noexcept;
    ~StateVector() noexcept;

    void swap(StateVector& other) noexcept;

    // Immutable metadata accessors (const — safe to read concurrently).
    std::uint64_t id() const noexcept;
    std::size_t num_qubits() const noexcept;
    std::size_t size() const noexcept;
    std::size_t num_bytes() const noexcept;
    const std::string& label() const noexcept;
    const std::string& created_at_utc() const noexcept;

    // Read-only view of the full state vector (prevents accidental mutation).
    const std::vector<Complex>& amplitudes() const noexcept;

    // Bounds-checked element access and probability calculation.
    Complex amplitude(std::size_t basis_index) const;
    double probability(std::size_t basis_index) const;

    // Flexible human-readable ket lookups (e.g., "01", "|01>", " 0b01 ", "0B01").
    // Named separately from amplitude(size_t) so amplitude(0) is never ambiguous.
    Complex amplitude_for_basis(std::string_view basis_label) const;
    Complex amplitude_for_basis(const char* basis_label) const;

    // Checked mutation: verifies index bounds and rejects NaN / Inf values.
    // Deliberately avoids timestamp syscalls to keep latency minimal.
    void set_amplitude(std::size_t basis_index, Complex value);

    // Low-latency unchecked accessors reserved for validated HPC inner loops
    // (used by Gates.cpp and OpenMP kernels starting in Piece 2).
    Complex& unsafe_at(std::size_t basis_index) noexcept;
    const Complex& unsafe_at(std::size_t basis_index) const noexcept;
    Complex* raw_data() noexcept;
    const Complex* raw_data() const noexcept;

    // Resets state in place to |0...0> with zero heap reallocation.
    void reset() noexcept;

    // Normalization utilities.
    double total_probability() const noexcept;
    bool is_normalized(double tolerance = QSimRuntime::kDefaultNormTolerance) const;
    void normalize();

    // Real-world formatted multi-line report (truncated for large states).
    std::string format_summary(
        std::size_t max_terms_to_show = 8,
        double zero_threshold = 1e-12) const;

    // Static pure helpers for safe dimension math and ket string conversion.
    static std::size_t calculate_state_size(
        std::size_t num_qubits,
        std::size_t max_allowed_qubits = QSimRuntime::kDefaultMaxQubits);

    static std::size_t parse_basis_index(
        std::string_view basis_label,
        std::size_t expected_qubits);

    static std::size_t parse_basis_index(
        const char* basis_label,
        std::size_t expected_qubits);

    static std::string format_basis_state(
        std::size_t basis_index,
        std::size_t num_qubits);

private:
    // Shared internal helper called by all constructors so validation,
    // allocation, error handling, and telemetry stay in exactly one place.
    void initialize(
        std::size_t num_qubits,
        std::string_view label,
        std::size_t max_allowed_qubits);

    std::uint64_t id_{0};
    std::size_t num_qubits_{0};
    std::string label_;
    std::string created_at_utc_;
    std::vector<Complex> amplitudes_;
};

}  // namespace qsim