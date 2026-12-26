#pragma once

#include "qsim/StateVector.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace qsim {

// Supported single-qubit unitary gates (Piece 2).
// Using enum class prevents accidental implicit conversions from integers.
enum class GateType {
    X,
    Y,
    Z,
    H,
    RZ
};

// Supported two-qubit controlled gates (Piece 3).
enum class TwoQubitGateType {
    CNOT,
    CZ
};

// Value-copy audit record returned by apply_two_qubit_gate_with_receipt().
// Returning a copy avoids exposing references to any shared mutable state.
// Hot kernels (apply_cnot / apply_cz) skip building this struct to avoid
// string allocation and clock-syscall latency.
struct GateExecutionReceipt {
    std::uint64_t operation_id{0};
    std::string gate_name;
    std::size_t control{0};
    std::size_t target{0};
    std::size_t qubit_count{0};
    std::size_t pairs_touched{0};
    std::string state_label;
    std::string executed_at_utc;  // Empty when include_timestamp == false.
};

// ============================================================================
// Piece 2: Single-qubit gates
// ============================================================================
// Bit convention across the entire library:
// - qubit 0 is the rightmost (least significant) bit in |q_{N-1}...q_1 q_0>.
// - qubit N - 1 is the leftmost (most significant) bit.
//
// Thread-safety:
// - All gate kernels are stateless (no shared mutable global buffers).
// - Different threads may operate on DIFFERENT StateVector objects concurrently.
// - Never invoke two mutating gates concurrently on the SAME StateVector.

// Direct low-overhead kernels (preferred inside HPC/circuit loops):
void apply_x(StateVector& state, std::size_t target);
void apply_y(StateVector& state, std::size_t target);
void apply_z(StateVector& state, std::size_t target);
void apply_h(StateVector& state, std::size_t target);
void apply_rz(StateVector& state, std::size_t target, double theta_radians);

// Flexible enum-based dispatchers:
void apply_gate(StateVector& state, GateType gate, std::size_t target);
void apply_gate(
    StateVector& state,
    GateType gate,
    std::size_t target,
    double theta_radians);

// Flexible case-insensitive, whitespace-trimmed string dispatchers:
// Explicit const char* overloads catch nullptr before std::string_view creation.
void apply_gate(
    StateVector& state,
    std::string_view gate_name,
    std::size_t target);
void apply_gate(
    StateVector& state,
    const char* gate_name,
    std::size_t target);
void apply_gate(
    StateVector& state,
    std::string_view gate_name,
    std::size_t target,
    double theta_radians);
void apply_gate(
    StateVector& state,
    const char* gate_name,
    std::size_t target,
    double theta_radians);

GateType parse_gate_type(std::string_view raw_name);
GateType parse_gate_type(const char* raw_name);
const char* gate_to_string(GateType gate) noexcept;

// ============================================================================
// Piece 3: Two-qubit controlled gates & entanglement builders
// ============================================================================
// Named distinctly from apply_gate() so integer arguments like
// (state, "cnot", 0, 1) cannot collide with (state, "rz", 0, angle_double).

// Direct low-overhead kernels (zero heap allocation, zero clock syscalls):
void apply_cnot(StateVector& state, std::size_t control, std::size_t target);
void apply_cz(StateVector& state, std::size_t control, std::size_t target);

// Flexible enum and case-insensitive string dispatchers:
// Accepted aliases:
// - CNOT: "cnot", "cx", "controlled_not", "controlled not", "controlled-not"
// - CZ  : "cz", "cphase", "controlled_z", "controlled z", "controlled-z"
void apply_two_qubit_gate(
    StateVector& state,
    TwoQubitGateType gate,
    std::size_t control,
    std::size_t target);
void apply_two_qubit_gate(
    StateVector& state,
    std::string_view gate_name,
    std::size_t control,
    std::size_t target);
void apply_two_qubit_gate(
    StateVector& state,
    const char* gate_name,
    std::size_t control,
    std::size_t target);

// Optional audited API for logging/debugging/admissions demos:
// - Assigns a unique ID via a lock-free atomic increment only AFTER execution succeeds.
// - Captures an ISO-8601 UTC timestamp ONLY when include_timestamp == true.
GateExecutionReceipt apply_two_qubit_gate_with_receipt(
    StateVector& state,
    TwoQubitGateType gate,
    std::size_t control,
    std::size_t target,
    bool include_timestamp = true);
GateExecutionReceipt apply_two_qubit_gate_with_receipt(
    StateVector& state,
    std::string_view gate_name,
    std::size_t control,
    std::size_t target,
    bool include_timestamp = true);
GateExecutionReceipt apply_two_qubit_gate_with_receipt(
    StateVector& state,
    const char* gate_name,
    std::size_t control,
    std::size_t target,
    bool include_timestamp = true);

// Reusable entanglement circuit builders (validate BEFORE resetting state):
// - prepare_bell_state: resets to |0...0>, applies H(control), then CNOT(control, target).
//   Requires num_qubits >= 2 and control != target.
void prepare_bell_state(
    StateVector& state,
    std::size_t control = 0,
    std::size_t target = 1);

// - prepare_ghz_state: resets to |0...0>, applies H(0), then chains CNOT(i, i+1).
//   Produces (|0...0> + |1...1>) / sqrt(2). Requires num_qubits >= 3.
void prepare_ghz_state(StateVector& state);

// Parsing, formatting, and lock-free telemetry utilities:
TwoQubitGateType parse_two_qubit_gate_type(std::string_view raw_name);
TwoQubitGateType parse_two_qubit_gate_type(const char* raw_name);
const char* gate_to_string(TwoQubitGateType gate) noexcept;

std::string format_gate_receipt(const GateExecutionReceipt& receipt);
std::uint64_t total_reported_two_qubit_ops() noexcept;
bool are_gate_counters_lock_free() noexcept;

}  // namespace qsim