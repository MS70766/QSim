#pragma once

#include "qsim/ParallelConfig.hpp"
#include "qsim/StateVector.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace qsim {

// Supported single-qubit unitary gates (Piece 2).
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
// Single-qubit gates (with optional OpenMP ParallelOptions)
// ============================================================================
// All existing 2-arg (and 3-arg for RZ) calls keep working unchanged.
// Default mode is ExecutionMode::Auto (skips OpenMP below 12 qubits).

void apply_x(
    StateVector& state,
    std::size_t target,
    const ParallelOptions& options = {});
void apply_y(
    StateVector& state,
    std::size_t target,
    const ParallelOptions& options = {});
void apply_z(
    StateVector& state,
    std::size_t target,
    const ParallelOptions& options = {});
void apply_h(
    StateVector& state,
    std::size_t target,
    const ParallelOptions& options = {});
void apply_rz(
    StateVector& state,
    std::size_t target,
    double theta_radians,
    const ParallelOptions& options = {});

// Flexible enum and string dispatchers (kept free of extra default {} overloads
// to avoid brace-init ambiguity with double angle parameters).
void apply_gate(StateVector& state, GateType gate, std::size_t target);
void apply_gate(
    StateVector& state,
    GateType gate,
    std::size_t target,
    double theta_radians);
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

// Explicit ParallelOptions dispatchers for single-qubit enum/string APIs.
void apply_gate_with_options(
    StateVector& state,
    GateType gate,
    std::size_t target,
    const ParallelOptions& options);
void apply_gate_with_options(
    StateVector& state,
    GateType gate,
    std::size_t target,
    double theta_radians,
    const ParallelOptions& options);
void apply_gate_with_options(
    StateVector& state,
    std::string_view gate_name,
    std::size_t target,
    const ParallelOptions& options);
void apply_gate_with_options(
    StateVector& state,
    const char* gate_name,
    std::size_t target,
    const ParallelOptions& options);
void apply_gate_with_options(
    StateVector& state,
    std::string_view gate_name,
    std::size_t target,
    double theta_radians,
    const ParallelOptions& options);
void apply_gate_with_options(
    StateVector& state,
    const char* gate_name,
    std::size_t target,
    double theta_radians,
    const ParallelOptions& options);

GateType parse_gate_type(std::string_view raw_name);
GateType parse_gate_type(const char* raw_name);
const char* gate_to_string(GateType gate) noexcept;

// ============================================================================
// Two-qubit controlled gates & entanglement builders
// ============================================================================
void apply_cnot(
    StateVector& state,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options = {});
void apply_cz(
    StateVector& state,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options = {});

void apply_two_qubit_gate(
    StateVector& state,
    TwoQubitGateType gate,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options = {});
void apply_two_qubit_gate(
    StateVector& state,
    std::string_view gate_name,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options = {});
void apply_two_qubit_gate(
    StateVector& state,
    const char* gate_name,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options = {});

GateExecutionReceipt apply_two_qubit_gate_with_receipt(
    StateVector& state,
    TwoQubitGateType gate,
    std::size_t control,
    std::size_t target,
    bool include_timestamp = true,
    const ParallelOptions& options = {});
GateExecutionReceipt apply_two_qubit_gate_with_receipt(
    StateVector& state,
    std::string_view gate_name,
    std::size_t control,
    std::size_t target,
    bool include_timestamp = true,
    const ParallelOptions& options = {});
GateExecutionReceipt apply_two_qubit_gate_with_receipt(
    StateVector& state,
    const char* gate_name,
    std::size_t control,
    std::size_t target,
    bool include_timestamp = true,
    const ParallelOptions& options = {});

void prepare_bell_state(
    StateVector& state,
    std::size_t control = 0,
    std::size_t target = 1,
    const ParallelOptions& options = {});

void prepare_ghz_state(
    StateVector& state,
    const ParallelOptions& options = {});

TwoQubitGateType parse_two_qubit_gate_type(std::string_view raw_name);
TwoQubitGateType parse_two_qubit_gate_type(const char* raw_name);
const char* gate_to_string(TwoQubitGateType gate) noexcept;

std::string format_gate_receipt(const GateExecutionReceipt& receipt);
std::uint64_t total_reported_two_qubit_ops() noexcept;
bool are_gate_counters_lock_free() noexcept;

}  // namespace qsim