#pragma once

#include "qsim/StateVector.hpp"

#include <cstddef>
#include <string_view>

namespace qsim {

// Supported single-qubit unitary gates for Piece 2.
enum class GateType {
    X,
    Y,
    Z,
    H,
    RZ
};

// Direct low-overhead kernels (best for circuits and HPC loops):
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

// Pure parsing and formatting utilities:
GateType parse_gate_type(std::string_view raw_name);
GateType parse_gate_type(const char* raw_name);
const char* gate_to_string(GateType gate) noexcept;

}  // namespace qsim