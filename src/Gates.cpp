#include "qsim/Gates.hpp"
#include "qsim/QSimRuntime.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace qsim {
namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;

void validate_single_qubit_target(const StateVector& state, std::size_t target) {
    if (state.num_qubits() == 0 || state.size() == 0) {
        QSimRuntime::instance().record_validation_error();
        throw std::logic_error("Cannot apply gate to a moved-from StateVector.");
    }

    if (target >= state.num_qubits()) {
        QSimRuntime::instance().record_validation_error();
        throw std::out_of_range(
            "Target qubit index " + std::to_string(target) +
            " is out of range for a " + std::to_string(state.num_qubits()) +
            "-qubit state.");
    }
}

void validate_angle(double theta_radians) {
    if (!std::isfinite(theta_radians)) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Rotation angle must be a finite number in radians (NaN/Inf rejected).");
    }
}

}  // namespace

void apply_x(StateVector& state, std::size_t target) {
    validate_single_qubit_target(state, target);

    Complex* data = state.raw_data();
    const std::size_t dim = state.size();
    const std::size_t step = std::size_t{1} << target;
    const std::size_t stride = step << 1;

    for (std::size_t block = 0; block < dim; block += stride) {
        const std::size_t pair_base = block + step;
        for (std::size_t offset = 0; offset < step; ++offset) {
            std::swap(data[block + offset], data[pair_base + offset]);
        }
    }
}

void apply_y(StateVector& state, std::size_t target) {
    validate_single_qubit_target(state, target);

    Complex* data = state.raw_data();
    const std::size_t dim = state.size();
    const std::size_t step = std::size_t{1} << target;
    const std::size_t stride = step << 1;

    for (std::size_t block = 0; block < dim; block += stride) {
        const std::size_t pair_base = block + step;
        for (std::size_t offset = 0; offset < step; ++offset) {
            const std::size_t idx0 = block + offset;
            const std::size_t idx1 = pair_base + offset;

            const Complex a0 = data[idx0];
            const Complex a1 = data[idx1];

            data[idx0] = Complex{a1.imag(), -a1.real()};
            data[idx1] = Complex{-a0.imag(), a0.real()};
        }
    }
}

void apply_z(StateVector& state, std::size_t target) {
    validate_single_qubit_target(state, target);

    Complex* data = state.raw_data();
    const std::size_t dim = state.size();
    const std::size_t step = std::size_t{1} << target;
    const std::size_t stride = step << 1;

    for (std::size_t block = 0; block < dim; block += stride) {
        const std::size_t pair_base = block + step;
        for (std::size_t offset = 0; offset < step; ++offset) {
            const std::size_t idx1 = pair_base + offset;
            data[idx1] = -data[idx1];
        }
    }
}

void apply_h(StateVector& state, std::size_t target) {
    validate_single_qubit_target(state, target);

    Complex* data = state.raw_data();
    const std::size_t dim = state.size();
    const std::size_t step = std::size_t{1} << target;
    const std::size_t stride = step << 1;

    for (std::size_t block = 0; block < dim; block += stride) {
        const std::size_t pair_base = block + step;
        for (std::size_t offset = 0; offset < step; ++offset) {
            const std::size_t idx0 = block + offset;
            const std::size_t idx1 = pair_base + offset;

            const Complex a0 = data[idx0];
            const Complex a1 = data[idx1];

            data[idx0] = (a0 + a1) * kInvSqrt2;
            data[idx1] = (a0 - a1) * kInvSqrt2;
        }
    }
}

void apply_rz(StateVector& state, std::size_t target, double theta_radians) {
    validate_single_qubit_target(state, target);
    validate_angle(theta_radians);

    if (theta_radians == 0.0) {
        return;
    }

    const double half_angle = theta_radians * 0.5;
    const double cos_half = std::cos(half_angle);
    const double sin_half = std::sin(half_angle);
    const Complex phase0{cos_half, -sin_half};
    const Complex phase1{cos_half, sin_half};

    Complex* data = state.raw_data();
    const std::size_t dim = state.size();
    const std::size_t step = std::size_t{1} << target;
    const std::size_t stride = step << 1;

    for (std::size_t block = 0; block < dim; block += stride) {
        const std::size_t pair_base = block + step;
        for (std::size_t offset = 0; offset < step; ++offset) {
            const std::size_t idx0 = block + offset;
            const std::size_t idx1 = pair_base + offset;
            data[idx0] *= phase0;
            data[idx1] *= phase1;
        }
    }
}

GateType parse_gate_type(const char* raw_name) {
    if (raw_name == nullptr) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Gate name cannot be null.");
    }
    return parse_gate_type(std::string_view(raw_name));
}

GateType parse_gate_type(std::string_view raw_name) {
    std::string normalized;
    try {
        normalized = QSimRuntime::validate_and_normalize_label(raw_name, 32);
    } catch (const std::invalid_argument& ex) {
        throw std::invalid_argument(std::string("Invalid gate name: ") + ex.what());
    }

    if (normalized == "x" || normalized == "not") {
        return GateType::X;
    }
    if (normalized == "y") {
        return GateType::Y;
    }
    if (normalized == "z") {
        return GateType::Z;
    }
    if (normalized == "h" || normalized == "hadamard") {
        return GateType::H;
    }
    if (normalized == "rz") {
        return GateType::RZ;
    }

    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument(
        "Unknown single-qubit gate '" + normalized +
        "'. Supported names: x (not), y, z, h (hadamard), rz.");
}

const char* gate_to_string(GateType gate) noexcept {
    switch (gate) {
        case GateType::X:
            return "X";
        case GateType::Y:
            return "Y";
        case GateType::Z:
            return "Z";
        case GateType::H:
            return "H";
        case GateType::RZ:
            return "RZ";
    }
    return "UNKNOWN";
}

void apply_gate(StateVector& state, GateType gate, std::size_t target) {
    switch (gate) {
        case GateType::X:
            apply_x(state, target);
            return;
        case GateType::Y:
            apply_y(state, target);
            return;
        case GateType::Z:
            apply_z(state, target);
            return;
        case GateType::H:
            apply_h(state, target);
            return;
        case GateType::RZ:
            QSimRuntime::instance().record_validation_error();
            throw std::invalid_argument(
                "Gate 'RZ' requires a rotation angle in radians.");
    }
    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument("Unsupported GateType value.");
}

void apply_gate(
    StateVector& state,
    GateType gate,
    std::size_t target,
    double theta_radians) {
    if (gate == GateType::RZ) {
        apply_rz(state, target, theta_radians);
        return;
    }
    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument(
        std::string("Gate '") + gate_to_string(gate) +
        "' does not accept a rotation angle.");
}

void apply_gate(StateVector& state, std::string_view gate_name, std::size_t target) {
    apply_gate(state, parse_gate_type(gate_name), target);
}

void apply_gate(StateVector& state, const char* gate_name, std::size_t target) {
    apply_gate(state, parse_gate_type(gate_name), target);
}

void apply_gate(
    StateVector& state,
    std::string_view gate_name,
    std::size_t target,
    double theta_radians) {
    apply_gate(state, parse_gate_type(gate_name), target, theta_radians);
}

void apply_gate(
    StateVector& state,
    const char* gate_name,
    std::size_t target,
    double theta_radians) {
    apply_gate(state, parse_gate_type(gate_name), target, theta_radians);
}

}  // namespace qsim