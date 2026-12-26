#include "qsim/Gates.hpp"
#include "qsim/QSimRuntime.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace qsim {
namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;

std::atomic<std::uint64_t>& gate_op_id_counter() noexcept {
    static std::atomic<std::uint64_t> next_op_id{1};
    return next_op_id;
}

std::uint64_t allocate_gate_operation_id() noexcept {
    return gate_op_id_counter().fetch_add(1, std::memory_order_relaxed);
}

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

void validate_two_qubit_indices(
    const StateVector& state,
    std::size_t control,
    std::size_t target) {
    const std::size_t n = state.num_qubits();
    if (n == 0 || state.size() == 0) {
        QSimRuntime::instance().record_validation_error();
        throw std::logic_error("Cannot apply gate to a moved-from StateVector.");
    }

    if (n < 2) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Two-qubit gate requires a state vector with at least 2 qubits.");
    }

    if (control >= n) {
        QSimRuntime::instance().record_validation_error();
        throw std::out_of_range(
            "Control qubit index " + std::to_string(control) +
            " is out of range for a " + std::to_string(n) + "-qubit state.");
    }

    if (target >= n) {
        QSimRuntime::instance().record_validation_error();
        throw std::out_of_range(
            "Target qubit index " + std::to_string(target) +
            " is out of range for a " + std::to_string(n) + "-qubit state.");
    }

    if (control == target) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Control and target qubits must be different (both were " +
            std::to_string(control) + ").");
    }
}

// Inserts two 0-bits into pair_idx at low_bit and high_bit (low_bit < high_bit).
std::size_t insert_two_zero_bits(
    std::size_t pair_idx,
    std::size_t low_bit,
    std::size_t high_bit,
    std::size_t low_mask,
    std::size_t high_mask) noexcept {
    // Step 1: Insert 0 at low_bit.
    const std::size_t low_lower_part = pair_idx & low_mask;
    const std::size_t low_upper_part = (pair_idx >> low_bit) << (low_bit + 1U);
    const std::size_t with_low_zero = low_upper_part | low_lower_part;

    // Step 2: Insert 0 at high_bit.
    const std::size_t high_lower_part = with_low_zero & high_mask;
    const std::size_t high_upper_part = (with_low_zero >> high_bit) << (high_bit + 1U);
    return high_upper_part | high_lower_part;
}

// Reusable 2-case OpenMP dispatcher for any single-qubit pair kernel:
// - Case A (num_blocks >= threads): splits outer blocks (good cache locality).
// - Case B (num_blocks < threads, e.g. highest qubit): splits inner offsets
//   so every worker thread gets real work instead of leaving cores idle.
// Uses signed std::ptrdiff_t loop counters for broad OpenMP compatibility.
template <typename PairKernel>
void execute_single_qubit_kernel(
    StateVector& state,
    std::size_t target,
    const ParallelOptions& options,
    PairKernel&& pair_kernel) {
    const std::size_t dim = state.size();
    const std::size_t step = std::size_t{1} << target;
    const std::size_t stride = step << 1U;
    const std::size_t num_blocks = dim / stride;
    const std::size_t num_pairs = dim >> 1U;

    const ParallelExecutionPlan plan =
        resolve_parallel_plan(state.num_qubits(), num_pairs, options);

    Complex* data = state.raw_data();

    if (!plan.use_parallel) {
        for (std::size_t block = 0; block < dim; block += stride) {
            const std::size_t pair_base = block + step;
            for (std::size_t offset = 0; offset < step; ++offset) {
                pair_kernel(data, block + offset, pair_base + offset);
            }
        }
        return;
    }

    const int omp_threads = static_cast<int>(plan.threads_to_use);
    const std::ptrdiff_t n_blocks = static_cast<std::ptrdiff_t>(num_blocks);

    if (num_blocks >= plan.threads_to_use) {
        // Case A: Enough blocks to give every thread a contiguous range of blocks.
        #pragma omp parallel for schedule(static) num_threads(omp_threads)
        for (std::ptrdiff_t b = 0; b < n_blocks; ++b) {
            const std::size_t block = static_cast<std::size_t>(b) * stride;
            const std::size_t pair_base = block + step;
            for (std::size_t offset = 0; offset < step; ++offset) {
                pair_kernel(data, block + offset, pair_base + offset);
            }
        }
    } else {
        // Case B: Very high qubit (only 1 or a few large blocks) - split inner offsets.
        const std::ptrdiff_t n_step = static_cast<std::ptrdiff_t>(step);
        for (std::size_t block = 0; block < dim; block += stride) {
            const std::size_t pair_base = block + step;
            #pragma omp parallel for schedule(static) num_threads(omp_threads)
            for (std::ptrdiff_t off = 0; off < n_step; ++off) {
                const std::size_t offset = static_cast<std::size_t>(off);
                pair_kernel(data, block + offset, pair_base + offset);
            }
        }
    }
}

}  // namespace

// ============================================================================
// Single-qubit gate implementations
// ============================================================================

void apply_x(StateVector& state, std::size_t target, const ParallelOptions& options) {
    validate_single_qubit_target(state, target);
    execute_single_qubit_kernel(
        state, target, options,
        [](Complex* data, std::size_t idx0, std::size_t idx1) noexcept {
            std::swap(data[idx0], data[idx1]);
        });
}

void apply_y(StateVector& state, std::size_t target, const ParallelOptions& options) {
    validate_single_qubit_target(state, target);
    execute_single_qubit_kernel(
        state, target, options,
        [](Complex* data, std::size_t idx0, std::size_t idx1) noexcept {
            const Complex a0 = data[idx0];
            const Complex a1 = data[idx1];
            data[idx0] = Complex{a1.imag(), -a1.real()};
            data[idx1] = Complex{-a0.imag(), a0.real()};
        });
}

void apply_z(StateVector& state, std::size_t target, const ParallelOptions& options) {
    validate_single_qubit_target(state, target);
    execute_single_qubit_kernel(
        state, target, options,
        [](Complex* data, std::size_t /*idx0*/, std::size_t idx1) noexcept {
            // Skip reading/writing idx0 to reduce memory traffic.
            data[idx1] = -data[idx1];
        });
}

void apply_h(StateVector& state, std::size_t target, const ParallelOptions& options) {
    validate_single_qubit_target(state, target);
    execute_single_qubit_kernel(
        state, target, options,
        [](Complex* data, std::size_t idx0, std::size_t idx1) noexcept {
            const Complex a0 = data[idx0];
            const Complex a1 = data[idx1];
            data[idx0] = (a0 + a1) * kInvSqrt2;
            data[idx1] = (a0 - a1) * kInvSqrt2;
        });
}

void apply_rz(
    StateVector& state,
    std::size_t target,
    double theta_radians,
    const ParallelOptions& options) {
    // Validate everything BEFORE zero-angle fast-return so bad options always throw.
    validate_single_qubit_target(state, target);
    validate_angle(theta_radians);
    validate_parallel_options(options);

    if (theta_radians == 0.0) {
        return;
    }

    const double half_angle = theta_radians * 0.5;
    const double cos_half = std::cos(half_angle);
    const double sin_half = std::sin(half_angle);
    const Complex phase0{cos_half, -sin_half};
    const Complex phase1{cos_half, sin_half};

    execute_single_qubit_kernel(
        state, target, options,
        [phase0, phase1](Complex* data, std::size_t idx0, std::size_t idx1) noexcept {
            data[idx0] *= phase0;
            data[idx1] *= phase1;
        });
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
    apply_gate_with_options(state, gate, target, ParallelOptions{});
}

void apply_gate(
    StateVector& state,
    GateType gate,
    std::size_t target,
    double theta_radians) {
    apply_gate_with_options(state, gate, target, theta_radians, ParallelOptions{});
}

void apply_gate(StateVector& state, std::string_view gate_name, std::size_t target) {
    apply_gate_with_options(state, parse_gate_type(gate_name), target, ParallelOptions{});
}

void apply_gate(StateVector& state, const char* gate_name, std::size_t target) {
    apply_gate_with_options(state, parse_gate_type(gate_name), target, ParallelOptions{});
}

void apply_gate(
    StateVector& state,
    std::string_view gate_name,
    std::size_t target,
    double theta_radians) {
    apply_gate_with_options(
        state, parse_gate_type(gate_name), target, theta_radians, ParallelOptions{});
}

void apply_gate(
    StateVector& state,
    const char* gate_name,
    std::size_t target,
    double theta_radians) {
    apply_gate_with_options(
        state, parse_gate_type(gate_name), target, theta_radians, ParallelOptions{});
}

void apply_gate_with_options(
    StateVector& state,
    GateType gate,
    std::size_t target,
    const ParallelOptions& options) {
    switch (gate) {
        case GateType::X:
            apply_x(state, target, options);
            return;
        case GateType::Y:
            apply_y(state, target, options);
            return;
        case GateType::Z:
            apply_z(state, target, options);
            return;
        case GateType::H:
            apply_h(state, target, options);
            return;
        case GateType::RZ:
            QSimRuntime::instance().record_validation_error();
            throw std::invalid_argument(
                "Gate 'RZ' requires a rotation angle in radians.");
    }
    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument("Unsupported GateType value.");
}

void apply_gate_with_options(
    StateVector& state,
    GateType gate,
    std::size_t target,
    double theta_radians,
    const ParallelOptions& options) {
    if (gate == GateType::RZ) {
        apply_rz(state, target, theta_radians, options);
        return;
    }
    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument(
        std::string("Gate '") + gate_to_string(gate) +
        "' does not accept a rotation angle.");
}

void apply_gate_with_options(
    StateVector& state,
    std::string_view gate_name,
    std::size_t target,
    const ParallelOptions& options) {
    apply_gate_with_options(state, parse_gate_type(gate_name), target, options);
}

void apply_gate_with_options(
    StateVector& state,
    const char* gate_name,
    std::size_t target,
    const ParallelOptions& options) {
    apply_gate_with_options(state, parse_gate_type(gate_name), target, options);
}

void apply_gate_with_options(
    StateVector& state,
    std::string_view gate_name,
    std::size_t target,
    double theta_radians,
    const ParallelOptions& options) {
    apply_gate_with_options(
        state, parse_gate_type(gate_name), target, theta_radians, options);
}

void apply_gate_with_options(
    StateVector& state,
    const char* gate_name,
    std::size_t target,
    double theta_radians,
    const ParallelOptions& options) {
    apply_gate_with_options(
        state, parse_gate_type(gate_name), target, theta_radians, options);
}

// ============================================================================
// Two-qubit controlled gate implementations
// ============================================================================

void apply_cnot(
    StateVector& state,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options) {
    validate_two_qubit_indices(state, control, target);

    const std::size_t low_bit = (control < target) ? control : target;
    const std::size_t high_bit = (control < target) ? target : control;
    const std::size_t low_mask = (std::size_t{1} << low_bit) - 1U;
    const std::size_t high_mask = (std::size_t{1} << high_bit) - 1U;
    const std::size_t control_mask = std::size_t{1} << control;
    const std::size_t target_mask = std::size_t{1} << target;

    const std::size_t num_pairs = state.size() >> 2U;  // Exact count: 2^(N-2)
    const ParallelExecutionPlan plan =
        resolve_parallel_plan(state.num_qubits(), num_pairs, options);
    Complex* data = state.raw_data();

    if (!plan.use_parallel) {
        for (std::size_t pair_idx = 0; pair_idx < num_pairs; ++pair_idx) {
            const std::size_t base =
                insert_two_zero_bits(pair_idx, low_bit, high_bit, low_mask, high_mask);
            const std::size_t idx0 = base | control_mask;
            const std::size_t idx1 = idx0 | target_mask;
            std::swap(data[idx0], data[idx1]);
        }
        return;
    }

    const int omp_threads = static_cast<int>(plan.threads_to_use);
    const std::ptrdiff_t n_pairs = static_cast<std::ptrdiff_t>(num_pairs);

    // Every pair_idx maps to two unique disjoint slots -> race-free OpenMP loop.
    #pragma omp parallel for schedule(static) num_threads(omp_threads)
    for (std::ptrdiff_t p = 0; p < n_pairs; ++p) {
        const std::size_t pair_idx = static_cast<std::size_t>(p);
        const std::size_t base =
            insert_two_zero_bits(pair_idx, low_bit, high_bit, low_mask, high_mask);
        const std::size_t idx0 = base | control_mask;
        const std::size_t idx1 = idx0 | target_mask;
        std::swap(data[idx0], data[idx1]);
    }
}

void apply_cz(
    StateVector& state,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options) {
    validate_two_qubit_indices(state, control, target);

    const std::size_t low_bit = (control < target) ? control : target;
    const std::size_t high_bit = (control < target) ? target : control;
    const std::size_t low_mask = (std::size_t{1} << low_bit) - 1U;
    const std::size_t high_mask = (std::size_t{1} << high_bit) - 1U;
    const std::size_t both_mask =
        (std::size_t{1} << control) | (std::size_t{1} << target);

    const std::size_t num_entries = state.size() >> 2U;  // Touches only 1/4 of states.
    const ParallelExecutionPlan plan =
        resolve_parallel_plan(state.num_qubits(), num_entries, options);
    Complex* data = state.raw_data();

    if (!plan.use_parallel) {
        for (std::size_t pair_idx = 0; pair_idx < num_entries; ++pair_idx) {
            const std::size_t base =
                insert_two_zero_bits(pair_idx, low_bit, high_bit, low_mask, high_mask);
            const std::size_t idx11 = base | both_mask;
            data[idx11] = -data[idx11];
        }
        return;
    }

    const int omp_threads = static_cast<int>(plan.threads_to_use);
    const std::ptrdiff_t n_entries = static_cast<std::ptrdiff_t>(num_entries);

    #pragma omp parallel for schedule(static) num_threads(omp_threads)
    for (std::ptrdiff_t p = 0; p < n_entries; ++p) {
        const std::size_t pair_idx = static_cast<std::size_t>(p);
        const std::size_t base =
            insert_two_zero_bits(pair_idx, low_bit, high_bit, low_mask, high_mask);
        const std::size_t idx11 = base | both_mask;
        data[idx11] = -data[idx11];
    }
}

TwoQubitGateType parse_two_qubit_gate_type(const char* raw_name) {
    if (raw_name == nullptr) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Two-qubit gate name cannot be null.");
    }
    return parse_two_qubit_gate_type(std::string_view(raw_name));
}

TwoQubitGateType parse_two_qubit_gate_type(std::string_view raw_name) {
    std::string normalized;
    try {
        normalized = QSimRuntime::validate_and_normalize_label(raw_name, 32);
    } catch (const std::invalid_argument& ex) {
        throw std::invalid_argument(
            std::string("Invalid two-qubit gate name: ") + ex.what());
    }

    if (normalized == "cnot" || normalized == "cx" ||
        normalized == "controlled_not" || normalized == "controlled not" ||
        normalized == "controlled-not") {
        return TwoQubitGateType::CNOT;
    }
    if (normalized == "cz" || normalized == "cphase" ||
        normalized == "controlled_z" || normalized == "controlled z" ||
        normalized == "controlled-z") {
        return TwoQubitGateType::CZ;
    }

    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument(
        "Unknown two-qubit gate '" + normalized +
        "'. Supported names: cnot (cx, controlled_not, controlled-not), "
        "cz (cphase, controlled_z, controlled-z).");
}

const char* gate_to_string(TwoQubitGateType gate) noexcept {
    switch (gate) {
        case TwoQubitGateType::CNOT:
            return "CNOT";
        case TwoQubitGateType::CZ:
            return "CZ";
    }
    return "UNKNOWN";
}

void apply_two_qubit_gate(
    StateVector& state,
    TwoQubitGateType gate,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options) {
    switch (gate) {
        case TwoQubitGateType::CNOT:
            apply_cnot(state, control, target, options);
            return;
        case TwoQubitGateType::CZ:
            apply_cz(state, control, target, options);
            return;
    }
    QSimRuntime::instance().record_validation_error();
    throw std::invalid_argument("Unsupported TwoQubitGateType value.");
}

void apply_two_qubit_gate(
    StateVector& state,
    std::string_view gate_name,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options) {
    apply_two_qubit_gate(
        state, parse_two_qubit_gate_type(gate_name), control, target, options);
}

void apply_two_qubit_gate(
    StateVector& state,
    const char* gate_name,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options) {
    apply_two_qubit_gate(
        state, parse_two_qubit_gate_type(gate_name), control, target, options);
}

GateExecutionReceipt apply_two_qubit_gate_with_receipt(
    StateVector& state,
    TwoQubitGateType gate,
    std::size_t control,
    std::size_t target,
    bool include_timestamp,
    const ParallelOptions& options) {
    // Execute and validate FIRST - if anything throws, no operation ID is burned.
    apply_two_qubit_gate(state, gate, control, target, options);

    GateExecutionReceipt receipt{};
    receipt.operation_id = allocate_gate_operation_id();
    receipt.gate_name = gate_to_string(gate);
    receipt.control = control;
    receipt.target = target;
    receipt.qubit_count = state.num_qubits();
    receipt.pairs_touched = state.size() >> 2U;
    receipt.state_label = state.label();

    if (include_timestamp) {
        receipt.executed_at_utc = QSimRuntime::current_utc_timestamp();
    }
    return receipt;
}

GateExecutionReceipt apply_two_qubit_gate_with_receipt(
    StateVector& state,
    std::string_view gate_name,
    std::size_t control,
    std::size_t target,
    bool include_timestamp,
    const ParallelOptions& options) {
    const TwoQubitGateType gate = parse_two_qubit_gate_type(gate_name);
    return apply_two_qubit_gate_with_receipt(
        state, gate, control, target, include_timestamp, options);
}

GateExecutionReceipt apply_two_qubit_gate_with_receipt(
    StateVector& state,
    const char* gate_name,
    std::size_t control,
    std::size_t target,
    bool include_timestamp,
    const ParallelOptions& options) {
    const TwoQubitGateType gate = parse_two_qubit_gate_type(gate_name);
    return apply_two_qubit_gate_with_receipt(
        state, gate, control, target, include_timestamp, options);
}

void prepare_bell_state(
    StateVector& state,
    std::size_t control,
    std::size_t target,
    const ParallelOptions& options) {
    // Validate BEFORE reset() so failed calls preserve the previous state.
    validate_two_qubit_indices(state, control, target);
    validate_parallel_options(options);

    state.reset();
    apply_h(state, control, options);
    apply_cnot(state, control, target, options);
}

void prepare_ghz_state(StateVector& state, const ParallelOptions& options) {
    const std::size_t n = state.num_qubits();
    if (n == 0 || state.size() == 0) {
        QSimRuntime::instance().record_validation_error();
        throw std::logic_error(
            "Cannot prepare GHZ state on a moved-from StateVector.");
    }
    if (n < 3) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "GHZ state requires at least 3 qubits (use prepare_bell_state for 2 qubits).");
    }
    validate_parallel_options(options);

    state.reset();
    apply_h(state, 0, options);
    for (std::size_t q = 0; q + 1 < n; ++q) {
        apply_cnot(state, q, q + 1, options);
    }
}

std::string format_gate_receipt(const GateExecutionReceipt& receipt) {
    std::ostringstream out;
    out << "Gate Execution Receipt\n"
        << "  Operation ID  : " << receipt.operation_id << '\n'
        << "  Gate          : "
        << (receipt.gate_name.empty() ? "(unspecified)" : receipt.gate_name) << '\n'
        << "  Control Qubit : " << receipt.control << '\n'
        << "  Target Qubit  : " << receipt.target << '\n'
        << "  Register Size : " << receipt.qubit_count << " qubits\n"
        << "  Pairs/Entries : " << receipt.pairs_touched << '\n'
        << "  State Label   : "
        << (receipt.state_label.empty() ? "(unnamed)" : receipt.state_label) << '\n'
        << "  Timestamp UTC : "
        << (receipt.executed_at_utc.empty() ? "omitted" : receipt.executed_at_utc) << '\n';
    return out.str();
}

std::uint64_t total_reported_two_qubit_ops() noexcept {
    return gate_op_id_counter().load(std::memory_order_relaxed) - 1U;
}

bool are_gate_counters_lock_free() noexcept {
    return gate_op_id_counter().is_lock_free();
}

}  // namespace qsim