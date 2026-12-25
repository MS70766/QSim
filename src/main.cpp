#include "qsim/Gates.hpp"
#include "qsim/QSimRuntime.hpp"
#include "qsim/StateVector.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

int main() {
    try {
        constexpr double kPi = 3.14159265358979323846;
        constexpr double kTol = 1e-12;

        auto max_amplitude_diff = [](const qsim::StateVector& a,
                                     const qsim::StateVector& b) {
            double worst = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                worst = std::max(worst, std::abs(a.unsafe_at(i) - b.unsafe_at(i)));
            }
            return worst;
        };

        auto check = [](const char* name, bool passed) {
            std::cout << (passed ? "[PASS] " : "[FAIL] ") << name << '\n';
        };

        auto expect_error = [](const char* name, auto&& fn) {
            try {
                fn();
                std::cout << "[FAIL] " << name << " did not throw.\n";
            } catch (const std::exception& ex) {
                std::cout << "[PASS] " << name << " -> caught: " << ex.what() << '\n';
            }
        };

        // 1. Visual sanity check: Hadamard on qubit 0 (rightmost bit of |q1 q0>).
        {
            qsim::StateVector sv(2, "  Hadamard_Q0  ");
            qsim::apply_h(sv, 0);
            std::cout << sv.format_summary() << '\n';
        }

        std::cout << "[Quantum Gate Identity Checks]\n";

        // 2. Self-inverse tests: X^2 = Y^2 = Z^2 = H^2 = I on a non-trivial state.
        {
            qsim::StateVector reference(3, "ref");
            qsim::apply_h(reference, 0);
            qsim::apply_rz(reference, 0, 0.7);
            qsim::apply_h(reference, 2);

            qsim::StateVector test_state = reference;
            qsim::apply_x(test_state, 1);
            qsim::apply_x(test_state, 1);
            check("X * X == I (target 1)", max_amplitude_diff(test_state, reference) < kTol);

            qsim::apply_y(test_state, 0);
            qsim::apply_y(test_state, 0);
            check("Y * Y == I (target 0)", max_amplitude_diff(test_state, reference) < kTol);

            qsim::apply_z(test_state, 2);
            qsim::apply_z(test_state, 2);
            check("Z * Z == I (target 2)", max_amplitude_diff(test_state, reference) < kTol);

            qsim::apply_h(test_state, 0);
            qsim::apply_h(test_state, 0);
            check("H * H == I (target 0)", max_amplitude_diff(test_state, reference) < kTol);

            qsim::apply_rz(test_state, 0, 0.0);
            check("RZ(0) == I fast-path", max_amplitude_diff(test_state, reference) < kTol);
            check("All gates preserve normalization", test_state.is_normalized(kTol));
        }

        // 3. Interference identity: H * Z * H |0> == |1>
        {
            qsim::StateVector sv(1, "hzh");
            qsim::apply_gate(sv, "  H  ", 0);
            qsim::apply_gate(sv, " z ", 0);
            qsim::apply_gate(sv, "Hadamard", 0);
            const bool ok =
                std::abs(sv.amplitude_for_basis("|0>")) < kTol &&
                std::abs(sv.amplitude_for_basis("|1>") - qsim::Complex{1.0, 0.0}) < kTol;
            check("H * Z * H |0> == |1> (flexible string API)", ok);
        }

        // 4. Phase rotation interference: H * RZ(pi) * H |0> == -i |1>
        {
            qsim::StateVector sv(1, "hrzh");
            qsim::apply_gate(sv, "h", 0);
            qsim::apply_gate(sv, " Rz ", 0, kPi);
            qsim::apply_gate(sv, "H", 0);
            const bool ok =
                std::abs(sv.amplitude_for_basis("|0>")) < kTol &&
                std::abs(sv.amplitude_for_basis("|1>") - qsim::Complex{0.0, -1.0}) < kTol;
            check("H * RZ(pi) * H |0> == -i|1>", ok);
        }

        // 5. Case-insensitive alias check: "nOt" == X
        {
            qsim::StateVector sv(2, "alias_not");
            qsim::apply_gate(sv, " nOt ", 1);
            check("String alias 'nOt' flips qubit 1 to |10>",
                  std::abs(sv.probability(2) - 1.0) < kTol);
        }

        std::cout << "\n[Edge-Case Checks]\n";
        expect_error("Target out of bounds", [] {
            qsim::StateVector sv(2, "oob");
            qsim::apply_h(sv, 2);
        });
        expect_error("Null gate name", [] {
            qsim::StateVector sv(2, "null_gate");
            qsim::apply_gate(sv, nullptr, 0);
        });
        expect_error("Whitespace-only gate name", [] {
            qsim::StateVector sv(2, "blank_gate");
            qsim::apply_gate(sv, "   \t ", 0);
        });
        expect_error("Unknown gate name", [] {
            qsim::StateVector sv(2, "unknown");
            qsim::apply_gate(sv, "swap", 0);
        });
        expect_error("RZ missing angle", [] {
            qsim::StateVector sv(2, "missing_angle");
            qsim::apply_gate(sv, qsim::GateType::RZ, 0);
        });
        expect_error("H given unexpected angle", [] {
            qsim::StateVector sv(2, "extra_angle");
            qsim::apply_gate(sv, qsim::GateType::H, 0, 1.0);
        });
        expect_error("NaN rotation angle", [] {
            qsim::StateVector sv(2, "nan_angle");
            qsim::apply_rz(sv, 0, std::nan(""));
        });
        expect_error("Inf rotation angle", [] {
            qsim::StateVector sv(2, "inf_angle");
            qsim::apply_rz(sv, 0, std::numeric_limits<double>::infinity());
        });
        expect_error("Gate on moved-from StateVector", [] {
            qsim::StateVector src(2, "src");
            qsim::StateVector dst(std::move(src));
            (void)dst;
            qsim::apply_h(src, 0);
        });

        const qsim::TelemetrySnapshot snap = qsim::QSimRuntime::instance().snapshot();
        std::cout << "\n[Final Telemetry @ " << snap.captured_at_utc << "]\n"
                  << "  Total Created     : " << snap.total_created << '\n'
                  << "  Active Instances  : " << snap.active_instances << '\n'
                  << "  Bytes In Use      : "
                  << qsim::QSimRuntime::format_bytes(snap.bytes_in_use) << '\n'
                  << "  Validation Errors : " << snap.validation_errors << '\n';
        return 0;
    } catch (const std::exception& fatal) {
        std::cerr << "[FATAL] " << fatal.what() << '\n';
        return 1;
    }
}