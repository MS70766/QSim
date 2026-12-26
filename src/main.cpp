#include "qsim/Gates.hpp"
#include "qsim/QSimRuntime.hpp"
#include "qsim/StateVector.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

int main() {
    try {
        constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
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

        // 1. Verify Singleton identity and lock-free atomic counters across both layers.
        qsim::QSimRuntime& rt_a = qsim::QSimRuntime::instance();
        qsim::QSimRuntime& rt_b = qsim::QSimRuntime::instance();
        std::cout << "[Runtime] Singleton same instance? " << ((&rt_a == &rt_b) ? "YES" : "NO")
                  << " | Runtime atomics lock-free? "
                  << (rt_a.are_counters_lock_free() ? "YES" : "NO")
                  << " | Gate atomics lock-free? "
                  << (qsim::are_gate_counters_lock_free() ? "YES" : "NO") << "\n\n";

        // 2. Build and print a 2-qubit Bell state: (|00> + |11>) / sqrt(2)
        qsim::StateVector bell(2, "  Bell_Phi_Plus  ");
        qsim::prepare_bell_state(bell);
        std::cout << bell.format_summary() << '\n';

        // 3. Build and print a 3-qubit GHZ state: (|000> + |111>) / sqrt(2)
        qsim::StateVector ghz(3, "  GHZ_3_Qubits  ");
        qsim::prepare_ghz_state(ghz);
        std::cout << ghz.format_summary() << '\n';

        // 4. Optional receipt formatting (with and without UTC timestamp).
        {
            qsim::StateVector demo = bell;
            const qsim::GateExecutionReceipt with_ts =
                qsim::apply_two_qubit_gate_with_receipt(demo, "  cphase  ", 0, 1, true);
            const qsim::GateExecutionReceipt without_ts =
                qsim::apply_two_qubit_gate_with_receipt(demo, "CX", 0, 1, false);

            std::cout << qsim::format_gate_receipt(with_ts) << '\n';
            check("Optional timestamp omitted when include_timestamp == false",
                  without_ts.executed_at_utc.empty());
        }

        std::cout << "\n[Entanglement & Two-Qubit Identity Checks]\n";

        const bool bell_ok =
            std::abs(bell.amplitude_for_basis("|00>") - qsim::Complex{kInvSqrt2, 0.0}) < kTol &&
            std::abs(bell.amplitude_for_basis("|01>")) < kTol &&
            std::abs(bell.amplitude_for_basis("|10>")) < kTol &&
            std::abs(bell.amplitude_for_basis("|11>") - qsim::Complex{kInvSqrt2, 0.0}) < kTol;
        check("Bell state |Phi+> matches exact amplitudes", bell_ok);

        const bool ghz_ok =
            std::abs(ghz.amplitude_for_basis("|000>") - qsim::Complex{kInvSqrt2, 0.0}) < kTol &&
            std::abs(ghz.amplitude_for_basis("|111>") - qsim::Complex{kInvSqrt2, 0.0}) < kTol &&
            std::abs(ghz.probability(0) + ghz.probability(7) - 1.0) < kTol;
        check("GHZ state matches exact amplitudes", ghz_ok);

        // Non-trivial 3-qubit reference state with complex phases.
        qsim::StateVector reference(3, "ref");
        qsim::apply_h(reference, 0);
        qsim::apply_rz(reference, 0, 0.65);
        qsim::apply_h(reference, 1);
        qsim::apply_h(reference, 2);
        qsim::apply_rz(reference, 2, -0.4);

        // CNOT * CNOT == I
        {
            qsim::StateVector sv = reference;
            qsim::apply_cnot(sv, 0, 2);
            qsim::apply_cnot(sv, 0, 2);
            check("CNOT(0, 2) * CNOT(0, 2) == I", max_amplitude_diff(sv, reference) < kTol);
        }

        // Reverse direction: control > target (control = 1, target = 0).
        {
            qsim::StateVector sv(2, "reverse_cnot");
            qsim::apply_x(sv, 1);        // |10> (index 2)
            qsim::apply_cnot(sv, 1, 0);  // flips q0 -> |11> (index 3)
            check("Reverse CNOT(1, 0) flips |10> to |11>",
                  std::abs(sv.probability(3) - 1.0) < kTol);
        }

        // CZ symmetry and self-inverse: CZ(0, 2) == CZ(2, 0) and CZ^2 == I.
        {
            qsim::StateVector a = reference;
            qsim::StateVector b = reference;
            qsim::apply_cz(a, 0, 2);
            qsim::apply_cz(b, 2, 0);
            check("CZ(0, 2) == CZ(2, 0) (symmetric)", max_amplitude_diff(a, b) < kTol);

            qsim::apply_cz(a, 0, 2);
            check("CZ(0, 2) * CZ(0, 2) == I", max_amplitude_diff(a, reference) < kTol);
        }

        // Classic identity: H(target) * CZ(control, target) * H(target) == CNOT(control, target)
        {
            qsim::StateVector via_cnot = reference;
            qsim::apply_cnot(via_cnot, 0, 1);

            qsim::StateVector via_cz = reference;
            qsim::apply_h(via_cz, 1);
            qsim::apply_cz(via_cz, 0, 1);
            qsim::apply_h(via_cz, 1);

            check("H(1) * CZ(0, 1) * H(1) == CNOT(0, 1)",
                  max_amplitude_diff(via_cnot, via_cz) < kTol);
            check("Two-qubit gates preserve normalization", via_cz.is_normalized(kTol));
        }

        // Flexible case-insensitive, whitespace-trimmed alias matching.
        {
            qsim::StateVector via_typed = reference;
            qsim::apply_cnot(via_typed, 0, 2);
            qsim::apply_cz(via_typed, 1, 2);
            qsim::apply_cnot(via_typed, 1, 0);

            qsim::StateVector via_text = reference;
            qsim::apply_two_qubit_gate(via_text, "  cX  ", 0, 2);
            qsim::apply_two_qubit_gate(via_text, "  Controlled   Z ", 1, 2);
            qsim::apply_two_qubit_gate(via_text, "Controlled-Not", 1, 0);

            check("String aliases ('cX', 'Controlled   Z', 'Controlled-Not') match typed calls",
                  max_amplitude_diff(via_typed, via_text) < kTol);
        }

        // 5. Edge-case exception checks (10 checks, including strong exception safety).
        std::cout << "\n[Edge-Case Checks]\n";
        expect_error("CNOT on 1-qubit state", [] {
            qsim::StateVector sv(1, "too_small");
            qsim::apply_cnot(sv, 0, 1);
        });
        expect_error("CNOT control == target", [] {
            qsim::StateVector sv(2, "same_qubit");
            qsim::apply_cnot(sv, 1, 1);
        });
        expect_error("CZ control out of bounds", [] {
            qsim::StateVector sv(2, "bad_ctrl");
            qsim::apply_cz(sv, 2, 0);
        });
        expect_error("CNOT target out of bounds", [] {
            qsim::StateVector sv(2, "bad_tgt");
            qsim::apply_cnot(sv, 0, 2);
        });
        expect_error("Null two-qubit gate name", [] {
            qsim::StateVector sv(2, "null_2q");
            qsim::apply_two_qubit_gate(sv, nullptr, 0, 1);
        });
        expect_error("Whitespace-only two-qubit gate name", [] {
            qsim::StateVector sv(2, "blank_2q");
            qsim::apply_two_qubit_gate(sv, "   \t ", 0, 1);
        });
        expect_error("Unknown two-qubit gate name", [] {
            qsim::StateVector sv(2, "unknown_2q");
            qsim::apply_two_qubit_gate(sv, "swap", 0, 1);
        });
        {
            qsim::StateVector sv(2, "ghz_guard");
            qsim::apply_x(sv, 0);  // Put in |01> to verify failed call does not reset it.
            expect_error("prepare_ghz_state on 2-qubit state", [&sv] {
                qsim::prepare_ghz_state(sv);
            });
            check("Failed prepare_ghz_state preserves existing state",
                  std::abs(sv.probability(1) - 1.0) < kTol);
        }
        {
            qsim::StateVector sv(1, "bell_guard");
            expect_error("prepare_bell_state on 1-qubit state", [&sv] {
                qsim::prepare_bell_state(sv);
            });
        }
        expect_error("Two-qubit gate on moved-from StateVector", [] {
            qsim::StateVector src(2, "src");
            qsim::StateVector dst(std::move(src));
            (void)dst;
            qsim::apply_cz(src, 0, 1);
        });

        // 6. Multi-threaded reliability test: 4 threads build isolated GHZ states,
        // apply CZ(0,2) then CNOT(0,2), and collect atomic receipts without sharing buffers.
        // Trace: (|000> + |111>)/sqrt(2) --CZ(0,2)--> (|000> - |111>)/sqrt(2)
        //        --CNOT(0,2)--> (|000> - |011>)/sqrt(2).
        constexpr std::size_t kWorkers = 4;
        std::vector<std::thread> workers;
        std::vector<std::uint64_t> op_ids(kWorkers * 2, 0);
        std::vector<bool> worker_ok(kWorkers, false);
        std::vector<std::string> worker_logs(kWorkers);
        workers.reserve(kWorkers);

        for (std::size_t i = 0; i < kWorkers; ++i) {
            workers.emplace_back([i, &op_ids, &worker_ok, &worker_logs, kInvSqrt2, kTol]() {
                qsim::StateVector local(3, "worker_" + std::to_string(i));
                qsim::prepare_ghz_state(local);

                const qsim::GateExecutionReceipt r1 =
                    qsim::apply_two_qubit_gate_with_receipt(local, "CZ", 0, 2, true);
                const qsim::GateExecutionReceipt r2 =
                    qsim::apply_two_qubit_gate_with_receipt(local, "cnot", 0, 2, false);

                op_ids[i * 2] = r1.operation_id;
                op_ids[i * 2 + 1] = r2.operation_id;

                const bool state_ok =
                    std::abs(local.amplitude_for_basis("|000>") - qsim::Complex{kInvSqrt2, 0.0}) < kTol &&
                    std::abs(local.amplitude_for_basis("|011>") - qsim::Complex{-kInvSqrt2, 0.0}) < kTol &&
                    local.is_normalized(kTol) &&
                    !r1.executed_at_utc.empty() &&
                    r2.executed_at_utc.empty();

                worker_ok[i] = state_ok;
                worker_logs[i] =
                    "  Thread " + std::to_string(i) +
                    " -> opIDs=(" + std::to_string(r1.operation_id) + ", " +
                    std::to_string(r2.operation_id) + ")" +
                    " | state_ok=" + (state_ok ? "yes" : "no") +
                    " | ts=" + r1.executed_at_utc;
            });
        }

        for (std::thread& t : workers) {
            t.join();
        }

        std::cout << "\n[Multi-Thread Test]\n";
        bool all_workers_ok = true;
        for (std::size_t i = 0; i < kWorkers; ++i) {
            std::cout << worker_logs[i] << '\n';
            all_workers_ok = all_workers_ok && worker_ok[i];
        }
        const std::set<std::uint64_t> unique_ids(op_ids.begin(), op_ids.end());
        check("All 4 concurrent worker states match exact phase & normalization",
              all_workers_ok);
        check("All 8 concurrent atomic operation IDs are unique",
              unique_ids.size() == op_ids.size());

        // 7. Final telemetry check.
        const qsim::TelemetrySnapshot snap = rt_a.snapshot();
        std::cout << "\n[Final Telemetry @ " << snap.captured_at_utc << "]\n"
                  << "  Total States Created  : " << snap.total_created << '\n'
                  << "  Active Instances      : " << snap.active_instances << '\n'
                  << "  Bytes In Use          : "
                  << qsim::QSimRuntime::format_bytes(snap.bytes_in_use) << '\n'
                  << "  Validation Errors     : " << snap.validation_errors << '\n'
                  << "  Reported 2-Qubit Ops  : " << qsim::total_reported_two_qubit_ops() << '\n';
        return 0;
    } catch (const std::exception& fatal) {
        std::cerr << "[FATAL] " << fatal.what() << '\n';
        return 1;
    }
}