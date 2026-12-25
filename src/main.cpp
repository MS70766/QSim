#include "qsim/QSimRuntime.hpp"
#include "qsim/StateVector.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

int main() {
    try {
        // 1. Verify Singleton identity (only one instance exists).
        qsim::QSimRuntime& rt_a = qsim::QSimRuntime::instance();
        qsim::QSimRuntime& rt_b = qsim::QSimRuntime::instance();
        std::cout << "[Singleton] Same instance? " << ((&rt_a == &rt_b) ? "YES" : "NO")
                  << " | Atomic counters lock-free? "
                  << (rt_a.are_counters_lock_free() ? "YES" : "NO") << "\n\n";

        // 2. Construct a state vector using messy casing & whitespace.
        {
            qsim::StateVector bell(2, "   Bell_Prep   Demo  ");
            const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
            bell.set_amplitude(0, qsim::Complex{inv_sqrt2, 0.0});
            bell.set_amplitude(3, qsim::Complex{inv_sqrt2, 0.0});

            std::cout << bell.format_summary() << '\n';

            // Case-insensitive ket parsing checks:
            std::cout << "[Ket Lookup] |00>   = " << bell.amplitude_for_basis("|00>") << '\n'
                      << "[Ket Lookup] 0B11   = " << bell.amplitude_for_basis(" 0B11 ") << "\n\n";
        }  // 'bell' leaves scope here and atomically decrements active bytes.

        // 3. Verify edge-case exception handling cleanly.
        auto expect_error = [](const char* test_name, auto&& fn) {
            try {
                fn();
                std::cout << "[FAIL] " << test_name << " did not throw.\n";
            } catch (const std::exception& ex) {
                std::cout << "[PASS] " << test_name << " -> caught: " << ex.what() << '\n';
            }
        };

        std::cout << "[Edge-Case Checks]\n";
        expect_error("Null label", [] { qsim::StateVector bad(2, nullptr); });
        expect_error("Whitespace-only label", [] { qsim::StateVector bad(2, "   \t "); });
        expect_error("Zero qubits", [] { qsim::StateVector bad(0, "zero"); });
        expect_error("RAM safety ceiling (40 qubits)", [] { qsim::StateVector bad(40, "huge"); });
        expect_error("Malformed ket bracket", [] {
            qsim::StateVector ok(2, "ok");
            (void)ok.amplitude_for_basis("|01");
        });
        expect_error("NaN amplitude", [] {
            qsim::StateVector ok(2, "ok");
            ok.set_amplitude(0, qsim::Complex{std::nan(""), 0.0});
        });
        std::cout << '\n';

        // 4. Multi-threaded reliability test: 4 threads create isolated states at once.
        constexpr std::size_t kWorkers = 4;
        std::vector<std::thread> workers;
        // Pre-allocate one output slot per thread so threads never share a string buffer.
        std::vector<std::string> worker_logs(kWorkers);
        workers.reserve(kWorkers);

        for (std::size_t i = 0; i < kWorkers; ++i) {
            workers.emplace_back([i, &worker_logs]() {
                qsim::StateVector local_state(10, "worker_" + std::to_string(i));
                local_state.set_amplitude(0, qsim::Complex{3.0, 0.0});
                local_state.set_amplitude(1023, qsim::Complex{4.0, 0.0});
                local_state.normalize();  // Should produce 0.6 and 0.8 (3-4-5 triangle).

                worker_logs[i] =
                    "  Thread " + std::to_string(i) +
                    " -> ID=" + std::to_string(local_state.id()) +
                    " | normalized=" + (local_state.is_normalized() ? "yes" : "no") +
                    " | p(|1111111111>)=" + std::to_string(local_state.probability(1023));
            });
        }

        for (std::thread& t : workers) {
            t.join();
        }

        std::cout << "[Multi-Thread Test]\n";
        for (const std::string& line : worker_logs) {
            std::cout << line << '\n';
        }
        std::cout << '\n';

        // 5. Final telemetry check: active instances and bytes should both be 0.
        const qsim::TelemetrySnapshot snap = rt_a.snapshot();
        std::cout << "[Final Telemetry @ " << snap.captured_at_utc << "]\n"
                  << "  Total Created     : " << snap.total_created << '\n'
                  << "  Active Instances  : " << snap.active_instances << '\n'
                  << "  Bytes In Use      : " << qsim::QSimRuntime::format_bytes(snap.bytes_in_use) << '\n'
                  << "  Validation Errors : " << snap.validation_errors << '\n';
        return 0;
    } catch (const std::exception& fatal) {
        std::cerr << "[FATAL] " << fatal.what() << '\n';
        return 1;
    }
}