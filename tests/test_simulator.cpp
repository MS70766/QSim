#include "qsim/Gates.hpp"
#include "qsim/Measurements.hpp"
#include "qsim/QSimRuntime.hpp"
#include "qsim/StateVector.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

struct TestRunner {
    int passed{0};
    int failed{0};

    void check(const char* name, bool condition) {
        if (condition) {
            ++passed;
            std::cout << "[PASS] " << name << '\n';
        } else {
            ++failed;
            std::cout << "[FAIL] " << name << '\n';
        }
    }

    template <typename ExceptionType, typename Fn>
    void expect_throws(const char* name, Fn&& fn) {
        try {
            fn();
            ++failed;
            std::cout << "[FAIL] " << name << " (did not throw)\n";
        } catch (const ExceptionType&) {
            ++passed;
            std::cout << "[PASS] " << name << '\n';
        } catch (const std::exception& ex) {
            ++failed;
            std::cout << "[FAIL] " << name << " (wrong exception: " << ex.what() << ")\n";
        }
    }
};

double max_diff(const qsim::StateVector& a, const qsim::StateVector& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::abs(a.unsafe_at(i) - b.unsafe_at(i)));
    }
    return worst;
}

}  // namespace

int main() {
    TestRunner t;
    constexpr double kTol = 1e-12;
    constexpr double kPi = 3.14159265358979323846;

    // 1. Singleton & lock-free atomics
    t.check("QSimRuntime singleton returns single instance",
            &qsim::QSimRuntime::instance() == &qsim::QSimRuntime::instance());
    t.check("QSimRuntime atomic counters are lock-free",
            qsim::QSimRuntime::instance().are_counters_lock_free());
    t.check("Gate atomic counter is lock-free",
            qsim::are_gate_counters_lock_free());
    t.check("Measurement atomic counters are lock-free",
            qsim::are_measurement_counters_lock_free());

    // 2. Core StateVector & Gate math checks
    {
        qsim::StateVector sv(1, "  HZH_Test  ");
        qsim::apply_gate(sv, " h ", 0);
        qsim::apply_gate(sv, "Z", 0);
        qsim::apply_gate(sv, "hadamard", 0);
        t.check("StateVector label normalized", sv.label() == "hzh_test");
        t.check("H*Z*H |0> == |1>",
                std::abs(sv.amplitude_for_basis("0b1") - qsim::Complex{1.0, 0.0}) < kTol);

        qsim::StateVector rot(1, "rz_test");
        qsim::apply_h(rot, 0);
        qsim::apply_rz(rot, 0, kPi);
        qsim::apply_h(rot, 0);
        t.check("H*RZ(pi)*H |0> == -i|1>",
                std::abs(rot.amplitude_for_basis("|1>") - qsim::Complex{0.0, -1.0}) < kTol);
    }

    {
        qsim::StateVector bell(2, "bell_unit");
        qsim::prepare_bell_state(bell);
        qsim::StateVector via_cz(2, "via_cz");
        qsim::apply_h(via_cz, 0);
        qsim::apply_h(via_cz, 1);
        qsim::apply_cz(via_cz, 0, 1);
        qsim::apply_h(via_cz, 1);
        t.check("H*CZ*H produces same Bell state as CNOT", max_diff(bell, via_cz) < kTol);
    }

    // 3. Measurement determinism & statistical correctness
    {
        qsim::StateVector bell(2, "bell_measure");
        qsim::prepare_bell_state(bell);

        // Passing literal 0 confirms no overload ambiguity with const char*.
        const qsim::MeasurementResult run_a = qsim::measure_state(bell, 2000, 0, false);
        const qsim::MeasurementResult run_b = qsim::measure_state(bell, 2000, 0, false);
        t.check("Seeded Bell measurements are strictly reproducible (seed=0)",
                run_a.counts == run_b.counts);
        t.check("include_timestamp=false leaves measured_at_utc empty",
                run_a.measured_at_utc.empty());
        t.check("Bell measurement never produces |01> or |10>",
                run_a.counts.count(1) == 0 && run_a.counts.count(2) == 0);

        const std::size_t c00 = run_a.counts.count(0) ? run_a.counts.at(0) : 0;
        const std::size_t c11 = run_a.counts.count(3) ? run_a.counts.at(3) : 0;
        t.check("Bell counts sum to exact shot total", c00 + c11 == 2000);
        t.check("Bell 2000 shots sit within expected statistical window [850, 1150]",
                c00 >= 850 && c00 <= 1150 && c11 >= 850 && c11 <= 1150);

        // Deterministic |01> test: impossible states must never appear even with 10,000 shots.
        qsim::StateVector single_ket(2, "det_01");
        qsim::apply_x(single_ket, 0);  // |01> (index 1)
        const qsim::MeasurementResult det = qsim::measure_state(single_ket, 10000, 42, true);
        t.check("Pure |01> yields 100% index 1 across 10,000 shots",
                det.counts.size() == 1 && det.counts.count(1) == 10000);
        t.check("include_timestamp=true populates ISO-8601 UTC timestamp",
                det.measured_at_utc.size() == 20 && det.measured_at_utc.back() == 'Z');
    }

    // 4. Case-insensitive formatting & sparse path (> 4096 states, 13 qubits)
    {
        t.check("Format parser accepts mixed case & whitespace",
                qsim::parse_measurement_format("  Binary-Prefix ") ==
                    qsim::MeasurementFormat::BinaryPrefix &&
                qsim::parse_measurement_format(" DIRAC ") ==
                    qsim::MeasurementFormat::Ket &&
                qsim::parse_measurement_format("Plain") ==
                    qsim::MeasurementFormat::Bitstring);

        t.check("format_outcome_label formats Ket, Bitstring, and 0b correctly",
                qsim::format_outcome_label(1, 3, qsim::MeasurementFormat::Ket) == "|001>" &&
                qsim::format_outcome_label(1, 3, qsim::MeasurementFormat::Bitstring) == "001" &&
                qsim::format_outcome_label(1, 3, qsim::MeasurementFormat::BinaryPrefix) == "0b001");

        // Empty MeasurementResult formats cleanly without divide-by-zero.
        qsim::MeasurementResult empty_res{};
        const std::string empty_text = qsim::format_measurement_result(empty_res);
        t.check("Empty MeasurementResult formats safely",
                empty_text.find("(none)") != std::string::npos);

        // 13 qubits (8192 > 4096) exercises the sparse std::map path.
        qsim::StateVector big(13, "sparse_13q");
        qsim::apply_x(big, 12);  // |1000000000000> = index 4096
        const qsim::MeasurementResult sparse = qsim::measure_state(big, 256, 99, false);
        t.check("Sparse (>4096) measurement path yields exact outcome",
                sparse.counts.size() == 1 && sparse.counts.count(4096) == 256);
    }

    // 5. Edge-case exception checks
    const std::uint64_t ids_before_errors = qsim::total_reported_measurements();
    t.expect_throws<std::invalid_argument>("shots == 0 rejected", [] {
        qsim::StateVector sv(2, "zshots");
        (void)qsim::measure_state(sv, 0);
    });
    t.expect_throws<std::invalid_argument>("shots exceeding cap rejected", [] {
        qsim::StateVector sv(2, "huge_shots");
        (void)qsim::measure_state(sv, qsim::kMaxMeasurementShots + 1);
    });
    t.expect_throws<std::invalid_argument>("null format rejected", [] {
        qsim::StateVector sv(2, "null_fmt");
        (void)qsim::measure_state_with_format(sv, 10, nullptr);
    });
    t.expect_throws<std::invalid_argument>("whitespace format rejected", [] {
        qsim::StateVector sv(2, "ws_fmt");
        (void)qsim::measure_state_with_format(sv, 10, "   \t ");
    });
    t.expect_throws<std::invalid_argument>("unknown format rejected", [] {
        qsim::StateVector sv(2, "bad_fmt");
        (void)qsim::measure_state_with_format(sv, 10, "hex");
    });
    t.expect_throws<std::invalid_argument>("NaN tolerance rejected", [] {
        qsim::StateVector sv(2, "nan_tol");
        (void)qsim::build_cdf(sv, std::nan(""));
    });
    t.expect_throws<std::domain_error>("unnormalized state rejected", [] {
        qsim::StateVector sv(1, "unnorm");
        sv.set_amplitude(0, qsim::Complex{2.0, 0.0});
        (void)qsim::measure_state(sv, 10);
    });
    t.expect_throws<std::domain_error>("zero-norm state rejected", [] {
        qsim::StateVector sv(1, "zero_norm");
        sv.set_amplitude(0, qsim::Complex{0.0, 0.0});
        (void)qsim::measure_state(sv, 10);
    });
    t.expect_throws<std::logic_error>("moved-from state rejected", [] {
        qsim::StateVector src(2, "mv_src");
        qsim::StateVector dst(std::move(src));
        (void)dst;
        (void)qsim::measure_state(src, 10);
    });
    t.expect_throws<std::invalid_argument>("empty CDF rejected", [] {
        std::vector<double> empty_cdf;
        std::mt19937_64 rng(123);
        (void)qsim::sample_index_from_cdf(empty_cdf, rng);
    });
    t.check("Failed measurement calls do not burn measurement IDs",
            qsim::total_reported_measurements() == ids_before_errors);

    // 6. Concurrent read-only measurements of ONE shared immutable GHZ state
    {
        qsim::StateVector shared_ghz(3, "shared_ghz");
        qsim::prepare_ghz_state(shared_ghz);

        constexpr std::size_t kWorkers = 4;
        std::vector<std::thread> workers;
        std::vector<std::uint64_t> meas_ids(kWorkers, 0);
        std::vector<bool> ok(kWorkers, false);
        workers.reserve(kWorkers);

        for (std::size_t i = 0; i < kWorkers; ++i) {
            workers.emplace_back([i, &shared_ghz, &meas_ids, &ok]() {
                const qsim::MeasurementResult res =
                    qsim::measure_state(shared_ghz, 1000, 100 + i, true);
                meas_ids[i] = res.measurement_id;
                const std::size_t c000 = res.counts.count(0) ? res.counts.at(0) : 0;
                const std::size_t c111 = res.counts.count(7) ? res.counts.at(7) : 0;
                ok[i] = (c000 + c111 == 1000) && (res.counts.size() <= 2) &&
                        !res.measured_at_utc.empty();
            });
        }

        for (std::thread& w : workers) {
            w.join();
        }

        const std::set<std::uint64_t> unique_ids(meas_ids.begin(), meas_ids.end());
        const bool all_ok = std::all_of(ok.begin(), ok.end(), [](bool b) { return b; });
        t.check("4 concurrent threads measure shared GHZ state cleanly", all_ok);
        t.check("All 4 concurrent measurement IDs are unique", unique_ids.size() == kWorkers);
    }

    // 7. Zero memory leak / balanced lifecycle telemetry
    const qsim::TelemetrySnapshot snap = qsim::QSimRuntime::instance().snapshot();
    t.check("All StateVector instances cleaned up (active=0, bytes=0)",
            snap.active_instances == 0 && snap.bytes_in_use == 0);

    std::cout << "\n[Test Summary] Passed: " << t.passed
              << " | Failed: " << t.failed << '\n';
    return (t.failed == 0) ? 0 : 1;
}