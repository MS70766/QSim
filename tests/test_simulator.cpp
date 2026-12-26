#include "qsim/Gates.hpp"
#include "qsim/Measurements.hpp"
#include "qsim/ParallelConfig.hpp"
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

#ifdef _OPENMP
#include <omp.h>
#endif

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
    t.check("Parallel telemetry counters are lock-free",
            qsim::are_parallel_counters_lock_free());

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

    // 3. Piece 4 Measurement determinism & formatting checks
    {
        qsim::StateVector bell(2, "bell_measure");
        qsim::prepare_bell_state(bell);

        const qsim::MeasurementResult run_a = qsim::measure_state(bell, 2000, 0, false);
        const qsim::MeasurementResult run_b = qsim::measure_state(bell, 2000, 0, false);
        t.check("Seeded Bell measurements are reproducible (seed=0)",
                run_a.counts == run_b.counts && !run_a.ran_in_parallel);
        t.check("include_timestamp=false leaves measured_at_utc empty",
                run_a.measured_at_utc.empty());
        t.check("Bell measurement omits |01> and |10>",
                run_a.counts.count(1) == 0 && run_a.counts.count(2) == 0);

        const std::size_t c00 = run_a.counts.count(0) ? run_a.counts.at(0) : 0;
        const std::size_t c11 = run_a.counts.count(3) ? run_a.counts.at(3) : 0;
        t.check("Bell counts sum to exact shot total", c00 + c11 == 2000);
        t.check("Bell 2000 shots sit within expected window [850, 1150]",
                c00 >= 850 && c00 <= 1150 && c11 >= 850 && c11 <= 1150);

        qsim::StateVector single_ket(2, "det_01");
        qsim::apply_x(single_ket, 0);
        const qsim::MeasurementResult det = qsim::measure_state(single_ket, 10000, 42, true);
        t.check("Pure |01> yields index 1 across 10,000 shots",
                det.counts.size() == 1 && det.counts.count(1) == 10000);
        t.check("include_timestamp=true populates ISO-8601 UTC timestamp",
                det.measured_at_utc.size() == 20 && det.measured_at_utc.back() == 'Z');
    }

    // 4. Piece 5: Execution mode parsing & adaptive planning
    {
        t.check("ExecutionMode parser handles mixed case & whitespace",
                qsim::parse_execution_mode("  AUTO ") == qsim::ExecutionMode::Auto &&
                qsim::parse_execution_mode("Multi-Threaded") == qsim::ExecutionMode::Parallel &&
                qsim::parse_execution_mode(" omp ") == qsim::ExecutionMode::Parallel &&
                qsim::parse_execution_mode(" single ") == qsim::ExecutionMode::Sequential);

        qsim::ParallelOptions auto_opts{};
        auto_opts.mode = qsim::ExecutionMode::Auto;
        auto_opts.include_timestamp = false;
        const qsim::ParallelExecutionPlan small_plan =
            qsim::resolve_parallel_plan(3, 4, auto_opts);
        t.check("Auto mode stays sequential for small circuits (< 12 qubits)",
                !small_plan.use_parallel && small_plan.planned_at_utc.empty());

        qsim::ParallelOptions seq_opts{};
        seq_opts.mode = qsim::ExecutionMode::Sequential;
        seq_opts.include_timestamp = true;
        const qsim::ParallelExecutionPlan seq_plan =
            qsim::resolve_parallel_plan(14, 8192, seq_opts);
        t.check("Sequential override keeps 14-qubit plan on 1 thread with timestamp",
                !seq_plan.use_parallel && seq_plan.threads_to_use == 1 &&
                seq_plan.planned_at_utc.size() == 20);

        if (qsim::is_openmp_enabled() && qsim::hardware_thread_count() >= 2) {
            const qsim::ParallelExecutionPlan big_auto =
                qsim::resolve_parallel_plan(14, 8192, auto_opts);
            t.check("Auto mode enables OpenMP for 14-qubit circuits",
                    big_auto.use_parallel && big_auto.threads_to_use >= 2);
        }
    }

    // 5. Piece 5: Exact Sequential vs OpenMP Parallel gate equivalence (14 qubits)
    {
        qsim::ParallelOptions seq_opts{};
        seq_opts.mode = qsim::ExecutionMode::Sequential;

        qsim::ParallelOptions par_opts{};
        par_opts.mode = qsim::ExecutionMode::Parallel;
        par_opts.requested_threads = 4;

        qsim::StateVector seq(14, "seq_14q");
        qsim::StateVector par(14, "par_14q");

        // Tests Case A (many tiny blocks, target=0), Case B (1 giant block, target=13),
        // rotation phases, and both CNOT/CZ directions.
        qsim::apply_h(seq, 0, seq_opts);
        qsim::apply_h(seq, 13, seq_opts);
        qsim::apply_x(seq, 13, seq_opts);
        qsim::apply_y(seq, 5, seq_opts);
        qsim::apply_z(seq, 13, seq_opts);
        qsim::apply_rz(seq, 7, 0.73, seq_opts);
        qsim::apply_cnot(seq, 0, 13, seq_opts);
        qsim::apply_cnot(seq, 13, 2, seq_opts);
        qsim::apply_cz(seq, 1, 12, seq_opts);

        qsim::apply_h(par, 0, par_opts);
        qsim::apply_h(par, 13, par_opts);
        qsim::apply_x(par, 13, par_opts);
        qsim::apply_y(par, 5, par_opts);
        qsim::apply_z(par, 13, par_opts);
        qsim::apply_rz(par, 7, 0.73, par_opts);
        qsim::apply_cnot(par, 0, 13, par_opts);
        qsim::apply_cnot(par, 13, 2, par_opts);
        qsim::apply_cz(par, 1, 12, par_opts);

        t.check("14-qubit Parallel gates match Sequential gates to < 1e-12",
                max_diff(seq, par) < kTol && par.is_normalized(kTol));

        // Check single-qubit dispatcher with ParallelOptions.
        qsim::apply_gate_with_options(seq, "rz", 3, -0.45, seq_opts);
        qsim::apply_gate_with_options(par, " RZ ", 3, -0.45, par_opts);
        t.check("apply_gate_with_options matches sequential RZ",
                max_diff(seq, par) < kTol);
    }

    // 6. Piece 5: Parallel multi-shot sampling reproducibility & sparse merge
    {
        qsim::StateVector bell(2, "bell_par_measure");
        qsim::prepare_bell_state(bell);

        qsim::MeasurementOptions par_meas{};
        par_meas.shots = 4000;
        par_meas.use_seed = true;
        par_meas.seed = 77;
        par_meas.include_timestamp = false;
        par_meas.parallel.mode = qsim::ExecutionMode::Parallel;
        par_meas.parallel.requested_threads = 4;

        const qsim::MeasurementResult m1 = qsim::measure_state(bell, par_meas);
        const qsim::MeasurementResult m2 = qsim::measure_state(bell, par_meas);

        const std::size_t c00 = m1.counts.count(0) ? m1.counts.at(0) : 0;
        const std::size_t c11 = m1.counts.count(3) ? m1.counts.at(3) : 0;
        t.check("Parallel seeded Bell sampling is reproducible for fixed thread count",
                m1.counts == m2.counts && c00 + c11 == 4000 &&
                m1.counts.count(1) == 0 && m1.counts.count(2) == 0);
        t.check("Parallel Bell counts sit inside expected window [1750, 2250]",
                c00 >= 1750 && c00 <= 2250 && c11 >= 1750 && c11 <= 2250);

        if (qsim::is_openmp_enabled() && qsim::hardware_thread_count() >= 2) {
            t.check("Parallel Bell measurement reports parallel execution",
                    m1.ran_in_parallel && m1.threads_used >= 2);
        }

        // Sparse (>4096 states, 13 qubits) parallel merge check
        qsim::StateVector big(13, "sparse_par_13q");
        qsim::apply_x(big, 12);  // |1000000000000> = index 4096
        par_meas.shots = 2000;
        const qsim::MeasurementResult sparse = qsim::measure_state(big, par_meas);
        t.check("Sparse (>4096) parallel measurement merge yields exact outcome",
                sparse.counts.size() == 1 && sparse.counts.count(4096) == 2000);
    }

    // 7. Nested OpenMP safety test (no oversubscription or deadlock)
#ifdef _OPENMP
    {
        std::vector<int> nested_ok(2, 0);
        #pragma omp parallel num_threads(2)
        {
            const int tid = omp_get_thread_num();
            qsim::ParallelOptions req_par{};
            req_par.mode = qsim::ExecutionMode::Parallel;
            req_par.requested_threads = 4;

            qsim::StateVector local(3, "nested_" + std::to_string(tid));
            qsim::prepare_ghz_state(local, req_par);
            const bool ok =
                std::abs(local.probability(0) - 0.5) < kTol &&
                std::abs(local.probability(7) - 0.5) < kTol;
            nested_ok[static_cast<std::size_t>(tid)] = ok ? 1 : 0;
        }
        t.check("Nested OpenMP call falls back cleanly without deadlock",
                nested_ok[0] == 1 && nested_ok[1] == 1);
    }
#endif

    // 8. Concurrent std::thread measurements (using std::vector<int>, not vector<bool>)
    {
        qsim::StateVector shared_ghz(3, "shared_ghz");
        qsim::prepare_ghz_state(shared_ghz);

        constexpr std::size_t kWorkers = 4;
        std::vector<std::thread> workers;
        std::vector<std::uint64_t> meas_ids(kWorkers, 0);
        std::vector<int> ok(kWorkers, 0);
        workers.reserve(kWorkers);

        for (std::size_t i = 0; i < kWorkers; ++i) {
            workers.emplace_back([i, &shared_ghz, &meas_ids, &ok]() {
                const qsim::MeasurementResult res =
                    qsim::measure_state(shared_ghz, 1000, 100 + i, true);
                meas_ids[i] = res.measurement_id;
                const std::size_t c000 = res.counts.count(0) ? res.counts.at(0) : 0;
                const std::size_t c111 = res.counts.count(7) ? res.counts.at(7) : 0;
                ok[i] = ((c000 + c111 == 1000) && (res.counts.size() <= 2) &&
                         !res.measured_at_utc.empty()) ? 1 : 0;
            });
        }

        for (std::thread& w : workers) {
            w.join();
        }

        const std::set<std::uint64_t> unique_ids(meas_ids.begin(), meas_ids.end());
        const bool all_ok = std::all_of(ok.begin(), ok.end(), [](int v) { return v == 1; });
        t.check("4 concurrent std::threads measure shared GHZ state cleanly", all_ok);
        t.check("All 4 concurrent measurement IDs are unique", unique_ids.size() == kWorkers);
    }

    // 9. Edge-case exception checks
    const std::uint64_t ids_before_errors = qsim::total_reported_measurements();
    t.expect_throws<std::invalid_argument>("null execution mode rejected", [] {
        (void)qsim::parse_execution_mode(nullptr);
    });
    t.expect_throws<std::invalid_argument>("whitespace execution mode rejected", [] {
        (void)qsim::parse_execution_mode("  \t  ");
    });
    t.expect_throws<std::invalid_argument>("unknown execution mode rejected", [] {
        (void)qsim::parse_execution_mode("cuda");
    });
    t.expect_throws<std::invalid_argument>("excessive thread count rejected", [] {
        qsim::ParallelOptions bad{};
        bad.requested_threads = qsim::kMaxRequestedThreads + 1;
        qsim::validate_parallel_options(bad);
    });
    t.expect_throws<std::invalid_argument>("threshold > 63 rejected", [] {
        qsim::ParallelOptions bad{};
        bad.parallel_threshold_qubits = 64;
        qsim::validate_parallel_options(bad);
    });
    t.expect_throws<std::invalid_argument>("RZ(0) still validates ParallelOptions", [] {
        qsim::StateVector sv(2, "rz_bad_opts");
        qsim::ParallelOptions bad{};
        bad.requested_threads = 999999;
        qsim::apply_rz(sv, 0, 0.0, bad);
    });
    {
        qsim::StateVector sv(2, "bell_preserve");
        qsim::apply_x(sv, 0);
        qsim::ParallelOptions bad{};
        bad.requested_threads = 999999;
        t.expect_throws<std::invalid_argument>("prepare_bell_state rejects bad ParallelOptions", [&] {
            qsim::prepare_bell_state(sv, 0, 1, bad);
        });
        t.check("Failed prepare_bell_state preserves previous state",
                std::abs(sv.probability(1) - 1.0) < kTol);
    }
    t.expect_throws<std::invalid_argument>("measure_state rejects bad ParallelOptions", [] {
        qsim::StateVector sv(2, "meas_bad_opts");
        qsim::MeasurementOptions bad{};
        bad.shots = 100;
        bad.parallel.requested_threads = 999999;
        (void)qsim::measure_state(sv, bad);
    });
    t.check("Failed measurement calls do not burn measurement IDs",
            qsim::total_reported_measurements() == ids_before_errors);

    // 10. Formatting checks & zero-leak telemetry
    t.check("Empty MeasurementResult formats safely",
            qsim::format_measurement_result(qsim::MeasurementResult{}).find("(none)") !=
                std::string::npos);

    const qsim::TelemetrySnapshot snap = qsim::QSimRuntime::instance().snapshot();
    t.check("All StateVector instances cleaned up (active=0, bytes=0)",
            snap.active_instances == 0 && snap.bytes_in_use == 0);

    std::cout << "\n[Test Summary] Passed: " << t.passed
              << " | Failed: " << t.failed << '\n';
    return (t.failed == 0) ? 0 : 1;
}