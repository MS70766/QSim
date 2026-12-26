#include "qsim/Benchmark.hpp"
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
#include <filesystem>
#include <fstream>
#include <iostream>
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
    t.check("Benchmark atomic counter is lock-free",
            qsim::are_benchmark_counters_lock_free());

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

    // 3. Measurement determinism & formatting checks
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

    // 4. Execution mode parsing & adaptive planning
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

        if (qsim::is_openmp_enabled() && qsim::hardware_thread_count() >= 2) {
            const qsim::ParallelExecutionPlan big_auto =
                qsim::resolve_parallel_plan(14, 8192, auto_opts);
            t.check("Auto mode enables OpenMP for 14-qubit circuits",
                    big_auto.use_parallel && big_auto.threads_to_use >= 2);
        }
    }

    // 5. Exact Sequential vs OpenMP Parallel gate equivalence (14 qubits)
    {
        qsim::ParallelOptions seq_opts{};
        seq_opts.mode = qsim::ExecutionMode::Sequential;
        qsim::ParallelOptions par_opts{};
        par_opts.mode = qsim::ExecutionMode::Parallel;
        par_opts.requested_threads = 4;

        qsim::StateVector seq(14, "seq_14q");
        qsim::StateVector par(14, "par_14q");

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
    }

    // 6. Parallel multi-shot sampling reproducibility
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
        t.check("Parallel seeded Bell sampling is reproducible for fixed thread count",
                m1.counts == m2.counts &&
                m1.counts.count(1) == 0 && m1.counts.count(2) == 0);
    }

    // 7. Nested OpenMP safety test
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

    // 8. Piece 6: Benchmark parsing, scaling sweep, CSV export & multi-threading
    {
        t.check("Benchmark circuit parser accepts mixed case & aliases",
                qsim::parse_benchmark_circuit("  H-Sweep ") ==
                    qsim::BenchmarkCircuit::HadamardSweep &&
                qsim::parse_benchmark_circuit(" GHZ ") ==
                    qsim::BenchmarkCircuit::EntangleChain &&
                qsim::parse_benchmark_circuit("Mixed") ==
                    qsim::BenchmarkCircuit::MixedLayer);

        qsim::BenchmarkConfig cfg{};
        cfg.qubit_counts = {10, 8, 8};   // Intentionally unsorted + duplicate
        cfg.thread_counts = {2, 1, 2};   // Intentionally unsorted + duplicate
        cfg.warmup_runs = 1;
        cfg.measured_runs = 3;
        cfg.circuit = qsim::BenchmarkCircuit::MixedLayer;
        cfg.label = "  Unit_Bench_Test  ";
        cfg.include_timestamp = true;

        const qsim::BenchmarkReport report = qsim::run_scaling_benchmark(cfg);
        t.check("Benchmark deduplicates & sorts rows (2 qubits x 2 threads = 4 rows)",
                report.rows.size() == 4 &&
                report.rows[0].num_qubits == 8 &&
                report.rows[0].threads_requested == 1 &&
                report.rows[2].num_qubits == 10);
        t.check("Benchmark label normalized & UTC timestamp populated",
                report.label == "unit_bench_test" &&
                report.captured_at_utc.size() == 20 &&
                report.captured_at_utc.back() == 'Z');
        t.check("1-thread baseline row reports 1.00x speedup and valid checksum",
                std::abs(report.rows[0].speedup_vs_1t - 1.0) < kTol &&
                std::isfinite(report.rows[0].checksum));

        const std::string text = qsim::format_benchmark_report(report);
        t.check("Formatted benchmark table includes header and Speedup column",
                text.find("Median(ms)") != std::string::npos &&
                text.find("Efficiency") != std::string::npos);

        // Verify empty report formats cleanly without divide-by-zero.
        t.check("Empty BenchmarkReport formats safely",
                qsim::format_benchmark_report(qsim::BenchmarkReport{}).find(
                    "(no benchmark rows)") != std::string::npos);

        // Write CSV to temp folder, verify contents, and remove it cleanly.
        const std::filesystem::path tmp_csv =
            std::filesystem::temp_directory_path() / "qsim_omp_test_bench.csv";
        qsim::write_benchmark_csv(report, tmp_csv.string());

        std::ifstream ifs(tmp_csv);
        std::size_t line_count = 0;
        std::string line;
        while (std::getline(ifs, line)) {
            ++line_count;
        }
        ifs.close();
        std::error_code ec;
        std::filesystem::remove(tmp_csv, ec);
        t.check("CSV export writes header + 4 data rows (5 lines total)",
                line_count == 5);

        // Verify CSV escaping quotes commas and neutralizes formula prefix.
        qsim::BenchmarkReport special{};
        special.label = "=sum,test";
        special.circuit_name = "hadamard_sweep";
        special.rows.push_back(report.rows[0]);
        const std::string escaped_csv = qsim::format_benchmark_csv(special);
        t.check("CSV export escapes commas and formula-prefix characters",
                escaped_csv.find("\"'=sum,test\"") != std::string::npos);

        // Single-point convenience API with timestamp omitted.
        const qsim::BenchmarkReport single =
            qsim::run_single_benchmark(6, 1, "ghz", 2, false);
        t.check("run_single_benchmark omits timestamp when requested",
                single.rows.size() == 1 && single.captured_at_utc.empty());

        // Multi-threaded benchmark isolation test (2 concurrent threads).
        std::vector<std::uint64_t> bench_ids(2, 0);
        std::vector<int> bench_ok(2, 0);
        std::vector<std::thread> workers;
        for (std::size_t i = 0; i < 2; ++i) {
            workers.emplace_back([i, &bench_ids, &bench_ok]() {
                const qsim::BenchmarkReport r =
                    qsim::run_single_benchmark(8, 1, "hadamard_sweep", 2, false);
                bench_ids[i] = r.benchmark_id;
                bench_ok[i] = (r.rows.size() == 1 && std::isfinite(r.rows[0].checksum)) ? 1 : 0;
            });
        }
        for (std::thread& w : workers) {
            w.join();
        }
        t.check("Concurrent single benchmarks produce unique atomic IDs",
                bench_ok[0] == 1 && bench_ok[1] == 1 && bench_ids[0] != bench_ids[1]);
    }

    // 9. Piece 6 edge-case exception checks
    const std::uint64_t bench_ids_before = qsim::total_reported_benchmarks();
    t.expect_throws<std::invalid_argument>("null circuit name rejected", [] {
        (void)qsim::parse_benchmark_circuit(nullptr);
    });
    t.expect_throws<std::invalid_argument>("whitespace circuit name rejected", [] {
        (void)qsim::parse_benchmark_circuit("   \t ");
    });
    t.expect_throws<std::invalid_argument>("unknown circuit name rejected", [] {
        (void)qsim::parse_benchmark_circuit("grover");
    });
    t.expect_throws<std::invalid_argument>("empty qubit_counts rejected", [] {
        qsim::BenchmarkConfig bad{};
        bad.qubit_counts.clear();
        qsim::validate_benchmark_config(bad);
    });
    t.expect_throws<std::invalid_argument>("zero measured_runs rejected", [] {
        qsim::BenchmarkConfig bad{};
        bad.measured_runs = 0;
        qsim::validate_benchmark_config(bad);
    });
    t.expect_throws<std::invalid_argument>("1-qubit EntangleChain rejected", [] {
        qsim::BenchmarkConfig bad{};
        bad.circuit = qsim::BenchmarkCircuit::EntangleChain;
        bad.qubit_counts = {1};
        qsim::validate_benchmark_config(bad);
    });
    t.expect_throws<std::invalid_argument>("0 threads rejected", [] {
        qsim::BenchmarkConfig bad{};
        bad.thread_counts = {0};
        qsim::validate_benchmark_config(bad);
    });
    t.expect_throws<std::length_error>("qubits above safety cap rejected", [] {
        qsim::BenchmarkConfig bad{};
        bad.qubit_counts = {30};
        qsim::validate_benchmark_config(bad);
    });
    t.expect_throws<std::invalid_argument>("null CSV path rejected", [] {
        qsim::write_benchmark_csv(qsim::BenchmarkReport{}, nullptr);
    });
    t.expect_throws<std::invalid_argument>("whitespace CSV path rejected", [] {
        qsim::write_benchmark_csv(qsim::BenchmarkReport{}, "   ");
    });
    t.expect_throws<std::invalid_argument>("directory CSV path rejected", [] {
        qsim::write_benchmark_csv(qsim::BenchmarkReport{}, "benchmarks/");
    });
    t.check("Failed benchmark calls do not burn benchmark IDs",
            qsim::total_reported_benchmarks() == bench_ids_before);

    // 10. Zero memory leak / balanced lifecycle telemetry
    const qsim::TelemetrySnapshot snap = qsim::QSimRuntime::instance().snapshot();
    t.check("All StateVector instances cleaned up (active=0, bytes=0)",
            snap.active_instances == 0 && snap.bytes_in_use == 0);

    std::cout << "\n[Test Summary] Passed: " << t.passed
              << " | Failed: " << t.failed << '\n';
    return (t.failed == 0) ? 0 : 1;
}