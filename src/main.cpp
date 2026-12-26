#include "qsim/Benchmark.hpp"
#include "qsim/ParallelConfig.hpp"
#include "qsim/QSimRuntime.hpp"

#include <iostream>
#include <stdexcept>

int main() {
    try {
        qsim::BenchmarkConfig cfg{};
        cfg.label = "  QSim_OMP_Hadamard_Scaling  ";
        cfg.circuit = qsim::BenchmarkCircuit::HadamardSweep;
        cfg.qubit_counts = {10, 14, 18, 20, 22};
        cfg.thread_counts = qsim::default_benchmark_threads();
        cfg.warmup_runs = 1;
        cfg.measured_runs = 3;
        cfg.include_timestamp = true;

        std::cout << "[Running Strong-Scaling Benchmark]\n"
                  << "  OpenMP Enabled : " << (qsim::is_openmp_enabled() ? "YES" : "NO")
                  << " | Hardware Threads : " << qsim::hardware_thread_count() << "\n\n";

        const qsim::BenchmarkReport report = qsim::run_scaling_benchmark(cfg);
        std::cout << qsim::format_benchmark_report(report) << '\n';

        const char* csv_path = "benchmarks/results.csv";
        qsim::write_benchmark_csv(report, csv_path);
        std::cout << "[Saved CSV] " << csv_path << "\n\n";

        const qsim::TelemetrySnapshot snap = qsim::QSimRuntime::instance().snapshot();
        std::cout << "[Telemetry @ " << snap.captured_at_utc << "]\n"
                  << "  Total States Created : " << snap.total_created << '\n'
                  << "  Active Instances     : " << snap.active_instances << '\n'
                  << "  Bytes In Use         : "
                  << qsim::QSimRuntime::format_bytes(snap.bytes_in_use) << '\n'
                  << "  Benchmarks Run       : " << qsim::total_reported_benchmarks() << '\n';
        return 0;
    } catch (const std::exception& fatal) {
        std::cerr << "[FATAL] " << fatal.what() << '\n';
        return 1;
    }
}
