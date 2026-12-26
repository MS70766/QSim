#include "qsim/Gates.hpp"
#include "qsim/Measurements.hpp"
#include "qsim/ParallelConfig.hpp"
#include "qsim/QSimRuntime.hpp"
#include "qsim/StateVector.hpp"

#include <iostream>
#include <stdexcept>

int main() {
    try {
        std::cout << "[OpenMP Runtime] Enabled: "
                  << (qsim::is_openmp_enabled() ? "YES" : "NO")
                  << " | Max Threads: " << qsim::hardware_thread_count() << "\n\n";

        // 1. Small 2-qubit Bell state: Auto mode stays sequential to avoid overhead.
        qsim::StateVector bell(2, "  Bell_Auto_Demo  ");
        qsim::prepare_bell_state(bell);
        const qsim::MeasurementResult bell_res = qsim::measure_state(bell, 2000, 2026, true);
        std::cout << qsim::format_measurement_result(bell_res, "ket") << '\n';

        // 2. Large 16-qubit GHZ state (65,536 amplitudes = 1 MiB): Auto uses OpenMP.
        qsim::ParallelOptions auto_plan_opts{};
        auto_plan_opts.mode = qsim::ExecutionMode::Auto;
        auto_plan_opts.include_timestamp = true;
        std::cout << qsim::format_parallel_plan(
                         qsim::resolve_parallel_plan(16, 32768, auto_plan_opts))
                  << '\n';

        qsim::StateVector ghz16(16, "  GHZ_16Q_OpenMP  ");
        qsim::prepare_ghz_state(ghz16);

        qsim::MeasurementOptions par_meas{};
        par_meas.shots = 50000;
        par_meas.use_seed = true;
        par_meas.seed = 2026;
        par_meas.include_timestamp = true;
        par_meas.parallel.mode = qsim::ExecutionMode::Auto;
        const qsim::MeasurementResult ghz_res = qsim::measure_state(ghz16, par_meas);
        std::cout << qsim::format_measurement_result(ghz_res, "0b", 4) << '\n';

        // 3. Runtime telemetry summary.
        const qsim::TelemetrySnapshot snap = qsim::QSimRuntime::instance().snapshot();
        std::cout << "[Telemetry @ " << snap.captured_at_utc << "]\n"
                  << "  Total States Created  : " << snap.total_created << '\n'
                  << "  Active Instances      : " << snap.active_instances << '\n'
                  << "  Bytes In Use          : "
                  << qsim::QSimRuntime::format_bytes(snap.bytes_in_use) << '\n'
                  << "  Parallel Dispatches   : " << qsim::total_parallel_dispatches() << '\n'
                  << "  Sequential Fallbacks  : " << qsim::total_sequential_fallbacks() << '\n'
                  << "  Measurements Run      : " << qsim::total_reported_measurements() << '\n';
        return 0;
    } catch (const std::exception& fatal) {
        std::cerr << "[FATAL] " << fatal.what() << '\n';
        return 1;
    }
}
