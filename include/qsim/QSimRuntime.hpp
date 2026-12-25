#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace qsim {

// Immutable value-copy snapshot of runtime counters.
// Returning this struct by value prevents callers from holding references
// to shared mutable state across threads.
struct TelemetrySnapshot {
    std::uint64_t total_created;
    std::uint64_t active_instances;
    std::uint64_t bytes_in_use;
    std::uint64_t validation_errors;
    bool lock_free_counters;
    std::string captured_at_utc;
};

// Thread-safe Singleton managing program-wide limits, lock-free ID/memory
// counters, timestamps, and input-normalization utilities.
class QSimRuntime {
public:
    // Shared compile-time limits (immutable constants — zero runtime overhead).
    static constexpr std::size_t kMinQubits = 1;
    // 2^26 * 16 bytes = 1 GiB. Safe ceiling for typical 8–16 GB laptops.
    // Callers can explicitly raise this limit per StateVector when needed.
    static constexpr std::size_t kDefaultMaxQubits = 26;
    static constexpr double kDefaultNormTolerance = 1e-10;
    static constexpr std::size_t kDefaultMaxLabelLength = 64;

    // Meyers' Singleton: C++11+ guarantees thread-safe initialization of a
    // function-local static without requiring us to manage a manual mutex.
    static QSimRuntime& instance() noexcept;

    // Delete copy and move operations so a second instance can never be created.
    QSimRuntime(const QSimRuntime&) = delete;
    QSimRuntime& operator=(const QSimRuntime&) = delete;
    QSimRuntime(QSimRuntime&&) = delete;
    QSimRuntime& operator=(QSimRuntime&&) = delete;

    // Lock-free atomic telemetry hooks called by StateVector lifecycle methods.
    std::uint64_t record_state_created(std::uint64_t allocated_bytes) noexcept;
    void record_state_destroyed(std::uint64_t released_bytes) noexcept;
    void record_validation_error() noexcept;

    // Returns a copied snapshot of current telemetry plus an ISO-8601 UTC timestamp.
    // Note: each atomic counter is read safely without locks; two concurrent threads
    // may observe slightly staggered values across different fields.
    TelemetrySnapshot snapshot() const;

    // Checks whether the platform executes 64-bit atomic counters lock-free.
    bool are_counters_lock_free() const noexcept;

    // Returns the current UTC time formatted as "YYYY-MM-DDTHH:MM:SSZ".
    static std::string current_utc_timestamp();

    // Formats raw bytes into human-readable binary units (e.g., "512.00 MiB").
    static std::string format_bytes(std::uint64_t bytes);

    // Validates and normalizes user-supplied labels:
    // - Rejects nullptr, empty strings, whitespace-only strings, control chars,
    //   and strings longer than max_length.
    // - Trims outer whitespace, collapses repeated interior spaces to one space,
    //   and lowercases ASCII characters to eliminate casing mismatches.
    static std::string validate_and_normalize_label(
        std::string_view raw_label,
        std::size_t max_length = kDefaultMaxLabelLength);

    // Explicit const char* overload safely catches nullptr before constructing
    // a std::string_view (constructing string_view from nullptr is UB in C++17).
    static std::string validate_and_normalize_label(
        const char* raw_label,
        std::size_t max_length = kDefaultMaxLabelLength);

private:
    // Private constructor and destructor prevent direct creation on stack/heap.
    QSimRuntime() noexcept = default;
    ~QSimRuntime() noexcept = default;

    // Independent atomic counters avoid mutex locks and race conditions.
    std::atomic<std::uint64_t> next_state_id_{1};
    std::atomic<std::uint64_t> total_created_{0};
    std::atomic<std::uint64_t> active_instances_{0};
    std::atomic<std::uint64_t> bytes_in_use_{0};
    std::atomic<std::uint64_t> validation_errors_{0};
};

}  // namespace qsim