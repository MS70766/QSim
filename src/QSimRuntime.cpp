#include "qsim/QSimRuntime.hpp"

#include <cctype>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qsim {

QSimRuntime& QSimRuntime::instance() noexcept {
    static QSimRuntime singleton_instance;
    return singleton_instance;
}

std::uint64_t QSimRuntime::record_state_created(std::uint64_t allocated_bytes) noexcept {
    // memory_order_relaxed is fast and sufficient here because each counter is
    // independent (we are not synchronizing access to another payload via it).
    const std::uint64_t assigned_id =
        next_state_id_.fetch_add(1, std::memory_order_relaxed);
    total_created_.fetch_add(1, std::memory_order_relaxed);
    active_instances_.fetch_add(1, std::memory_order_relaxed);
    bytes_in_use_.fetch_add(allocated_bytes, std::memory_order_relaxed);
    return assigned_id;
}

void QSimRuntime::record_state_destroyed(std::uint64_t released_bytes) noexcept {
    active_instances_.fetch_sub(1, std::memory_order_relaxed);
    bytes_in_use_.fetch_sub(released_bytes, std::memory_order_relaxed);
}

void QSimRuntime::record_validation_error() noexcept {
    validation_errors_.fetch_add(1, std::memory_order_relaxed);
}

TelemetrySnapshot QSimRuntime::snapshot() const {
    TelemetrySnapshot snap{};
    snap.total_created = total_created_.load(std::memory_order_relaxed);
    snap.active_instances = active_instances_.load(std::memory_order_relaxed);
    snap.bytes_in_use = bytes_in_use_.load(std::memory_order_relaxed);
    snap.validation_errors = validation_errors_.load(std::memory_order_relaxed);
    snap.lock_free_counters = are_counters_lock_free();
    snap.captured_at_utc = current_utc_timestamp();
    return snap;
}

bool QSimRuntime::are_counters_lock_free() const noexcept {
    return next_state_id_.is_lock_free() &&
           total_created_.is_lock_free() &&
           active_instances_.is_lock_free() &&
           bytes_in_use_.is_lock_free() &&
           validation_errors_.is_lock_free();
}

std::string QSimRuntime::current_utc_timestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t raw_time = std::chrono::system_clock::to_time_t(now);
    std::tm utc_tm{};

    // Use platform thread-safe converters instead of std::gmtime(), which
    // writes into a shared static buffer and causes data races across threads.
#if defined(_WIN32)
    if (gmtime_s(&utc_tm, &raw_time) != 0) {
        return "1970-01-01T00:00:00Z";
    }
#else
    if (gmtime_r(&raw_time, &utc_tm) == nullptr) {
        return "1970-01-01T00:00:00Z";
    }
#endif

    char buffer[32]{};
    const std::size_t written =
        std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &utc_tm);
    if (written == 0) {
        return "1970-01-01T00:00:00Z";
    }
    return std::string(buffer, written);
}

std::string QSimRuntime::format_bytes(std::uint64_t bytes) {
    constexpr const char* kUnits[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    constexpr std::size_t kUnitCount = sizeof(kUnits) / sizeof(kUnits[0]);

    double value = static_cast<double>(bytes);
    std::size_t unit_index = 0;

    while (value >= 1024.0 && unit_index + 1 < kUnitCount) {
        value /= 1024.0;
        ++unit_index;
    }

    std::ostringstream out;
    if (unit_index == 0) {
        out << bytes << " B";
    } else {
        out << std::fixed << std::setprecision(2) << value << ' ' << kUnits[unit_index];
    }
    return out.str();
}

std::string QSimRuntime::validate_and_normalize_label(
    const char* raw_label,
    std::size_t max_length) {
    if (raw_label == nullptr) {
        instance().record_validation_error();
        throw std::invalid_argument("State label cannot be null.");
    }
    return validate_and_normalize_label(std::string_view(raw_label), max_length);
}

std::string QSimRuntime::validate_and_normalize_label(
    std::string_view raw_label,
    std::size_t max_length) {
    if (max_length == 0) {
        instance().record_validation_error();
        throw std::invalid_argument("Maximum label length must be greater than zero.");
    }

    if (raw_label.data() == nullptr || raw_label.empty()) {
        instance().record_validation_error();
        throw std::invalid_argument("State label cannot be empty.");
    }

    // Step 1: Find first and last non-whitespace characters.
    // Always cast char -> unsigned char before std::isspace/std::tolower to avoid UB.
    std::size_t start = 0;
    while (start < raw_label.size() &&
           std::isspace(static_cast<unsigned char>(raw_label[start])) != 0) {
        ++start;
    }

    if (start == raw_label.size()) {
        instance().record_validation_error();
        throw std::invalid_argument("State label cannot contain only whitespace.");
    }

    std::size_t end = raw_label.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(raw_label[end - 1])) != 0) {
        --end;
    }

    // Step 2: Validate characters, collapse interior whitespace, and lowercase.
    std::string normalized;
    normalized.reserve(end - start);  // Single allocation — avoids repeated resizing.
    bool previous_was_space = false;

    for (std::size_t i = start; i < end; ++i) {
        const unsigned char ch = static_cast<unsigned char>(raw_label[i]);

        // Reject ASCII control characters (newlines, tabs, null bytes, DEL, etc.).
        if (ch < 32U || ch == 127U) {
            instance().record_validation_error();
            throw std::invalid_argument(
                "State label cannot contain control characters (e.g., tabs or newlines).");
        }

        if (std::isspace(ch) != 0) {
            if (!previous_was_space) {
                normalized.push_back(' ');
                previous_was_space = true;
            }
        } else {
            normalized.push_back(static_cast<char>(std::tolower(ch)));
            previous_was_space = false;
        }
    }

    if (normalized.size() > max_length) {
        instance().record_validation_error();
        throw std::invalid_argument(
            "State label exceeds maximum allowed length of " +
            std::to_string(max_length) + " characters.");
    }

    return normalized;
}

}  // namespace qsim