#include "qsim/StateVector.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace qsim {

StateVector::StateVector(std::size_t num_qubits) {
    initialize(num_qubits, "unnamed_state", QSimRuntime::kDefaultMaxQubits);
}

StateVector::StateVector(
    std::size_t num_qubits,
    std::string_view label,
    std::size_t max_allowed_qubits) {
    initialize(num_qubits, label, max_allowed_qubits);
}

StateVector::StateVector(
    std::size_t num_qubits,
    const char* label,
    std::size_t max_allowed_qubits) {
    // Validate null pointer immediately before creating a std::string_view.
    const std::string normalized_label =
        QSimRuntime::validate_and_normalize_label(label);
    initialize(num_qubits, normalized_label, max_allowed_qubits);
}

void StateVector::initialize(
    std::size_t num_qubits,
    std::string_view label,
    std::size_t max_allowed_qubits) {
    // Step 1: Validate label (throws std::invalid_argument on bad input).
    std::string normalized_label =
        QSimRuntime::validate_and_normalize_label(label);

    // Step 2: Validate qubit count and guard against bit-shift / byte overflow.
    const std::size_t dimension = calculate_state_size(num_qubits, max_allowed_qubits);
    const std::uint64_t bytes_needed =
        static_cast<std::uint64_t>(dimension) * static_cast<std::uint64_t>(sizeof(Complex));

    // Step 3: Allocate exact memory ONCE so no hidden vector resizing happens.
    // Do this BEFORE incrementing runtime telemetry so an OOM error leaves counters clean.
    std::vector<Complex> storage;
    try {
        storage.assign(dimension, Complex{0.0, 0.0});
    } catch (const std::bad_alloc&) {
        QSimRuntime::instance().record_validation_error();
        throw std::runtime_error(
            "Out of memory while allocating " +
            QSimRuntime::format_bytes(bytes_needed) + " for " +
            std::to_string(num_qubits) + " qubits.");
    }

    // Step 4: Initialize the quantum state to |0...0>.
    storage[0] = Complex{1.0, 0.0};

    // Step 5: Capture creation timestamp once (never inside hot mutation loops).
    std::string timestamp = QSimRuntime::current_utc_timestamp();

    // Step 6: Commit fields and register atomically (all remaining ops are safe).
    num_qubits_ = num_qubits;
    label_ = std::move(normalized_label);
    created_at_utc_ = std::move(timestamp);
    amplitudes_ = std::move(storage);
    id_ = QSimRuntime::instance().record_state_created(bytes_needed);
}

StateVector::StateVector(const StateVector& other) {
    // Handle copying a moved-from object gracefully.
    if (other.id_ == 0) {
        return;
    }

    // Copy memory first so telemetry is never incremented if allocation throws.
    std::vector<Complex> copied_storage = other.amplitudes_;
    const std::uint64_t bytes_needed =
        static_cast<std::uint64_t>(copied_storage.size()) *
        static_cast<std::uint64_t>(sizeof(Complex));

    num_qubits_ = other.num_qubits_;
    label_ = other.label_;
    created_at_utc_ = QSimRuntime::current_utc_timestamp();
    amplitudes_ = std::move(copied_storage);
    id_ = QSimRuntime::instance().record_state_created(bytes_needed);
}

StateVector& StateVector::operator=(const StateVector& other) {
    if (this == &other) {
        return *this;
    }
    // Copy-and-swap gives strong exception safety: if copying throws, *this is
    // unchanged; when 'temp' leaves scope, it unregisters our previous bytes.
    StateVector temp(other);
    swap(temp);
    return *this;
}

StateVector::StateVector(StateVector&& other) noexcept
    : id_(other.id_),
      num_qubits_(other.num_qubits_),
      label_(std::move(other.label_)),
      created_at_utc_(std::move(other.created_at_utc_)),
      amplitudes_(std::move(other.amplitudes_)) {
    // Mark source as moved-from so its destructor will not double-decrement telemetry.
    other.id_ = 0;
    other.num_qubits_ = 0;
}

StateVector& StateVector::operator=(StateVector&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    if (id_ != 0) {
        QSimRuntime::instance().record_state_destroyed(
            static_cast<std::uint64_t>(num_bytes()));
    }

    id_ = other.id_;
    num_qubits_ = other.num_qubits_;
    label_ = std::move(other.label_);
    created_at_utc_ = std::move(other.created_at_utc_);
    amplitudes_ = std::move(other.amplitudes_);

    other.id_ = 0;
    other.num_qubits_ = 0;
    other.amplitudes_.clear();
    return *this;
}

StateVector::~StateVector() noexcept {
    if (id_ != 0) {
        QSimRuntime::instance().record_state_destroyed(
            static_cast<std::uint64_t>(num_bytes()));
    }
}

void StateVector::swap(StateVector& other) noexcept {
    using std::swap;
    swap(id_, other.id_);
    swap(num_qubits_, other.num_qubits_);
    swap(label_, other.label_);
    swap(created_at_utc_, other.created_at_utc_);
    swap(amplitudes_, other.amplitudes_);
}

std::uint64_t StateVector::id() const noexcept { return id_; }
std::size_t StateVector::num_qubits() const noexcept { return num_qubits_; }
std::size_t StateVector::size() const noexcept { return amplitudes_.size(); }
std::size_t StateVector::num_bytes() const noexcept {
    return amplitudes_.size() * sizeof(Complex);
}
const std::string& StateVector::label() const noexcept { return label_; }
const std::string& StateVector::created_at_utc() const noexcept {
    return created_at_utc_;
}
const std::vector<Complex>& StateVector::amplitudes() const noexcept {
    return amplitudes_;
}

Complex StateVector::amplitude(std::size_t basis_index) const {
    if (basis_index >= amplitudes_.size()) {
        QSimRuntime::instance().record_validation_error();
        throw std::out_of_range(
            "Basis index " + std::to_string(basis_index) +
            " is out of range for state size " + std::to_string(amplitudes_.size()) + ".");
    }
    return amplitudes_[basis_index];
}

double StateVector::probability(std::size_t basis_index) const {
    // std::norm(z) computes real*real + imag*imag directly — skipping std::sqrt()
    // saves latency compared with std::abs(z) * std::abs(z).
    return std::norm(amplitude(basis_index));
}

Complex StateVector::amplitude_for_basis(std::string_view basis_label) const {
    if (num_qubits_ == 0) {
        QSimRuntime::instance().record_validation_error();
        throw std::logic_error("Cannot query basis state on a moved-from StateVector.");
    }
    const std::size_t index = parse_basis_index(basis_label, num_qubits_);
    return amplitudes_[index];
}

Complex StateVector::amplitude_for_basis(const char* basis_label) const {
    if (num_qubits_ == 0) {
        QSimRuntime::instance().record_validation_error();
        throw std::logic_error("Cannot query basis state on a moved-from StateVector.");
    }
    const std::size_t index = parse_basis_index(basis_label, num_qubits_);
    return amplitudes_[index];
}

void StateVector::set_amplitude(std::size_t basis_index, Complex value) {
    if (basis_index >= amplitudes_.size()) {
        QSimRuntime::instance().record_validation_error();
        throw std::out_of_range(
            "Cannot set basis index " + std::to_string(basis_index) +
            " for state size " + std::to_string(amplitudes_.size()) + ".");
    }

    if (!std::isfinite(value.real()) || !std::isfinite(value.imag())) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Amplitude components must be finite numbers (NaN/Inf rejected).");
    }

    amplitudes_[basis_index] = value;
}

Complex& StateVector::unsafe_at(std::size_t basis_index) noexcept {
    return amplitudes_[basis_index];
}

const Complex& StateVector::unsafe_at(std::size_t basis_index) const noexcept {
    return amplitudes_[basis_index];
}

Complex* StateVector::raw_data() noexcept { return amplitudes_.data(); }
const Complex* StateVector::raw_data() const noexcept { return amplitudes_.data(); }

void StateVector::reset() noexcept {
    if (amplitudes_.empty()) {
        return;
    }
    std::fill(amplitudes_.begin(), amplitudes_.end(), Complex{0.0, 0.0});
    amplitudes_[0] = Complex{1.0, 0.0};
}

double StateVector::total_probability() const noexcept {
    double sum = 0.0;
    for (const Complex& amp : amplitudes_) {
        sum += std::norm(amp);
    }
    return sum;
}

bool StateVector::is_normalized(double tolerance) const {
    if (!std::isfinite(tolerance) || tolerance < 0.0) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Normalization tolerance must be finite and >= 0.");
    }
    if (amplitudes_.empty()) {
        return false;
    }
    return std::abs(total_probability() - 1.0) <= tolerance;
}

void StateVector::normalize() {
    if (amplitudes_.empty()) {
        QSimRuntime::instance().record_validation_error();
        throw std::logic_error("Cannot normalize a moved-from StateVector.");
    }

    const double sum_prob = total_probability();
    if (!std::isfinite(sum_prob) || sum_prob <= 0.0) {
        QSimRuntime::instance().record_validation_error();
        throw std::domain_error(
            "Cannot normalize a zero or non-finite state vector.");
    }

    // Precompute reciprocal ONCE — multiplication is much faster than division
    // inside a loop of 2^N amplitudes.
    const double inv_norm = 1.0 / std::sqrt(sum_prob);
    for (Complex& amp : amplitudes_) {
        amp *= inv_norm;
    }
}

std::size_t StateVector::calculate_state_size(
    std::size_t num_qubits,
    std::size_t max_allowed_qubits) {
    // Shifting by >= width of size_t (64 on 64-bit platforms) is undefined behavior.
    constexpr std::size_t kMaxShiftBits =
        static_cast<std::size_t>(std::numeric_limits<std::size_t>::digits - 1);

    if (num_qubits < QSimRuntime::kMinQubits) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Number of qubits must be at least 1.");
    }

    if (num_qubits > kMaxShiftBits) {
        QSimRuntime::instance().record_validation_error();
        throw std::length_error(
            "Number of qubits (" + std::to_string(num_qubits) +
            ") exceeds 64-bit integer shift limit (" +
            std::to_string(kMaxShiftBits) + ").");
    }

    if (num_qubits > max_allowed_qubits) {
        QSimRuntime::instance().record_validation_error();
        throw std::length_error(
            "Requested " + std::to_string(num_qubits) +
            " qubits, which exceeds configured safety limit of " +
            std::to_string(max_allowed_qubits) + " qubits.");
    }

    const std::size_t dimension = std::size_t{1} << num_qubits;

    // Guard against size_t overflow when computing dimension * sizeof(Complex).
    if (dimension > (std::numeric_limits<std::size_t>::max() / sizeof(Complex))) {
        QSimRuntime::instance().record_validation_error();
        throw std::length_error("State vector byte size overflows std::size_t.");
    }

    return dimension;
}

std::size_t StateVector::parse_basis_index(
    const char* basis_label,
    std::size_t expected_qubits) {
    if (basis_label == nullptr) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Basis state label cannot be null.");
    }
    return parse_basis_index(std::string_view(basis_label), expected_qubits);
}

std::size_t StateVector::parse_basis_index(
    std::string_view basis_label,
    std::size_t expected_qubits) {
    if (expected_qubits == 0) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Expected qubit count must be at least 1.");
    }

    if (basis_label.data() == nullptr || basis_label.empty()) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Basis state label cannot be empty.");
    }

    // Step 1: Trim leading and trailing whitespace.
    std::size_t start = 0;
    while (start < basis_label.size() &&
           std::isspace(static_cast<unsigned char>(basis_label[start])) != 0) {
        ++start;
    }
    if (start == basis_label.size()) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Basis state label cannot contain only whitespace.");
    }

    std::size_t end = basis_label.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(basis_label[end - 1])) != 0) {
        --end;
    }

    std::string_view cleaned = basis_label.substr(start, end - start);

    // Step 2: Handle optional Dirac ket notation |...>, rejecting mismatched brackets.
    const bool has_open = (cleaned.front() == '|');
    const bool has_close = (cleaned.back() == '>');
    if (has_open != has_close) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Malformed ket notation: expected matching '|' and '>' brackets.");
    }
    if (has_open && has_close) {
        if (cleaned.size() <= 2) {
            QSimRuntime::instance().record_validation_error();
            throw std::invalid_argument("Ket notation '|>' contains no bits.");
        }
        cleaned = cleaned.substr(1, cleaned.size() - 2);
    }

    // Step 3: Strip optional case-insensitive binary prefix ("0b" or "0B").
    if (cleaned.size() >= 2 && cleaned[0] == '0' &&
        (cleaned[1] == 'b' || cleaned[1] == 'B')) {
        cleaned = cleaned.substr(2);
    }

    // Step 4: Verify exact bitstring length matches qubit count.
    if (cleaned.size() != expected_qubits) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument(
            "Basis bitstring length (" + std::to_string(cleaned.size()) +
            ") does not match qubit count (" + std::to_string(expected_qubits) + ").");
    }

    // Step 5: Convert big-endian binary string (leftmost char = MSB) to index.
    std::size_t index = 0;
    for (char ch : cleaned) {
        index <<= 1U;
        if (ch == '1') {
            index |= 1U;
        } else if (ch != '0') {
            QSimRuntime::instance().record_validation_error();
            throw std::invalid_argument(
                "Basis state label must contain only '0' and '1' characters.");
        }
    }

    return index;
}

std::string StateVector::format_basis_state(
    std::size_t basis_index,
    std::size_t num_qubits) {
    const std::size_t dimension = calculate_state_size(
        num_qubits, static_cast<std::size_t>(std::numeric_limits<std::size_t>::digits - 1));
    if (basis_index >= dimension) {
        QSimRuntime::instance().record_validation_error();
        throw std::out_of_range("Basis index exceeds 2^num_qubits for formatting.");
    }

    std::string ket;
    ket.reserve(num_qubits + 2);
    ket.push_back('|');
    // Big-endian formatting: bit (num_qubits - 1) printed first, bit 0 last.
    for (std::size_t i = num_qubits; i > 0; --i) {
        const std::size_t bit_position = i - 1;
        const bool is_one = ((basis_index >> bit_position) & std::size_t{1}) != 0;
        ket.push_back(is_one ? '1' : '0');
    }
    ket.push_back('>');
    return ket;
}

std::string StateVector::format_summary(
    std::size_t max_terms_to_show,
    double zero_threshold) const {
    if (!std::isfinite(zero_threshold) || zero_threshold < 0.0) {
        QSimRuntime::instance().record_validation_error();
        throw std::invalid_argument("Zero display threshold must be finite and >= 0.");
    }

    std::ostringstream out;
    out << "StateVector Summary\n"
        << "  ID           : " << id_ << '\n'
        << "  Label        : " << (label_.empty() ? "(moved-from)" : label_) << '\n'
        << "  Created UTC  : " << (created_at_utc_.empty() ? "n/a" : created_at_utc_) << '\n'
        << "  Snapshot UTC : " << QSimRuntime::current_utc_timestamp() << '\n'
        << "  Qubits       : " << num_qubits_ << '\n'
        << "  Dimension    : " << amplitudes_.size() << '\n'
        << "  Memory       : " << QSimRuntime::format_bytes(static_cast<std::uint64_t>(num_bytes())) << '\n';

    if (amplitudes_.empty()) {
        out << "  Status       : empty (moved-from)\n";
        return out.str();
    }

    const double sum_prob = total_probability();
    out << std::fixed << std::setprecision(10)
        << "  Total Prob   : " << sum_prob << '\n'
        << "  Normalized   : "
        << (std::abs(sum_prob - 1.0) <= QSimRuntime::kDefaultNormTolerance ? "yes" : "no")
        << '\n';

    if (max_terms_to_show == 0) {
        return out.str();
    }

    out << "  Non-zero Basis States:\n";
    std::size_t shown = 0;
    std::size_t total_nonzero = 0;

    for (std::size_t idx = 0; idx < amplitudes_.size(); ++idx) {
        const Complex& amp = amplitudes_[idx];
        const double prob = std::norm(amp);
        if (prob <= zero_threshold * zero_threshold) {
            continue;
        }

        ++total_nonzero;
        if (shown < max_terms_to_show) {
            // Suppress "-0.000000" visual artifacts for near-zero components.
            const double clean_real = (std::abs(amp.real()) < 1e-15) ? 0.0 : amp.real();
            const double clean_imag = (std::abs(amp.imag()) < 1e-15) ? 0.0 : amp.imag();
            const char sign = (clean_imag < 0.0) ? '-' : '+';

            out << "    " << format_basis_state(idx, num_qubits_)
                << " : (" << std::setprecision(6) << clean_real
                << ' ' << sign << ' ' << std::abs(clean_imag) << "i)"
                << "  [prob: " << std::setprecision(2) << (prob * 100.0) << "%]\n";
            ++shown;
        }
    }

    if (total_nonzero > shown) {
        out << "    ... (" << (total_nonzero - shown) << " more non-zero states hidden)\n";
    }
    return out.str();
}

}  // namespace qsim