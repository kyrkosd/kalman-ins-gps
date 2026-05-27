#include "kalman/sensor_models.hpp"
#include <cmath>

// ---- IMUSimulator ----

IMUSimulator::IMUSimulator(double sigma_accel, double sigma_bias_drift, unsigned seed)
    : rng_(seed),
      accel_noise_(0.0, sigma_accel),
      bias_noise_(0.0, 1.0),           // scaled manually in measure()
      bias_(ControlVec::Zero()),
      sigma_bias_drift_(sigma_bias_drift)
{}

ControlVec IMUSimulator::measure(const ControlVec& true_accel, double dt) {
    // Bias random walk: bias += N(0, sigma_bias_drift) * sqrt(dt)
    // sqrt(dt) converts the continuous-time spectral density to a discrete step
    const double bias_step_std = sigma_bias_drift_ * std::sqrt(dt);
    bias_(0) += bias_noise_(rng_) * bias_step_std;
    bias_(1) += bias_noise_(rng_) * bias_step_std;

    ControlVec meas;
    meas(0) = true_accel(0) + bias_(0) + accel_noise_(rng_);
    meas(1) = true_accel(1) + bias_(1) + accel_noise_(rng_);
    return meas;
}

// ---- GPSSimulator ----

GPSSimulator::GPSSimulator(double sigma_gps, unsigned seed)
    : rng_(seed),
      noise_(0.0, sigma_gps)
{}

std::optional<MeasVec> GPSSimulator::measure(const MeasVec& true_pos, bool available) {
    if (!available) return std::nullopt;

    MeasVec meas;
    meas(0) = true_pos(0) + noise_(rng_);
    meas(1) = true_pos(1) + noise_(rng_);
    return meas;
}
