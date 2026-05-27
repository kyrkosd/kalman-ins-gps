#pragma once
#include <optional>
#include <random>
#include "types.hpp"

// Simulates an IMU (accelerometer) with Gaussian noise and a slowly drifting bias.
// Each call to measure() advances the bias by a small random walk.
class IMUSimulator {
public:
    // sigma_accel:      white noise on each axis (m/s^2, 1-sigma)
    // sigma_bias_drift: how fast bias random-walks per second (m/s^2/sqrt(s))
    IMUSimulator(double sigma_accel, double sigma_bias_drift, unsigned seed = 42);

    // Returns noisy accelerometer reading; advances bias by dt
    ControlVec measure(const ControlVec& true_accel, double dt);

    ControlVec bias() const { return bias_; }

private:
    std::mt19937                     rng_;
    std::normal_distribution<double> accel_noise_;   // sigma = sigma_accel
    std::normal_distribution<double> bias_noise_;    // sigma = 1 (scaled by sigma_bias_drift*sqrt(dt))
    ControlVec                       bias_;
    double                           sigma_bias_drift_;
};

// Simulates a GPS receiver with Gaussian position noise.
// When unavailable (GPS denial), measure() returns std::nullopt.
class GPSSimulator {
public:
    // sigma_gps: position noise on each axis (metres, 1-sigma)
    explicit GPSSimulator(double sigma_gps, unsigned seed = 123);

    // Pass available=false to simulate a GPS outage
    std::optional<MeasVec> measure(const MeasVec& true_pos, bool available = true);

private:
    std::mt19937                     rng_;
    std::normal_distribution<double> noise_;  // sigma = sigma_gps
};
