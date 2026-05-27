#pragma once
#include "types.hpp"

class KalmanFilter {
public:
    // x0: initial state, P0: initial covariance
    // sigma_gps: GPS position noise (metres, 1-sigma)
    // q: process noise spectral density (m^2/s^5)
    KalmanFilter(const StateVec& x0, const StateMat& P0,
                 double sigma_gps, double q);

    // Propagate state and covariance forward by dt using IMU acceleration
    void predict(const ControlVec& accel, double dt);

    // Correct state using a GPS position measurement
    void update(const MeasVec& gps_meas);

    StateVec state()      const { return x_; }
    StateMat covariance() const { return P_; }

private:
    StateVec x_;  // state estimate [px, py, vx, vy]
    StateMat P_;  // state covariance
    MeasMat  R_;  // measurement noise covariance (constant)
    double   q_;  // process noise spectral density
};
