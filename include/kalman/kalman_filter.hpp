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

    // Correct state using a GPS position measurement (always accepts)
    void update(const MeasVec& gps_meas);

    // Like update(), but first computes NIS and rejects the measurement if
    // NIS > threshold (default: chi2(2 dof, p=0.999) = 13.816).
    // Returns true if the measurement was accepted, false if rejected as suspicious.
    bool tryUpdate(const MeasVec& gps_meas,
                   double threshold = chi2_threshold_99_9);

    // chi2(2 dof, p=0.999): reject GPS measurements above this NIS threshold
    static constexpr double chi2_threshold_99_9 = 13.816;

    // Inflate the position diagonal of P to at least sigma_pos_m^2.
    // Call this when GPS returns after a long outage so the filter's uncertainty
    // reflects the true accumulated drift rather than the optimistic propagated P.
    void admitPositionUncertainty(double sigma_pos_m);

    StateVec state()      const { return x_; }
    StateMat covariance() const { return P_; }

    // Normalised Innovation Squared from the most recent update().
    // Follows chi-squared(2) under correct operation.
    double lastNIS()                               const { return nis_; }
    bool   isSuspicious(double threshold = 13.816) const { return nis_ > threshold; }

private:
    StateVec x_;      // state estimate [px, py, vx, vy]
    StateMat P_;      // state covariance
    MeasMat  R_;      // measurement noise covariance (constant)
    double   q_;      // process noise spectral density
    double   nis_{0.0}; // Normalised Innovation Squared (last update)
};
