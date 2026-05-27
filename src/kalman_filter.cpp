#include "kalman/kalman_filter.hpp"
#include <algorithm>

KalmanFilter::KalmanFilter(const StateVec& x0, const StateMat& P0,
                           double sigma_gps, double q)
    : x_(x0), P_(P0), q_(q)
{
    R_ = MeasMat::Zero();
    R_(0, 0) = sigma_gps * sigma_gps;
    R_(1, 1) = sigma_gps * sigma_gps;
}

void KalmanFilter::predict(const ControlVec& accel, double dt) {
    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;
    const double dt4 = dt3 * dt;
    const double dt5 = dt4 * dt;

    // Discrete state transition matrix F
    StateMat F = StateMat::Identity();
    F(0, 2) = dt;
    F(1, 3) = dt;

    // Control input matrix B (maps [ax, ay] -> state increment)
    ControlMat B;
    B << 0.5 * dt2, 0.0,
         0.0,       0.5 * dt2,
         dt,        0.0,
         0.0,       dt;

    // Process noise Q from continuous white-noise-on-acceleration model
    StateMat Q;
    Q << dt5 / 20.0, 0.0,        dt4 / 8.0, 0.0,
         0.0,        dt5 / 20.0, 0.0,        dt4 / 8.0,
         dt4 / 8.0,  0.0,        dt3 / 3.0, 0.0,
         0.0,        dt4 / 8.0,  0.0,        dt3 / 3.0;
    Q *= q_;

    x_ = F * x_ + B * accel;
    P_ = F * P_ * F.transpose() + Q;
}

void KalmanFilter::update(const MeasVec& z) {
    // H maps state [px, py, vx, vy] -> measurement [px, py]
    MeasStateMap H = MeasStateMap::Zero();
    H(0, 0) = 1.0;
    H(1, 1) = 1.0;

    const MeasVec y  = z - H * x_;                              // innovation
    const MeasMat S  = H * P_ * H.transpose() + R_;             // innovation covariance
    const MeasMat S_inv = S.inverse();

    // Normalised Innovation Squared: y^T S^{-1} y ~ chi2(2) under correct operation
    nis_ = (y.transpose() * S_inv * y).value();

    const Eigen::Matrix<double, 4, 2> K = P_ * H.transpose() * S_inv; // Kalman gain

    x_ = x_ + K * y;

    // Joseph form: numerically stable covariance update
    // P = (I - KH) P (I - KH)^T + K R K^T
    const StateMat A = StateMat::Identity() - K * H;
    P_ = A * P_ * A.transpose() + K * R_ * K.transpose();
}

void KalmanFilter::admitPositionUncertainty(double sigma_pos_m) {
    const double var = sigma_pos_m * sigma_pos_m;
    P_(0, 0) = std::max(P_(0, 0), var);
    P_(1, 1) = std::max(P_(1, 1), var);
}

bool KalmanFilter::tryUpdate(const MeasVec& z, double threshold) {
    MeasStateMap H = MeasStateMap::Zero();
    H(0, 0) = 1.0;
    H(1, 1) = 1.0;

    const MeasVec y   = z - H * x_;
    const MeasMat S   = H * P_ * H.transpose() + R_;
    nis_ = (y.transpose() * S.inverse() * y).value();

    if (nis_ > threshold) return false;  // reject — do not touch x_ or P_

    update(z);   // NIS is recomputed inside but S is tiny; acceptable overhead
    return true;
}
