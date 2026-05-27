#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "kalman/kalman_filter.hpp"
#include "kalman/sensor_models.hpp"

// ---- Minimal test harness ------------------------------------------------

static int s_passed = 0;
static int s_failed = 0;

static void check(bool condition, const char* name) {
    if (condition) {
        std::printf("  PASS  %s\n", name);
        ++s_passed;
    } else {
        std::printf("  FAIL  %s\n", name);
        ++s_failed;
    }
}

// Construct a filter with large initial uncertainty, sitting at the origin.
static KalmanFilter make_filter(double sigma_gps = 3.0, double q = 0.1) {
    StateVec x0 = StateVec::Zero();
    StateMat P0 = StateMat::Identity() * 100.0;
    return KalmanFilter(x0, P0, sigma_gps, q);
}

// ---- Tests ---------------------------------------------------------------

// After a predict step with zero acceleration and zero initial velocity,
// the position estimate must not move.
static void test_predict_zero_accel() {
    auto kf = make_filter();
    ControlVec a = ControlVec::Zero();
    kf.predict(a, 0.1);
    const StateVec x = kf.state();
    check(std::abs(x(0)) < 1e-12 && std::abs(x(1)) < 1e-12,
          "predict: zero accel leaves position unchanged");
}

// Starting from rest with ax=1 m/s^2 for dt=0.1 s should move the velocity
// by dt*ax and position by 0.5*dt^2*ax (kinematic identity).
static void test_predict_kinematics() {
    auto kf = make_filter();
    ControlVec a;
    a << 1.0, 0.0;
    const double dt = 0.1;
    kf.predict(a, dt);
    const StateVec x = kf.state();

    const double expected_vx = 1.0 * dt;               // dt * ax
    const double expected_px = 0.5 * 1.0 * dt * dt;    // 0.5 * ax * dt^2

    check(std::abs(x(2) - expected_vx) < 1e-10,
          "predict: velocity integrates acceleration correctly");
    check(std::abs(x(0) - expected_px) < 1e-10,
          "predict: position integrates velocity correctly");
}

// After a GPS update at the true position the filter uncertainty must shrink.
static void test_update_reduces_uncertainty() {
    auto kf = make_filter();
    const double pre_std = std::sqrt(kf.covariance()(0, 0));

    ControlVec a = ControlVec::Zero();
    kf.predict(a, 0.1);

    MeasVec z;
    z << 0.0, 0.0;      // GPS says origin — consistent with true state
    kf.update(z);

    const double post_std = std::sqrt(kf.covariance()(0, 0));
    check(post_std < pre_std,
          "update: position uncertainty decreases after GPS fix");
}

// A GPS fix at the true position should pull the state toward the measurement.
static void test_update_pulls_toward_measurement() {
    StateVec x0;
    x0 << 10.0, 5.0, 0.0, 0.0;   // filter thinks it is at (10, 5)
    StateMat P0 = StateMat::Identity() * 1.0;
    KalmanFilter kf(x0, P0, 3.0, 0.1);

    MeasVec z;
    z << 0.0, 0.0;   // GPS says origin
    kf.update(z);

    const StateVec x = kf.state();
    // Estimate must have moved toward the measurement
    check(std::abs(x(0)) < 10.0 && std::abs(x(1)) < 5.0,
          "update: state moves toward GPS measurement");
}

// The covariance matrix must remain symmetric after many predict-update cycles.
static void test_covariance_stays_symmetric() {
    auto kf = make_filter();
    GPSSimulator gps(3.0, /*seed=*/999);

    for (int i = 0; i < 200; ++i) {
        ControlVec a;
        a << 0.1, -0.05;
        kf.predict(a, 0.1);

        MeasVec true_pos;
        true_pos << 0.0, 0.0;
        auto meas = gps.measure(true_pos, /*available=*/true);
        kf.update(*meas);
    }

    const StateMat P = kf.covariance();
    double max_asymmetry = 0.0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            max_asymmetry = std::max(max_asymmetry, std::abs(P(r, c) - P(c, r)));

    check(max_asymmetry < 1e-10,
          "covariance: P remains symmetric after 200 predict-update cycles");
}

// Diagonal entries of P must stay positive (positive-definiteness check).
static void test_covariance_positive_diagonal() {
    auto kf = make_filter();
    GPSSimulator gps(3.0, /*seed=*/7);

    for (int i = 0; i < 100; ++i) {
        ControlVec a = ControlVec::Zero();
        kf.predict(a, 0.1);
        MeasVec tp = MeasVec::Zero();
        kf.update(*gps.measure(tp));
    }

    const StateMat P = kf.covariance();
    bool all_positive = P(0,0) > 0 && P(1,1) > 0 && P(2,2) > 0 && P(3,3) > 0;
    check(all_positive,
          "covariance: diagonal entries remain positive (positive-definiteness)");
}

// A clearly wrong measurement (100 m offset) must produce a large NIS and be
// flagged as suspicious by isSuspicious().
static void test_nis_flags_bad_measurement() {
    auto kf = make_filter();
    ControlVec a = ControlVec::Zero();
    kf.predict(a, 0.1);

    MeasVec bad;
    bad << 100.0, 100.0;   // 100 m away from predicted state (origin)
    kf.update(bad);

    check(kf.isSuspicious(),
          "NIS: outlier measurement (100 m offset) triggers suspicious flag");
}

// A GPS measurement at the true predicted position must yield a low NIS
// and NOT be flagged as suspicious.
static void test_nis_accepts_good_measurement() {
    auto kf = make_filter();
    ControlVec a = ControlVec::Zero();
    kf.predict(a, 0.1);

    MeasVec good;
    good << 0.0, 0.0;   // consistent with the predicted state
    kf.update(good);

    check(!kf.isSuspicious(),
          "NIS: consistent measurement is not flagged as suspicious");
}

// ---- Main ----------------------------------------------------------------

int main() {
    std::printf("Running Kalman filter unit tests\n");
    std::printf("=================================\n");

    test_predict_zero_accel();
    test_predict_kinematics();
    test_update_reduces_uncertainty();
    test_update_pulls_toward_measurement();
    test_covariance_stays_symmetric();
    test_covariance_positive_diagonal();
    test_nis_flags_bad_measurement();
    test_nis_accepts_good_measurement();

    std::printf("---------------------------------\n");
    std::printf("Result: %d / %d passed\n", s_passed, s_passed + s_failed);

    return (s_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
