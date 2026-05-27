#include <iostream>
#include <fstream>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#include "kalman/kalman_filter.hpp"
#include "kalman/sensor_models.hpp"

static constexpr double PI = 3.14159265358979323846;

struct TrueState {
    double px, py, vx, vy, ax, ay;
};

// Analytical circular trajectory at time t.
// All derivatives are exact — no Euler error in the ground truth.
static TrueState circle_truth(double t, double radius, double omega) {
    const double s = std::sin(omega * t);
    const double c = std::cos(omega * t);
    const double ow = omega;
    return {
         radius * c,              // px
         radius * s,              // py
        -radius * ow * s,         // vx
         radius * ow * c,         // vy
        -radius * ow * ow * c,    // ax  (centripetal)
        -radius * ow * ow * s     // ay
    };
}

int main() try {
    // ---- Simulation parameters ----
    const double dt           = 0.1;    // 10 Hz IMU
    const double total_time   = 60.0;   // seconds
    const int    n_steps      = static_cast<int>(total_time / dt);
    const int    gps_interval = 10;     // GPS fires every 10 IMU steps = 1 Hz
    const double outage_start = 20.0;   // GPS denied from this time …
    const double outage_end   = 40.0;   // … until this time

    // ---- Trajectory ----
    const double radius = 200.0;              // metres
    const double omega  = 2.0 * PI / 30.0;   // one lap per 30 s

    // ---- Noise parameters ----
    const double sigma_gps        = 3.0;    // m
    const double sigma_accel      = 0.05;   // m/s^2
    const double sigma_bias_drift = 0.005;  // m/s^2 / sqrt(s)
    const double q                = 0.1;    // process noise spectral density

    // ---- Filter initialisation (start on the true state) ----
    const TrueState t0 = circle_truth(0.0, radius, omega);
    StateVec x0;
    x0 << t0.px, t0.py, t0.vx, t0.vy;

    StateMat P0 = StateMat::Zero();
    P0(0,0) = 1.0;   // 1 m position std
    P0(1,1) = 1.0;
    P0(2,2) = 0.1;   // 0.32 m/s velocity std
    P0(3,3) = 0.1;

    KalmanFilter kf(x0, P0, sigma_gps, q);
    IMUSimulator imu(sigma_accel, sigma_bias_drift);
    GPSSimulator gps(sigma_gps);

    // ---- CSV ----
    // Try results/ first; fall back to %TEMP% (e.g. when CFA blocks OneDrive writes)
    auto open_csv = [](const std::string& path) {
        return std::ofstream(path);
    };
    std::string csv_path = "results/sim_output.csv";
    std::ofstream csv = open_csv(csv_path);
    if (!csv.is_open()) {
        const char* tmp = std::getenv("TEMP");
        csv_path = tmp ? (std::string(tmp) + "\\sim_output.csv")
                       : "sim_output.csv";
        csv = open_csv(csv_path);
    }
    if (!csv.is_open()) {
        throw std::runtime_error("Could not open output CSV in results/ or TEMP.");
    }
    std::cout << "Output: " << csv_path << "\n";
    csv << std::fixed << std::setprecision(6);
    csv << "t,"
           "true_px,true_py,true_vx,true_vy,"
           "est_px,est_py,est_vx,est_vy,"
           "std_px,std_py,"
           "gps_available,gps_meas_px,gps_meas_py,nis,spoofed\n";

    // ---- Console header ----
    std::cout << std::fixed;
    std::cout << "Simulation: " << total_time << " s  dt=" << dt << " s  "
              << "GPS outage: [" << outage_start << ", " << outage_end << "] s\n\n";
    std::cout << "     t  |  pos_err (m)  |  std_px (m)  | GPS    |  NIS\n";
    std::cout << "--------+---------------+--------------+--------+-------\n";

    // ---- Main loop ----
    bool needs_reacq = false;  // set during outage, cleared on first GPS epoch after
    for (int i = 1; i <= n_steps; ++i) {
        const double t = i * dt;

        // Ground truth at this timestep
        const TrueState truth = circle_truth(t, radius, omega);
        ControlVec true_accel;
        true_accel << truth.ax, truth.ay;

        // Predict with noisy IMU
        const ControlVec imu_meas = imu.measure(true_accel, dt);
        kf.predict(imu_meas, dt);

        // GPS: 1 Hz cadence, disabled during outage window
        const bool gps_epoch  = (i % gps_interval == 0);
        const bool gps_denied = (t >= outage_start && t <= outage_end);
        const bool gps_on     = gps_epoch && !gps_denied;

        MeasVec true_pos;
        true_pos << truth.px, truth.py;
        auto gps_meas = gps.measure(true_pos, gps_on);

        // Inject a spoofed GPS fix at t=50s: 100 m offset in both axes
        const bool spoofed = (gps_on && std::abs(t - 50.0) < dt * 0.5);
        if (spoofed && gps_meas) {
            (*gps_meas)(0) += 100.0;
            (*gps_meas)(1) += 100.0;
        }

        // Track whether we need a reacquisition correction on the next GPS epoch
        if (gps_denied) needs_reacq = true;

        // GPS reacquisition: P underestimates true drift after a long outage.
        // Inflate position uncertainty on the first GPS epoch back so chi-squared
        // accepts the honest fix and the Kalman gain aggressively corrects position.
        if (needs_reacq && !gps_denied && gps_epoch) {
            kf.admitPositionUncertainty(30.0);
            needs_reacq = false;
        }

        // tryUpdate computes NIS first; rejects and returns false if suspicious
        bool update_accepted = false;
        if (gps_meas) {
            update_accepted = kf.tryUpdate(*gps_meas);
        }

        // Extract estimates
        const StateVec est  = kf.state();
        const StateMat cov  = kf.covariance();
        const double std_px = std::sqrt(std::max(cov(0,0), 0.0));
        const double std_py = std::sqrt(std::max(cov(1,1), 0.0));

        // Log row
        const double nis = gps_meas ? kf.lastNIS() : 0.0;
        csv << t << ","
            << truth.px << "," << truth.py << ","
            << truth.vx << "," << truth.vy << ","
            << est(0)   << "," << est(1)   << ","
            << est(2)   << "," << est(3)   << ","
            << std_px   << "," << std_py   << ","
            << (update_accepted ? 1 : 0) << ",";

        if (gps_meas) {
            csv << (*gps_meas)(0) << "," << (*gps_meas)(1);
        } else {
            csv << "nan,nan";
        }
        csv << "," << nis << "," << (spoofed ? 1 : 0) << "\n";

        // Console: print at GPS cadence
        if (gps_epoch) {
            const double pos_err = std::hypot(est(0) - truth.px, est(1) - truth.py);
            std::string gps_tag = gps_denied    ? "DENIED"
                                : !update_accepted ? "REJECT"
                                :                    "ok    ";
            std::cout << std::setw(6) << std::setprecision(1) << t << " s"
                      << "  |  " << std::setw(9) << std::setprecision(3) << pos_err
                      << "     |  " << std::setw(8) << std::setprecision(3) << std_px
                      << "     | " << gps_tag
                      << "  |  " << std::setprecision(2) << nis << "\n";
        }
    }

    csv.close();
    std::cout << "\nWrote " << csv_path << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "\nFATAL: " << e.what() << "\n";
    return 1;
}
