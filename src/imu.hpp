// imu.hpp
//
// Accelerometer-based motion tracking for the Xbox 360 Kinect (v1).
//
// The v1 sensor has a 3-axis accelerometer (Kionix KXSD9, 819 counts/g) but
// no gyroscope or magnetometer. That is still enough to know how the device
// ROTATED between frames: the accelerometer reads the gravity vector in
// camera coordinates, and the rotation carrying the previous gravity reading
// to the current one is exactly the device's orientation change (up to the
// invisible yaw about the optical axis, which ICP recovers).
//
// The approach is convention-free: rotations are expressed as axis-angle
// rotations between consecutive gravity readings (Rodrigues formula), so no
// sensor-axis calibration or mounting assumption is needed. Only roll/pitch
// of the device are observed; the scanner uses this as an ICP initial guess,
// so small sign/order mistakes are refined away by ICP anyway.
//
// Usage: feed every accelerometer sample with update(); when a depth frame is
// about to be fused, take the accumulated rotation with relativeRotation().

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace kinect {

class MotionTracker {
public:
    // Feed one accelerometer sample in g. Samples whose magnitude is outside
    // 0.4..2.5 g (spikes, free-fall, shaking) are rejected; the gravity
    // estimate is an exponential moving average of the accepted samples.
    void update(float axG, float ayG, float azG) {
        accel_[0] = axG; accel_[1] = ayG; accel_[2] = azG;
        const float mag = std::sqrt(axG * axG + ayG * ayG + azG * azG);
        if (mag < 0.4f || mag > 2.5f) return;
        float g[3] = { axG / mag, ayG / mag, azG / mag };
        if (!has_) {
            g0_ = g[0]; g1_ = g[1]; g2_ = g[2];          // gravity at rest
            g_[0] = g[0]; g_[1] = g[1]; g_[2] = g[2];
            has_ = true;
            lastStepDeg_ = 0.0f;
            velDegS_ = 0.0f;
            return;
        }
        // EMA toward the new reading, then re-normalise.
        const float a = 0.25f;
        float nx = g_[0] + a * (g[0] - g_[0]);
        float ny = g_[1] + a * (g[1] - g_[1]);
        float nz = g_[2] + a * (g[2] - g_[2]);
        const float nm = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nm < 1e-6f) return;
        nx /= nm; ny /= nm; nz /= nm;

        // Rotation taking g_ (previous) to (nx,ny,nz) (current): axis =
        // g_prev x g_new, angle = acos(dot). Rodrigues -> row-major 3x3.
        const float cx = g_[1] * nz - g_[2] * ny;
        const float cy = g_[2] * nx - g_[0] * nz;
        const float cz = g_[0] * ny - g_[1] * nx;
        float dot = g_[0] * nx + g_[1] * ny + g_[2] * nz;
        dot = std::max(-1.0f, std::min(1.0f, dot));
        const float ang = std::acos(dot);                 // radians
        const float cm = std::sqrt(cx * cx + cy * cy + cz * cz);
        double R[9];
        if (cm < 1e-6f || ang < 1e-5f) {
            std::memcpy(R, kIdent, sizeof(R));           // no measurable turn
        } else {
            const float ux = cx / cm, uy = cy / cm, uz = cz / cm;
            const float s = std::sin(ang), c = std::cos(ang), t = 1.0f - c;
            R[0] = c + ux * ux * t;       R[1] = ux * uy * t - uz * s;  R[2] = ux * uz * t + uy * s;
            R[3] = uy * ux * t + uz * s;  R[4] = c + uy * uy * t;       R[5] = uy * uz * t - ux * s;
            R[6] = uz * ux * t - uy * s;  R[7] = uz * uy * t + ux * s;  R[8] = c + uz * uz * t;
        }
        // Smoothed angular-rate estimate for the UI (deg/s).
        const float stepDeg = ang * 57.29578f;
        lastStepDeg_ = stepDeg;
        velDegS_ = 0.7f * velDegS_ + 0.3f * stepDeg * 12.5f;  // ~12.5 Hz polling

        g_[0] = nx; g_[1] = ny; g_[2] = nz;
        // Compose into the accumulator: A_new = R * A (R acts on the world
        // frame produced by the earlier rotations).
        double A[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                A[i * 3 + j] = R[i * 3] * accum_[j] + R[i * 3 + 1] * accum_[3 + j] +
                               R[i * 3 + 2] * accum_[6 + j];
        std::memcpy(accum_, A, sizeof(accum_));
        hasPending_ = true;
    }

    bool hasData() const { return has_; }

    // Rotation (row-major 3x3) that maps the gravity direction at the previous
    // call to the current one, i.e. how the device turned since then. Successive
    // calls compose (each sample's rotation is accumulated until consumed).
    // Returns false when there is no new sample to report.
    bool relativeRotation(double R[9]) {
        if (!hasPending_) return false;
        std::memcpy(R, accum_, sizeof(accum_));
        std::memcpy(accum_, kIdent, sizeof(accum_));
        hasPending_ = false;
        return true;
    }

    // Drop any accumulated rotation (e.g. when a scan starts/resumes).
    void discardPending() {
        std::memcpy(accum_, kIdent, sizeof(accum_));
        hasPending_ = false;
    }

    // Tilt (degrees) of the current orientation away from the orientation at
    // the first sample - "how far the device has been moved from rest".
    float tiltFromRestDeg() const {
        if (!has_) return 0.0f;
        float dot = g0_ * g_[0] + g1_ * g_[1] + g2_ * g_[2];
        dot = std::max(-1.0f, std::min(1.0f, dot));
        return std::acos(dot) * 57.29578f;
    }

    float motionDegS() const { return velDegS_; }      // smoothed rate, deg/s
    float lastStepDeg() const { return lastStepDeg_; } // per-sample turn, deg
    float accelX() const { return accel_[0]; }
    float accelY() const { return accel_[1]; }
    float accelZ() const { return accel_[2]; }

    void reset() {
        has_ = false;
        velDegS_ = 0.0f;
        lastStepDeg_ = 0.0f;
        discardPending();
    }

private:
    static constexpr double kIdent[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

    bool has_ = false;
    float g_[3]  = {0.0f, 1.0f, 0.0f};   // smoothed gravity, camera frame
    float g0_ = 0.0f, g1_ = 1.0f, g2_ = 0.0f;  // gravity at first sample
    float accel_[3] = {0.0f, 0.0f, 0.0f};      // last raw sample (g)
    double accum_[9]  = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // composed rotation
    bool hasPending_ = false;
    // (accum_ holds the composed rotation between update() calls)
    float lastStepDeg_ = 0.0f;
    float velDegS_ = 0.0f;
};

} // namespace kinect
