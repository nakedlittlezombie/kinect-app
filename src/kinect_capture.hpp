// kinect_capture.hpp
//
// Capture layer for the Xbox 360 Kinect (v1) via libfreenect's synchronous API.
//
// Hardware note: the Kinect v1 RGB and IR cameras share a single video
// stream/sensor. libfreenect can only be in one video mode at a time, so the
// capture thread below ALTERNATES between the two modes: it grabs one RGB
// frame, then one IR frame, and so on. Each panel therefore updates at
// roughly half the device frame rate (~10-15 fps each), but both feeds stay
// live simultaneously.
//
// Frame geometry (libfreenect, FREENECT_RESOLUTION_MEDIUM):
//   RGB: 640x480, 24-bit packed (libfreenect demosaics the Bayer sensor data)
//   IR:  640x488, 8-bit  (the extra 8 rows are padding; we crop to 480)
//
// This class is deliberately small and self-contained so that more features
// (depth stream, tilt motor, LED, ...) can be layered on later - see README.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace kinect {

constexpr int kRgbWidth  = 640;
constexpr int kRgbHeight = 480;
constexpr int kIrRawHeight = 488;  // libfreenect delivers 640x488 IR frames
constexpr int kDepthWidth  = 640;
constexpr int kDepthHeight = 480;
constexpr int kDepthPixels = kDepthWidth * kDepthHeight;

enum class CaptureMode { Both, RgbOnly, IrOnly };

inline const char* modeName(CaptureMode m) {
    switch (m) {
        case CaptureMode::Both:    return "RGB + IR";
        case CaptureMode::RgbOnly: return "RGB only";
        case CaptureMode::IrOnly:  return "IR only";
    }
    return "?";
}

class KinectCapture {
public:
    explicit KinectCapture(int deviceIndex = 0);
    ~KinectCapture();

    KinectCapture(const KinectCapture&) = delete;
    KinectCapture& operator=(const KinectCapture&) = delete;

    // Starts the capture thread. Returns false if the thread could not start.
    bool start();

    // Signals the capture thread to stop and waits for it to finish
    // (releases the libfreenect device).
    void stop();

    // Copies the most recent frame into dst.
    //   dstRgb24:    kRgbWidth * kRgbHeight * 3 bytes, packed R,G,B
    //   dstGray:     kRgbWidth * kRgbHeight bytes
    //   dstDepth11:  kDepthWidth * kDepthHeight uint16 values, raw 11-bit
    //                depth codes (0..2047, 0 = invalid/no return)
    // Returns true only when a NEW frame arrived since the last call, so the
    // caller can skip redundant texture uploads.
    bool takeLatestRgb(uint8_t* dstRgb24);
    bool takeLatestIr(uint8_t* dstGray);
    bool takeLatestDepth(uint16_t* dstDepth11);

    void     setMode(CaptureMode mode);
    CaptureMode mode() const { return mode_.load(); }

    // Depth runs on its own USB isoc stream, independent of the video stream,
    // so it can be enabled/disabled at runtime (and streams simultaneously
    // with RGB). Requires nothing else to change.
    void setDepthEnabled(bool on);
    bool depthEnabled() const { return depthEnabled_.load(); }

    // Switches the depth payload format at runtime:
    //   false (default): FREENECT_DEPTH_11BIT - raw 11-bit codes (0..2047)
    //   true:            FREENECT_DEPTH_REGISTERED - depth aligned to the RGB
    //                    camera, values in MILLIMETERS (used by the scanner)
    // The change takes effect on the next depth frame (the device stream is
    // restarted internally by libfreenect).
    void setDepthRegistered(bool on);
    bool depthRegistered() const { return depthRegistered_.load(); }

    // ---- Tilt motor + status LED ------------------------------------------
    // Angles are in degrees; the device clamps to its safe range (±31°).
    // getTilt() reads the tilt encoder (0.5° units) and converts to degrees.
    // All three return false when the command could not be sent (e.g. no
    // device attached). Safe to call from the UI thread while the capture
    // thread is streaming.
    bool setTilt(float degrees);
    bool getTilt(float* outDegrees);

    // ---- Accelerometer -----------------------------------------------------
    // The v1 Kinect has a 3-axis accelerometer (Kionix KXSD9). getAccel()
    // returns the gravity vector in the camera frame, in g. libfreenect
    // delivers it alongside the tilt encoder via the same control message.
    bool getAccel(float& axG, float& ayG, float& azG);

    enum class Led { Off, Green, Red, Yellow, BlinkGreen, BlinkRedYellow };
    bool setLed(Led led);

    // ---- SLAM feed (used by the optional RTAB-Map bridge) ----------------
    // When enabled, the capture thread publishes timestamp-aligned RGB+depth
    // pairs into a mailbox. takeSlamPair() blocks until the next pair is
    // available (or times out), so the SLAM consumer gets synchronized data
    // without touching libfreenect itself.
    void setSlamFeed(bool on);
    bool slamFeed() const { return slamFeed_.load(); }
    bool takeSlamPair(std::vector<uint8_t>& dstRgb24,
                      std::vector<uint16_t>& dstDepth11,
                      int timeoutMs = 2000);

private:
    void runLoop();

    int  deviceIndex_;
    std::atomic<bool> running_{false};
    std::thread thread_;
    std::atomic<CaptureMode> mode_{CaptureMode::Both};

    std::atomic<bool> depthEnabled_{false};
    std::atomic<bool> depthRegistered_{false};

    std::mutex mtx_;
    std::condition_variable slamCv_;
    std::vector<uint8_t> rgbFrame_;  // last RGB frame  (filled in start())
    std::vector<uint8_t> irFrame_;   // last IR frame, cropped to 640x480
    std::vector<uint16_t> depthFrame_; // last depth frame (11-bit codes)
    uint64_t rgbGen_ = 0;            // increments each time rgbFrame_ updates
    uint64_t irGen_  = 0;
    uint64_t depthGen_ = 0;
    uint64_t seenRgb_ = 0;           // last generation consumed by takeLatest*
    uint64_t seenIr_  = 0;
    uint64_t seenDepth_ = 0;

    // SLAM mailbox (published under mtx_, signaled via slamCv_)
    std::atomic<bool> slamFeed_{false};
    std::vector<uint8_t> slamRgb_;     // last published pair: RGB
    std::vector<uint16_t> slamDepth_;  // last published pair: depth
    uint64_t slamGen_ = 0;
    uint64_t seenSlam_ = 0;
};

} // namespace kinect
