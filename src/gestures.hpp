// gestures.hpp
//
// Depth-based person tracking for the Kinect v1.
//
// libfreenect has no ML skeleton API (that lives in OpenNI/NITE / Kinect v2),
// so this module derives a crude skeleton from motion: background subtraction
// on a depth image -> connected components -> body blob -> head/hand joint
// estimates -> simple gesture recognition (wave, push, hand raise).
//
// The depth image is expected in millimetres, w*h floats, -1 = invalid/no return.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace kinect {

class GestureTracker {
public:
    struct Joints {
        bool valid = false;      // body detected this frame
        bool haveHands = false;  // at least one hand localised
        float headX = 0, headY = 0;          // pixels in the depth frame
        float torsoX = 0, torsoY = 0;
        float handLX = 0, handLY = 0, handRX = 0, handRY = 0;
        float handDepthL = 0, handDepthR = 0;  // nearest depth of hand blobs (mm)
        // Confidence 0..1 from blob size (kinect-skeleton style: joints carry
        // a confidence; tiny/noisy blobs are not trusted hands).
        float handConfL = 0, handConfR = 0;
    };

    enum Gesture { GESTURE_NONE = 0, GESTURE_WAVE, GESTURE_PUSH, GESTURE_HAND_RAISE };
    static const char* gestureName(Gesture g);

    // Discards the learned background; the next processed frame re-captures it.
    void resetBackground();

    // Processes one depth frame.
    void process(const float* depthMm, int w, int h);

    const Joints& joints() const { return joints_; }
    Gesture gesture() const { return gesture_; }

    // Diagnostics: blob count / top-blob boxes from the last process() call.
    // Filled only when kDebugGestures is defined at compile time.
    std::string debugInfo;

private:
    struct Blob {
        int n = 0;
        float sx = 0, sy = 0, cx = 0, cy = 0;
        float minDepth = 1e9f;
        int x0 = 1 << 30, y0 = 1 << 30, x1 = 0, y1 = 0;
        std::vector<int> pix;  // half-res packed indices (capped)
    };

    std::vector<float> bg_;
    bool bgValid_ = false;
    std::vector<uint8_t> mask_, visited_;
    Joints joints_;
    Gesture gesture_ = GESTURE_NONE;
    int64_t gestureHoldUntil_ = 0;
    int64_t raiseSince_ = -1;
    std::vector<std::pair<int64_t, float>> handHist_;   // (ms, x) wave tracker
    std::vector<std::pair<int64_t, float>> depthHist_;  // (ms, depth mm) push tracker
};

} // namespace kinect
