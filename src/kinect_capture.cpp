// kinect_capture.cpp

#include "kinect_capture.hpp"

#include <libfreenect/libfreenect.h>
#include <libfreenect/libfreenect_sync.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

extern "C" {
// Provided by the vendored libfreenect_sync wrapper (third_party/freenect_sync/),
// which adds this accessor the system libfreenect_sync.so does not export.
freenect_context* freenect_sync_get_ctx(int index);
}

namespace kinect {

namespace {

// libfreenect's isoc streams are chatty: every resync or short packet prints
// a NOTICE/WARNING line ("Invalid magic", "Expected N data bytes", ...). They
// are benign - frames still arrive - but at 30 fps they flood the log. This
// filter prints each distinct message once, then summarises repeats at most
// every 10 s.
void ThrottledLogCallback(freenect_context*, freenect_loglevel level, const char* msg) {
    using Clock = std::chrono::steady_clock;
    static const char* kNames[] = {"FATAL","ERROR","WARNING","NOTICE","INFO","DEBUG","SPEW","FLOOD"};
    static std::string lastMsg;
    static int lastCount = 0;
    static int suppressed = 0;
    static Clock::time_point windowStart = Clock::now();

    const int lvl = (level >= FREENECT_LOG_FATAL && level <= FREENECT_LOG_FLOOD)
                    ? (int)level : (int)FREENECT_LOG_WARNING;
    const char* m = msg ? msg : "";
    if (lastMsg == m) {
        ++suppressed;
    } else {
        if (!lastMsg.empty() && lastCount > 1)
            std::fprintf(stderr, "[libfreenect] (previous message repeated %d more times)\n",
                         lastCount - 1);
        lastMsg = m;
        lastCount = 1;
        suppressed = 0;
        windowStart = Clock::now();
        std::fprintf(stderr, "[libfreenect:%s] %s\n", kNames[lvl], lastMsg.c_str());
    }
    if (suppressed > 0 &&
        std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - windowStart).count() >= 10) {
        std::fprintf(stderr, "[libfreenect] %d more '%s' suppressed in the last 10 s\n",
                     suppressed, lastMsg.c_str());
        suppressed = 0;
        windowStart = Clock::now();
    }
}

} // namespace

KinectCapture::KinectCapture(int deviceIndex)
    : deviceIndex_(deviceIndex) {}

KinectCapture::~KinectCapture() { stop(); }

bool KinectCapture::start() {
    if (running_) return true;
    rgbFrame_.assign(static_cast<size_t>(kRgbWidth) * kRgbHeight * 3, 0);
    irFrame_.assign(static_cast<size_t>(kRgbWidth) * kRgbHeight, 0);
    depthFrame_.assign(kDepthPixels, 0);
    rgbGen_ = irGen_ = depthGen_ = seenRgb_ = seenIr_ = seenDepth_ = 0;
    running_ = true;
    thread_ = std::thread(&KinectCapture::runLoop, this);
    return true;
}

void KinectCapture::stop() {
    if (!running_) return;
    running_ = false;
    if (thread_.joinable()) thread_.join();
}

bool KinectCapture::takeLatestRgb(uint8_t* dstRgb24) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (rgbGen_ == seenRgb_) return false;
    std::memcpy(dstRgb24, rgbFrame_.data(), rgbFrame_.size());
    seenRgb_ = rgbGen_;
    return true;
}

bool KinectCapture::takeLatestIr(uint8_t* dstGray) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (irGen_ == seenIr_) return false;
    std::memcpy(dstGray, irFrame_.data(), irFrame_.size());
    seenIr_ = irGen_;
    return true;
}

bool KinectCapture::takeLatestDepth(uint16_t* dstDepth11) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (depthGen_ == seenDepth_ || depthFrame_.empty()) return false;
    std::memcpy(dstDepth11, depthFrame_.data(), depthFrame_.size() * sizeof(uint16_t));
    seenDepth_ = depthGen_;
    return true;
}

void KinectCapture::setMode(CaptureMode mode) { mode_.store(mode); }

void KinectCapture::setDepthEnabled(bool on) { depthEnabled_.store(on); }

void KinectCapture::setDepthRegistered(bool on) { depthRegistered_.store(on); }

void KinectCapture::setSlamFeed(bool on) { slamFeed_.store(on); }

bool KinectCapture::setTilt(float degrees) {
    // freenect_sync_set_tilt_degs takes whole degrees and clamps to ±31°.
    return freenect_sync_set_tilt_degs((int)std::lround(degrees), deviceIndex_) == 0;
}

bool KinectCapture::getTilt(float* outDegrees) {
    freenect_raw_tilt_state* st = nullptr;
    if (freenect_sync_get_tilt_state(&st, deviceIndex_) != 0 || !st) return false;
    // The encoder reports in 0.5° units (libfreenect: freenect_get_tilt_degs).
    if (outDegrees) *outDegrees = (float)st->tilt_angle / 2.0f;
    return true;
}

bool KinectCapture::getAccel(float& axG, float& ayG, float& azG) {
    freenect_raw_tilt_state* st = nullptr;
    if (freenect_sync_get_tilt_state(&st, deviceIndex_) != 0 || !st) return false;
    // Raw counts -> g (FREENECT_COUNTS_PER_G = 819, KXSD9 datasheet).
    axG = (float)st->accelerometer_x / (float)FREENECT_COUNTS_PER_G;
    ayG = (float)st->accelerometer_y / (float)FREENECT_COUNTS_PER_G;
    azG = (float)st->accelerometer_z / (float)FREENECT_COUNTS_PER_G;
    return true;
}

bool KinectCapture::setLed(Led led) {
    static const freenect_led_options kMap[6] = {
        LED_OFF, LED_GREEN, LED_RED, LED_YELLOW, LED_BLINK_GREEN, LED_BLINK_RED_YELLOW,
    };
    const int i = (int)led;
    if (i < 0 || i > 5) return false;
    return freenect_sync_set_led(kMap[i], deviceIndex_) == 0;
}

bool KinectCapture::takeSlamPair(std::vector<uint8_t>& dstRgb24,
                                 std::vector<uint16_t>& dstDepth11,
                                 int timeoutMs) {
    std::unique_lock<std::mutex> lk(mtx_);
    bool got = slamCv_.wait_for(lk, std::chrono::milliseconds(timeoutMs), [&] {
        return slamGen_ != seenSlam_ || !running_.load();
    });
    if (!got || slamGen_ == seenSlam_) return false;
    dstRgb24 = slamRgb_;
    dstDepth11 = slamDepth_;
    seenSlam_ = slamGen_;
    return true;
}

void KinectCapture::runLoop() {
    // Local staging buffers; owned by this thread, published under mtx_.
    std::vector<uint8_t> rgbBuf(static_cast<size_t>(kRgbWidth) * kRgbHeight * 3);
    std::vector<uint8_t> irBuf(static_cast<size_t>(kRgbWidth) * kRgbHeight);
    std::vector<uint16_t> depthBuf(kDepthPixels);

    int consecutiveErrors = 0;
    bool logInstalled = false;
    uint64_t slamSentRgb = 0, slamSentDepth = 0;  // pairs already published

    while (running_) {
        const CaptureMode m = mode_.load();
        bool gotAnything = false;

        if (m != CaptureMode::IrOnly) {
            void* frame = nullptr;
            uint32_t ts = 0;
            if (freenect_sync_get_video(&frame, &ts, deviceIndex_,
                                        FREENECT_VIDEO_RGB) == 0 && frame) {
                std::memcpy(rgbBuf.data(), frame, rgbBuf.size());
                std::lock_guard<std::mutex> lk(mtx_);
                rgbFrame_ = rgbBuf;
                ++rgbGen_;
                gotAnything = true;
            }
        }

        if (running_ && m != CaptureMode::RgbOnly) {
            void* frame = nullptr;
            uint32_t ts = 0;
            if (freenect_sync_get_video(&frame, &ts, deviceIndex_,
                                        FREENECT_VIDEO_IR_8BIT) == 0 && frame) {
                // libfreenect delivers 640x488 IR frames; crop to 640x480.
                const uint8_t* src = static_cast<const uint8_t*>(frame);
                for (int y = 0; y < kRgbHeight; ++y)
                    std::memcpy(&irBuf[static_cast<size_t>(y) * kRgbWidth],
                                src + static_cast<size_t>(y) * kRgbWidth,
                                kRgbWidth);
                std::lock_guard<std::mutex> lk(mtx_);
                irFrame_ = irBuf;
                ++irGen_;
                gotAnything = true;
            }
        }

        // Depth: separate USB isoc stream (flag 0x70), independent of the
        // video stream - can run at the same time as RGB at full rate.
        // Payload is either raw 11-bit codes or RGB-registered millimeters,
        // depending on depthRegistered_ (the scanner needs the latter).
        if (running_ && depthEnabled_.load()) {
            void* frame = nullptr;
            uint32_t ts = 0;
            const freenect_depth_format fmt =
                depthRegistered_.load() ? FREENECT_DEPTH_REGISTERED
                                        : FREENECT_DEPTH_11BIT;
            if (freenect_sync_get_depth(&frame, &ts, deviceIndex_, fmt) == 0 && frame) {
                std::memcpy(depthBuf.data(), frame, depthBuf.size() * sizeof(uint16_t));
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    depthFrame_ = depthBuf;
                    ++depthGen_;
                }
                gotAnything = true;
            }
        }

        // SLAM mailbox: publish an RGB+depth pair whenever both streams have
        // produced a new frame since the last publication.
        if (running_ && slamFeed_.load()) {
            uint64_t rg, dg;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                rg = rgbGen_; dg = depthGen_;
            }
            if (rg != slamSentRgb && dg != slamSentDepth) {
                std::lock_guard<std::mutex> lk(mtx_);
                if (!rgbFrame_.empty() && !depthFrame_.empty()) {
                    slamRgb_ = rgbFrame_;
                    slamDepth_ = depthFrame_;
                    ++slamGen_;
                    slamSentRgb = rg; slamSentDepth = dg;
                    slamCv_.notify_one();
                }
            }
        }

        if (!gotAnything) {
            // Device missing, unplugged, or busy: back off and keep retrying
            // so the app recovers automatically when the Kinect reappears.
            if (++consecutiveErrors % 8 == 1) {
                std::fprintf(stderr,
                    "[kinect] no frames (device %d) - is it connected? "
                    "retrying...\n", deviceIndex_);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        } else {
            consecutiveErrors = 0;
            if (!logInstalled) {
                logInstalled = true;
                // The sync wrapper creates its context lazily; once a frame has
                // arrived it exists, so hook the throttled logger in here.
                if (freenect_context* c = freenect_sync_get_ctx(deviceIndex_)) {
                    freenect_set_log_callback(c, &ThrottledLogCallback);
                    freenect_set_log_level(c, FREENECT_LOG_WARNING);
                }
            }
        }
    }

    slamCv_.notify_all();  // unblock any waiting SLAM consumer
    freenect_sync_stop();
}

} // namespace kinect
