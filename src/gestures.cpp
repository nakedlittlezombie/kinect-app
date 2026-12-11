// gestures.cpp - see gestures.hpp for the approach and its limits.

#include "gestures.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace kinect {

const char* GestureTracker::gestureName(Gesture g) {
    switch (g) {
        case GESTURE_WAVE:       return "WAVE";
        case GESTURE_PUSH:       return "PUSH";
        case GESTURE_HAND_RAISE: return "HAND RAISE";
        default:                 return "none";
    }
}

void GestureTracker::resetBackground() {
    bgValid_ = false;
    bg_.clear();
}

namespace {

int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr int kDown = 2;              // process at half resolution
constexpr float kDiffThresh = 80.0f;  // mm: foreground threshold
constexpr int kMinBlob = 40;          // min half-res pixels for a body blob
constexpr int kMaxPixPerBlob = 4000; // pixel-list cap for joint extraction

} // namespace

void GestureTracker::process(const float* mm, int w, int h) {
    const int hw = w / kDown, hh = h / kDown;
    const size_t n = (size_t)w * h;
    const int64_t t = nowMs();

    // ---- background model -------------------------------------------------
    if (!bgValid_ || bg_.size() != n) {
        bg_.assign(mm, mm + n);
        bgValid_ = true;
        joints_.valid = false;
        handHist_.clear();
        depthHist_.clear();
        return;  // first frame: nothing to compare against yet
    }
    for (size_t i = 0; i < n; ++i) {
        const float a = mm[i], b = bg_[i];
        if (a > 0.0f && b > 0.0f) {
            if (std::fabs(a - b) < kDiffThresh)
                bg_[i] = b * 0.9988f + a * 0.0012f;  // slow: a still person stays
                                                     // foreground for ~20 s @30 fps
        } else if (a <= 0.0f) {
            bg_[i] = b;  // keep last known where there is no return
        }
    }

    // ---- foreground mask at half resolution -------------------------------
    mask_.assign((size_t)hw * hh, 0);
    for (int y = 0; y < hh; ++y) {
        for (int x = 0; x < hw; ++x) {
            const size_t i = (size_t)(y * kDown) * w + (size_t)(x * kDown);
            const float a = mm[i], b = bg_[i];
            if (a > 0.0f && b > 0.0f && std::fabs(a - b) > kDiffThresh)
                mask_[(size_t)y * hw + x] = 1;
        }
    }

    // ---- connected components (4-connected flood fill) ---------------------
    visited_.assign((size_t)hw * hh, 0);
    std::vector<Blob> blobs;
    std::vector<int> stack;
    for (int s0 = 0; s0 < hw * hh; ++s0) {
        if (!mask_[s0] || visited_[s0]) continue;
        Blob b;
        stack.clear();
        stack.push_back(s0);
        visited_[s0] = 1;
        while (!stack.empty()) {
            const int s = stack.back();
            stack.pop_back();
            const int x = s % hw, y = s / hw;
            ++b.n;
            if ((int)b.pix.size() < kMaxPixPerBlob) b.pix.push_back(s);
            const float d = mm[(size_t)(y * kDown) * w + (size_t)(x * kDown)];
            if (d > 0.0f && d < b.minDepth) b.minDepth = d;
            b.x0 = std::min(b.x0, x); b.x1 = std::max(b.x1, x);
            b.y0 = std::min(b.y0, y); b.y1 = std::max(b.y1, y);
            b.sx += x; b.sy += y;
            if (x > 0    && mask_[s - 1]  && !visited_[s - 1])  { visited_[s-1] = 1;  stack.push_back(s - 1); }
            if (x < hw-1 && mask_[s + 1]  && !visited_[s + 1])  { visited_[s+1] = 1;  stack.push_back(s + 1); }
            if (y > 0    && mask_[s - hw] && !visited_[s - hw]) { visited_[s-hw] = 1; stack.push_back(s - hw); }
            if (y < hh-1 && mask_[s + hw] && !visited_[s + hw]) { visited_[s+hw] = 1; stack.push_back(s + hw); }
        }
        b.cx = b.sx / b.n;
        b.cy = b.sy / b.n;
        if (b.n >= kMinBlob) blobs.push_back(std::move(b));
    }

    if (blobs.empty()) {
        joints_.valid = false;
        joints_.haveHands = false;
        handHist_.clear();
        depthHist_.clear();
        raiseSince_ = -1;
        if (t > gestureHoldUntil_) gesture_ = GESTURE_NONE;
        return;
    }
    std::sort(blobs.begin(), blobs.end(),
              [](const Blob& a, const Blob& b) { return a.n > b.n; });
    const Blob& body = blobs[0];

#ifdef KDEBUG_GESTURES
    {
        char buf[640];
        int off = std::snprintf(buf, sizeof buf, "blobs=%zu", blobs.size());
        for (size_t k = 0; k < blobs.size() && k < 3; ++k)
            off += std::snprintf(buf + off, sizeof buf - (size_t)off,
                                 " | [%zu] n=%d box=(%d,%d,%d,%d) c=(%.0f,%.0f) d=%.0f",
                                 k, blobs[k].n, blobs[k].x0, blobs[k].y0,
                                 blobs[k].x1, blobs[k].y1,
                                 blobs[k].cx, blobs[k].cy, blobs[k].minDepth);
        debugInfo = buf;
    }
#else
    debugInfo.clear();
#endif
    const float bw = (float)(body.x1 - body.x0), bh = (float)(body.y1 - body.y0);

    // ---- joint extraction --------------------------------------------------
    // Centroid of the pixels of `pix` inside the given window.
    // Centroid of `pix` within a window; `od` receives the mean depth (mm)
    // of the selected pixels so hand-approach detection works for merged
    // (arm-attached) hands too.
    auto centroidSel = [&](const std::vector<int>& pix,
                           int xLo, int xHi, int yLo, int yHi,
                           float& ox, float& oy, float& od) {
        int sx = 0, sy = 0, c = 0, cd = 0;
        float sd = 0.0f;
        for (int s : pix) {
            const int x = s % hw, y = s / hw;
            if (x >= xLo && x <= xHi && y >= yLo && y <= yHi) {
                sx += x; sy += y; ++c;
                const float d = mm[(size_t)(y * kDown) * w + (size_t)(x * kDown)];
                if (d > 0.0f) { sd += d; ++cd; }
            }
        }
        if (c < 3) return false;
        ox = sx / (float)c;
        oy = sy / (float)c;
        od = cd > 0 ? sd / (float)cd : 0.0f;
#ifdef KDEBUG_GESTURES
        { char b3[192];
          std::snprintf(b3, sizeof b3, " csel band=(%d..%d,%d..%d) ->(%.1f,%.1f) c=%d sx=%d sy=%d npix=%zu",
                        xLo, xHi, yLo, yHi, ox, oy, c, sx, sy, pix.size());
          debugInfo += b3; }
#endif
        return true;
    };

    // A detached blob in the "head zone" just above the body blob is the head;
    // other detached blobs are hands (arms separated from the torso).
    float headX = 0, headY = 0;
    bool haveHeadBlob = false;
    bool haveL = false, haveR = false;
    float handConfL = 0.0f, handConfR = 0.0f;   // blob-size confidence, 0..1
    float handLX = 0, handLY = 0, handRX = 0, handRY = 0;
    float handDL = 0, handDR = 0;
    const float headZoneLo = body.y0 - 0.60f * bh;
    const float headZoneHi = body.y0 + 0.15f * bh;
    for (size_t k = 1; k < blobs.size() && k <= 3; ++k) {
        if (blobs[k].n < 25) continue;
        const bool inHeadZone = blobs[k].cy >= headZoneLo && blobs[k].cy <= headZoneHi &&
                                std::fabs(blobs[k].cx - body.cx) < 0.6f * bw + 20.0f;
        if (inHeadZone && !haveHeadBlob) {
            headX = blobs[k].cx; headY = blobs[k].cy; haveHeadBlob = true;
            continue;
        }
        // Hands must be near the body - distant noise blobs are not hands.
        const bool nearBody = blobs[k].cx > body.x0 - 100.0f && blobs[k].cx < body.x1 + 100.0f &&
                              blobs[k].cy > body.y0 - 160.0f && blobs[k].cy < body.y1 + 60.0f;
        if (!nearBody) continue;
        const float conf = std::min(1.0f, blobs[k].n / 400.0f);
        if (blobs[k].cx < body.cx && !haveL) {
            handLX = blobs[k].cx; handLY = blobs[k].cy;
            handDL = blobs[k].minDepth; haveL = true; handConfL = conf;
        } else if (!haveR) {
            handRX = blobs[k].cx; handRY = blobs[k].cy;
            handDR = blobs[k].minDepth; haveR = true; handConfR = conf;
        }
    }
    if (!haveHeadBlob) {
        float hd = 0.0f;
        if (!centroidSel(body.pix, body.x0, body.x1, body.y0,
                         body.y0 + 0.18f * bh, headX, headY, hd)) {
            headX = body.cx;
            headY = body.y0 + 0.10f * bh;
        }
    }
    float torsoX = body.cx, torsoY = body.y0 + 0.45f * bh;
    const int armLo = body.y0 + (int)(0.12f * bh), armHi = body.y1;
    if (!haveL) {
        float ox, oy, od = 0.0f;
        if (centroidSel(body.pix, body.x0, body.x0 + (int)(0.25f * bw), armLo, armHi, ox, oy, od)
            && std::fabs(ox - headX) > 12.0f) { handLX = ox; handLY = oy; handDL = od; haveL = true; handConfL = 0.5f; }
    }
    if (!haveR) {
        float ox, oy, od = 0.0f;
        if (centroidSel(body.pix, body.x1 - (int)(0.25f * bw), body.x1, armLo, armHi, ox, oy, od)
            && std::fabs(ox - headX) > 12.0f) { handRX = ox; handRY = oy; handDR = od; haveR = true; handConfR = 0.5f; }
    }
#ifdef KDEBUG_GESTURES
    { char b2[192];
      const int p0 = body.pix.empty() ? -1 : body.pix[0];
      std::snprintf(b2, sizeof b2,
                    " | fbL=(%.1f,%.1f,%d) fbR=(%.1f,%.1f,%d) pix=%zu head=(%.1f,%.1f)"
                    " box=(%d,%d,%d,%d) bw=%.1f bh=%.1f arm=(%d,%d) p0=%d(%d,%d) hw=%d",
                    handLX, handLY, (int)haveL, handRX, handRY, (int)haveR,
                    body.pix.size(), headX, headY,
                    body.x0, body.y0, body.x1, body.y1, bw, bh, armLo, armHi,
                    p0, p0 % hw, p0 / hw, hw);
      debugInfo += b2; }
#endif

    // Smoothed joints, scaled to full-res pixels.
    auto smooth = [&](float& cur, float target) {
        cur = (cur > 0.0f) ? cur * 0.65f + target * 0.35f : target;
    };
    smooth(joints_.headX, headX * kDown);
    smooth(joints_.headY, headY * kDown);
    smooth(joints_.torsoX, torsoX * kDown);
    smooth(joints_.torsoY, torsoY * kDown);
    if (haveL) { smooth(joints_.handLX, handLX * kDown); smooth(joints_.handLY, handLY * kDown); }
    if (haveR) { smooth(joints_.handRX, handRX * kDown); smooth(joints_.handRY, handRY * kDown); }
    joints_.valid = true;
    joints_.haveHands = haveL || haveR;
    if (haveL) { joints_.handDepthL = handDL > 0 ? handDL : 800.0f; joints_.handConfL = handConfL; }
    if (haveR) { joints_.handDepthR = handDR > 0 ? handDR : 800.0f; joints_.handConfR = handConfR; }

    // ---- gesture recognition ------------------------------------------------
    // Active hand: the raised one if any, else right, else left.
    float actX = 0, actY = 0, actD = 0;
    bool haveAct = false;
    if (haveR && (!haveL || joints_.handRY < joints_.handLY)) {
        actX = joints_.handRX; actY = joints_.handRY; actD = joints_.handDepthR; haveAct = true;
    } else if (haveL) {
        actX = joints_.handLX; actY = joints_.handLY; actD = joints_.handDepthL; haveAct = true;
    }

    // Hand raise: a hand clearly above the head, held briefly.
    bool raise = haveAct && actY < joints_.headY - 30.0f;
    if (raise) { if (raiseSince_ < 0) raiseSince_ = t; }
    else raiseSince_ = -1;

    // Wave: lateral oscillation of the active hand (>=4 direction changes).
    if (haveAct) {
        handHist_.push_back({t, actX});
        while (!handHist_.empty() && t - handHist_.front().first > 1600)
            handHist_.erase(handHist_.begin());
    } else {
        handHist_.clear();
    }
    int signChanges = 0;
    int lastSign = 0;
    for (size_t i = 1; i < handHist_.size(); ++i) {
        const float dx = handHist_[i].second - handHist_[i-1].second;
        if (std::fabs(dx) < 6.0f) continue;
        const int sg = dx > 0 ? 1 : -1;
        if (lastSign && sg != lastSign) ++signChanges;
        lastSign = sg;
    }

    // Push: the active hand's depth dropping steadily toward the camera.
    if (haveAct) {
        depthHist_.push_back({t, actD});
        while (!depthHist_.empty() && t - depthHist_.front().first > 700)
            depthHist_.erase(depthHist_.begin());
    } else {
        depthHist_.clear();
    }
    bool push = false;
    if (depthHist_.size() >= 5 && actD > 0) {
        const float baseline = depthHist_.front().second;
        if (baseline - actD > 80.0f && actD < 1100.0f) push = true;
    }

    Gesture g = GESTURE_NONE;
    if (push) g = GESTURE_PUSH;
    else if (raise && raiseSince_ > 0 && t - raiseSince_ > 300) g = GESTURE_HAND_RAISE;
    else if (signChanges >= 4) g = GESTURE_WAVE;
    if (g != GESTURE_NONE) {
        gesture_ = g;
        gestureHoldUntil_ = t + 1200;
        if (g == GESTURE_WAVE) handHist_.clear();
    } else if (t > gestureHoldUntil_) {
        gesture_ = GESTURE_NONE;
    }
}

} // namespace kinect
