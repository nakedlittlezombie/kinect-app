// yolo.cpp - OpenCV DNN backend for the YOLO detector (see yolo.hpp).
#include "yolo.hpp"

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>

namespace kinect {
namespace {

// COCO 80-class names (YOLO11 / YOLOv8 order).
const char* kCocoNames[80] = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra",
    "giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
    "skis","snowboard","sports ball","kite","baseball bat","baseball glove",
    "skateboard","surfboard","tennis racket","bottle","wine glass","cup",
    "fork","knife","spoon","bowl","banana","apple","sandwich","orange",
    "broccoli","carrot","hot dog","pizza","donut","cake","chair","couch",
    "potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush",
};

constexpr int kInputSize = 640;   // YOLO11 ONNX models are fixed 640x640

} // namespace

bool YoloDetector::load(const std::string& onnxPath, std::string* err) {
    try {
        auto net = cv::dnn::readNetFromONNX(onnxPath);
        if (net.empty()) {
            if (err) *err = "readNetFromONNX returned an empty net";
            return false;
        }
        net_ = new cv::dnn::Net(std::move(net));
        path_ = onnxPath;
        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

void YoloDetector::detect(const uint8_t* rgb24, int w, int h,
                          float confThreshold) {
    dets_.clear();
    auto* net = static_cast<cv::dnn::Net*>(net_);
    if (!net || !rgb24 || w <= 0 || h <= 0) return;

    try {
        const cv::Mat img(h, w, CV_8UC3, const_cast<uint8_t*>(rgb24));
        cv::Mat blob = cv::dnn::blobFromImage(
            img, 1.0 / 255.0, cv::Size(kInputSize, kInputSize),
            cv::Scalar(), /*swapRB=*/true, /*crop=*/false);
        net->setInput(blob);

        // YOLO11/8 output: [1, 4+nc, 8400] - per anchor: cx,cy,w,h + class scores.
        cv::Mat out = net->forward();
        if (out.dims != 3) return;
        const int nc = out.size[1] - 4;
        const int na = out.size[2];
        const float* o = out.ptr<float>();

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> classIds;
        boxes.reserve(64); scores.reserve(64); classIds.reserve(64);
        for (int a = 0; a < na; ++a) {
            // column a of the [nc+4, na] tensor is contiguous per anchor only
            // after a transpose; index directly: o[c * na + a].
            int best = 4;
            float bestScore = o[4 * na + a];
            for (int c = 5; c < 4 + nc; ++c) {
                const float s = o[c * na + a];
                if (s > bestScore) { bestScore = s; best = c; }
            }
            if (bestScore < confThreshold) continue;
            // Model outputs are absolute pixels in the 640x640 input space;
            // map straight back onto source-frame pixels (blobFromImage
            // resized the whole frame, so the mapping is linear per axis).
            const float cx = o[0 * na + a] * w / (float)kInputSize;
            const float cy = o[1 * na + a] * h / (float)kInputSize;
            const float bw = o[2 * na + a] * w / (float)kInputSize;
            const float bh = o[3 * na + a] * h / (float)kInputSize;
            boxes.emplace_back((int)(cx - bw * 0.5f), (int)(cy - bh * 0.5f),
                               (int)bw, (int)bh);
            scores.push_back(bestScore);
            classIds.push_back(best - 4);
        }
        if (boxes.empty()) return;

        std::vector<int> keep;
        cv::dnn::NMSBoxes(boxes, scores, confThreshold, 0.45f, keep);
        for (int k : keep) {
            Detection d;
            const int c = classIds[k];
            d.label = (c >= 0 && c < 80) ? kCocoNames[c] : "object";
            d.confidence = scores[k];
            const cv::Rect& b = boxes[k];
            d.x = (float)b.x / w;  d.y = (float)b.y / h;
            d.w = (float)b.width / w;  d.h = (float)b.height / h;
            dets_.push_back(d);
        }
        std::sort(dets_.begin(), dets_.end(),
                  [](const Detection& a, const Detection& b) {
                      return a.confidence > b.confidence;
                  });
        if (dets_.size() > 12) dets_.resize(12);
    } catch (...) {
        // Inference failure is non-fatal: just no detections this frame.
    }
}

} // namespace kinect
