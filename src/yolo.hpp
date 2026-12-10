// yolo.hpp
//
// YOLO object detection for the RGB camera, via OpenCV DNN + an ONNX model
// (models/yolo11n.onnx, YOLO11n / COCO 80 classes).
//
// Detections are returned in NORMALISED coordinates (0..1 of the source
// frame) so callers can map them onto any displayed size - including the
// RGB panel - and, because the scanner consumes RGB-registered depth, the
// same box doubles as a capture-area selection in depth-pixel space.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace kinect {

struct Detection {
    std::string label;
    float confidence = 0.0f;
    float x = 0, y = 0, w = 0, h = 0;   // normalised 0..1
};

class YoloDetector {
public:
    // Loads the ONNX model. Returns false (err filled) when missing/corrupt.
    bool load(const std::string& onnxPath, std::string* err = nullptr);
    bool loaded() const { return loaded_; }
    const std::string& modelPath() const { return path_; }

    // Runs inference on one RGB24 frame; results in detections().
    // Call no more often than ~5-10 Hz - inference costs ~10-30 ms.
    void detect(const uint8_t* rgb24, int w, int h, float confThreshold = 0.30f);

    const std::vector<Detection>& detections() const { return dets_; }

private:
    void* net_ = nullptr;               // cv::dnn::Net (pimpl: keeps OpenCV out of the header)
    std::string path_;
    bool loaded_ = false;
    std::vector<Detection> dets_;
};

} // namespace kinect
