// scanner.hpp
//
// Feature 2: turntable object scanner.
//
// Workflow: place an object in front of the Kinect, press R to start, slowly
// rotate/move the object, press R again to finish. Each registered-depth
// frame (millimeters, aligned to the RGB camera by libfreenect) is projected
// into a world-coordinate voxel grid. Consecutive frames are aligned to the
// accumulated model with a grid-accelerated ICP (Kabsch quaternion solver),
// so hand motion is compensated. On stop, the voxel occupancy grid is meshed
// with surface nets and written as a binary STL ready for a slicer.
//
// Coordinate frame: the camera frame of the FIRST frame of the scan
// (x right, y down, z forward, meters). Objects a few tens of cm away scan
// best; the useful range is roughly 0.3 m .. 3 m.

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kinect {

class ObjectScanner {
public:
    // Kinect v1 color camera intrinsics at 640x480 (approximate; good enough
    // for scanning - a per-device calibration is a TODO item).
    static constexpr float kFx  = 585.0f;
    static constexpr float kFy  = 585.0f;
    static constexpr float kCx  = 319.5f;
    static constexpr float kCy  = 239.5f;

    static constexpr float kFusionVoxelMm = 4.0f;  // mesh resolution
    static constexpr float kAlignVoxelMm  = 8.0f;  // ICP acceleration grid

    // Clears the model (call when starting a new scan).
    void reset();

    // Adds one registered depth frame: 640x480 uint16, values in MILLIMETERS
    // (0 or near-zero = invalid/no return). Returns false if the frame was
    // rejected (too few points, or ICP found too few correspondences - e.g.
    // the device moved too fast between frames).
    bool addFrame(const uint16_t* depthMM);

    size_t pointCount() const { return worldPts_.size(); }
    size_t voxelCount() const { return occupied_.size(); }
    bool   hasModel() const { return !occupied_.empty(); }

    // Occupied voxels (kFusionVoxelMm grid indices in the first frame's world
    // coordinate frame) - used by the GUI's 3D model view.
    struct Voxel { int x, y, z; };
    std::vector<Voxel> voxels() const;

    // Restricts fusion to a pixel rectangle of the 640x480 depth frame
    // (e.g. derived from a YOLO detection box). Cleared = full frame.
    struct CaptureArea { int x0 = 0, y0 = 0, x1 = 639, y1 = 479; };
    void setCaptureArea(const CaptureArea& a);
    void clearCaptureArea();
    bool hasCaptureArea() const { return hasArea_; }
    CaptureArea captureArea() const { return area_; }

    // Edge-aware smoothing of each depth frame before projection (inspired by
    // intelligent-control-lab/Kinect_Smoothing): valid neighbours within a
    // small depth delta are averaged, so speckle is reduced without smearing
    // object edges. Costs ~2 ms per frame.
    void setSmoothDepth(bool on) { smoothDepth_ = on; }

    // Meshes the voxel grid (surface nets) and writes a binary STL.
    // Returns the triangle count, or -1 on failure (err receives a message).
    long exportStl(const std::string& path, std::string* err = nullptr);

private:
    struct Pt { float x, y, z; };  // meters, world frame

    static uint64_t voxelKey(int x, int y, int z);
    void insertVoxel(const Pt& p, float voxelMm);

    // Rigid-transforms `pts` (camera frame) onto the accumulated model using
    // ICP over a hash-grid acceleration structure. Returns false when too few
    // correspondences are found. R is row-major 3x3, t a 3-vector (meters).
    bool alignIcp(const std::vector<Pt>& pts, float R[9], float t[3]) const;

    struct Mesh { std::vector<Pt> verts; std::vector<uint32_t> tris; };
    static bool meshVoxels(const std::unordered_set<uint64_t>& occupied,
                           Mesh& out, std::string* err);

    std::vector<Pt> worldPts_;                        // aligned model points
    std::unordered_map<uint64_t, uint32_t> alignGrid_; // voxel key -> worldPts_ index
    std::unordered_set<uint64_t> occupied_;          // fusion occupancy grid
    CaptureArea area_;
    bool hasArea_ = false;
    bool smoothDepth_ = true;
};

} // namespace kinect
