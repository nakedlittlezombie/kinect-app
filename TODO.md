# TODO

## RTAB-Map SLAM integration — BLOCKED on PCL (dependency repos down)

The design is finished (see `kinect_capture` SLAM mailbox + notes below); the
only blocker is building the RTAB-Map library. When the package repos are back:

1. **Install requirements**
   ```bash
   sudo pacman -S --needed pcl        # required by current rtabmap master
   ```
   Optional later, for graph optimization (loop-closure smoothing): **g2o**
   (not in the official repos — build from source, or use Ceres/GTSAM which
   rtabmap also supports). rtabmap-core builds and runs without it.

2. **Build RTAB-Map core** (source already cloned in `../rtabmap-src/`)
   ```bash
   cd ..   # project root
   cmake -S rtabmap-src -B rtabmap-build -DCMAKE_BUILD_TYPE=Release \
     -DBUILD_SHARED_LIBS=ON -DBUILD_APP=OFF -DBUILD_TOOLS=OFF \
     -DBUILD_EXAMPLES=OFF -DBUILD_PERF_TESTS=OFF -DWITH_QT=OFF \
     -DWITH_G2O=OFF -DWITH_OPENNI=OFF -DWITH_OPENNI2=OFF \
     -DWITH_FREENECT2=OFF -DWITH_K4W2=OFF -DWITH_K4A=OFF -DWITH_EINSTAR=OFF \
     -DWITH_DC1394=OFF -DWITH_FLYCAPTURE2=OFF -DWITH_ZED=OFF -DWITH_ZEDOC=OFF \
     -DWITH_REALSENSE=OFF -DWITH_REALSENSE_SLAM=OFF -DWITH_REALSENSE2=OFF \
     -DWITH_MYNTEYE=OFF -DWITH_PDAL=OFF -DWITH_OCTOMAP=OFF \
     -DWITH_POINTMATCHER=OFF -DWITH_LIBLAS=OFF -DWITH_TORO=OFF \
     -DWITH_ORBBEC_SDK=OFF -DWITH_XVSDK=OFF -DWITH_DEPTHAI=OFF \
     -DWITH_TORCH=OFF -DWITH_PYTHON=OFF -DWITH_ONNXRUNTIME=OFF \
     -DUSE_SYSTEM_GTEST=OFF
   cmake --build rtabmap-build -j$(nproc)
   ```
   (Previous attempt is logged in `../rtabmap-build.log`; it failed only on
   the missing PCL package.)

3. **Implement the bridge** (`src/rtabmap_bridge.cpp`, guarded by an
   `ENABLE_RTABMAP` CMake option + `KINECT_HAVE_RTABMAP` define):
   - Custom `rtabmap::Camera` subclass whose `captureImage()` pulls
     synchronized RGB+depth pairs from `KinectCapture::takeSlamPair()`
     (the mailbox already implemented in the capture layer).
   - Build `SensorData(rgb, depth, CameraModel(585, 585, 319.5, 239.5, ...),
     seqId, UTimer::now())` — depth in **millimeters** (CV_16UC1).
   - Wire the standard pipeline (no GUI), per `examples/RGBDMapping/main.cpp`:
     `SensorCaptureThread(camera)` → `OdometryThread(Odometry::create())` →
     `RtabmapThread(rtabmap)`, with
     `UEventsManager::createPipe(&cameraThread, &odomThread, "SensorEvent")`.
   - UI: `S` key toggles SLAM; requires RGB + depth (mode must not be IR-only).

4. **Test & export**: walk around with the device, verify loop closures, then
   export the map via `Rtabmap::get3DMap()` → PCD/PLY for inspection.

## Scanner improvements (later)

- [ ] Per-device intrinsics: read real calibration from libfreenect's
      registration data instead of the hardcoded 585 / 319.5 / 239.5.
- [ ] Colored mesh export (OBJ/PLY with vertex colors) — RGB is already
      captured alongside depth; STL carries no color by spec.
- [ ] Scan-quality knob: voxel size selection (currently fixed 4 mm fusion /
      8 mm alignment) and a mesh-decimation option for very large scans.
- [ ] Live 3D preview of the accumulated point cloud (currently the depth
      panel shows the live frame; the model only appears after export).
