# kinect-app — Xbox 360 Kinect viewer + 3D object scanner (libfreenect + SDL2)

Features:

1. Live video from **both** Kinect cameras — the RGB camera and the near-IR
   camera, side by side.
2. **Depth panel** — live depth heatmap (raw 11-bit codes converted to mm).
3. **3D scanner** — scan an object by rotating it in front of the camera;
   frames are ICP-aligned and fused into a voxel grid, then meshed (surface
   nets) and exported as a **binary STL** ready for any slicer (Cura,
   PrusaSlicer, Bambu Studio, ...). Capture and export are separate buttons,
   so you can scan in several runs, and **Clear capture** wipes the model.
   An interactive **3D model view** (drag to rotate, scroll to zoom) previews
   the fused voxel model. Edge-aware depth smoothing (Kinect_Smoothing style)
   reduces speckle before fusion.
4. **Gesture tracking** — a dedicated window shows the depth feed with a
   skeleton overlay (head/torso/hands) derived from background subtraction;
   recognises wave / push / hand-raise.
5. **YOLO object detection** (OpenCV DNN + `models/yolo11n.onnx`) — boxes are
   drawn on the RGB panel; pick a detection as the **capture area** so only
   that object is fused into the 3D model.

```
┌──────────────┬──────────────┬──────────────────────┐
│  RGB CAMERA  │  IR CAMERA   │  DEPTH / 3D SCAN     │
│  640x480     │  640x480     │  heatmap, or live    │
│  color       │  near-IR     │  scan preview        │
└──────────────┴──────────────┴──────────────────────┘
```

(The depth panel is hidden by default; press `D` to show it.)

## Controls

| Key | Action |
|-----|--------|
| `M` | Cycle mode: **RGB + IR** → RGB only → IR only |
| `D` | Show/hide the depth panel |
| `R` | Start/stop a 3D capture (the model is kept — export via the console) |
| `ESC` / `Q` | Quit |

## 3D scanning an object

1. Press `D` (or just `R` — it enables depth automatically) so the depth
   panel is visible, and place the object ~0.4–1.5 m from the camera.
   Matte, non-shiny, non-mirrored objects scan best.
2. Press `R` to **start** the scan. Slowly rotate the object (or walk it
   around) so every side is seen from a slightly different angle. The depth
   panel shows the fused model growing; the window title shows the point/voxel
   count. Move *slowly* — frames are aligned by ICP and large motion between
   frames gets rejected.
3. Press `R` again to **stop** — the model is *kept*, so you can resume with
   another run. Use **Export STL** in the 3D Scan console section to write
   `out/kinect_scan_<timestamp>.stl`; **Clear capture** wipes the model and
   starts fresh. Quitting mid-capture does not lose the model.
4. Optionally enable **Object Detection (YOLO)** in the console, point the
   camera at the object, and click **Set capture area** on its detection —
   only pixels inside that box are fused (the box is drawn on the RGB panel
   and the depth panel; depth is RGB-aligned during scans, so the same box
   selects the depth region).
5. Open **Show 3D model view** to inspect the fused voxels interactively
   (drag rotates, scroll zooms, brighter/warmer = nearer).
6. Open the STL in your slicer. It is in **meters** — most slicers will ask or
   scale it; if your object comes out tiny/huge, scale it in the slicer
   (typical real-world sizes: a mug ≈ 0.1 m tall).

Notes:
- Depth is registered to the RGB camera during a scan (`FREENECT_DEPTH_REGISTERED`,
  values in millimetres), which is what makes the fusion consistent.
- Fusion resolution is 4 mm voxels; the ICP alignment grid is 8 mm.
- Scanning works best with the object on a turntable or held still between
  movements; the Kinect's depth is noisy at the edges and on glossy surfaces.

Running it in "RGB only" or "IR only" mode gives that stream the full device
bandwidth (~30 fps instead of ~10–15 fps each) — see the hardware note below.

Optional argument: device index (default `0`): `./kinect-app 1`

## Build

Requires: libfreenect (with `libfreenect_sync`), SDL2, SDL2_ttf, CMake, C++17.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/kinect-app
```

On Debian/Ubuntu, dependencies are:
`sudo apt install libsdl2-ttf-dev libusb-1.0-0-dev cmake build-essential`

If the Kinect is connected but no image appears, check USB permissions —
either run once with `sudo` to confirm, or install the libfreenect udev rules
(`/lib/udev/rules.d/51-kinect.rules` from the libfreenect repo, or add a rule
for vendor `045e`, products `02aa/02ae/02ad/02b0`) and replug the device.

## Important hardware note: RGB and IR share one sensor

The Kinect v1's color and IR cameras are two modes of the **same physical
sensor** multiplexed over a single USB video stream. libfreenect can only be
in one video mode at a time — there is no way to get true simultaneous RGB +
IR at 30 fps each with stock libfreenect.

This app therefore **alternates** between the two modes on a dedicated capture
thread: grab one RGB frame, then one IR frame, repeat. Result: both panels are
always live, each at roughly half the frame rate (~10–15 fps). This is the
standard approach used by libfreenect-based viewers.

If you only ever need one stream (e.g. later features that use depth + RGB),
press `M` to drop the other camera and get full rate.

## Code layout

```
src/kinect_capture.hpp/.cpp   capture thread (libfreenect_sync), frame handoff,
                              runtime depth stream + RGB-registered depth mode,
                              SLAM mailbox for the (pending) RTAB-Map bridge
src/scanner.hpp/.cpp          3D object scanner: projection, ICP alignment
                              (Kabsch quaternion solver), voxel fusion, surface
                              nets meshing, binary STL export
src/main.cpp                  SDL2 window, event loop, rendering, scan UI
TODO.md                       outstanding work (RTAB-Map/SLAM integration)
CMakeLists.txt
```

`KinectCapture` publishes the latest RGB and IR frames (double-buffered behind
a mutex, with generation counters so the renderer only uploads new frames).

## Roadmap — adding the next features

The sync API (`libfreenect_sync.h`) already supports everything else the
Kinect v1 offers; extend `KinectCapture` or add sibling classes:

- ~~**Depth stream**~~: done — see the depth panel and scanner above.
- **RTAB-Map SLAM**: see `TODO.md` (blocked on installing PCL).
- **Tilt motor**: `freenect_sync_set_tilt_degs(angle, 0)` (−30…+30°),
  `freenect_sync_get_tilt_state(...)`.
- **LED**: `freenect_sync_set_led(led, 0)` — useful as a "device active" cue.
- **Microphone array**: needs the audio firmware (`audios.bin`) uploaded after
  `freenect_init`; libfreenect's sync API exposes it via
  `freenect_sync_get_audio`-style calls / async API.
- **Registration / point clouds**: `libfreenect_registration.h`
  (`freenect_camera_to_world`, depth↔RGB pixel mapping).

When a feature needs both cameras at full rate or lower-latency callbacks,
the async API (`libfreenect.hpp` / raw `freenect_*_callback`) is the way to
go — but note the same single-video-stream limitation still applies to RGB+IR.

## Known quirks

- IR frames arrive as 640×**488**; the app crops to 640×480 to match RGB.
- The IR image can look washed out or noisy depending on the room; the IR
  projector is active in IR mode, so it works in total darkness.
- Running the app while another program owns the Kinect (e.g. `freenect-glview`)
  will fail to open the device — only one process can claim it at a time.
