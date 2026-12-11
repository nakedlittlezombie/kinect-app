// main.cpp - Kinect v1 control console (libfreenect + SDL2 + Dear ImGui).
//
// A single window with:
//   * a CONTROL CONSOLE (left) with one section per feature:
//       - Cameras: capture-mode selector, per-camera panel switches,
//         snapshot buttons, fps readout
//       - Depth: stream switch, RGB-aligned (mm) switch, snapshot button
//       - 3D Scan: start/stop, export STL, reset, live point/voxel counts
//       - Motor: tilt slider + nudge/level buttons, live tilt readout,
//               status LED selector
//       - Audio: ALSA device picker, per-mic level meters, WAV recording
//   * one floating video panel per camera (RGB / IR / depth heatmap),
//     each closable from its title bar or re-opened from the console.
//
// Keyboard shortcuts (active when no ImGui widget has keyboard focus):
//   ESC / Q  quit (exports an in-progress scan first)
//   M        cycle capture mode      D  toggle depth panel
//   R        start/stop 3D scan
//
// See README.md for build/run instructions, TODO.md for the RTAB-Map plan.

#include "kinect_capture.hpp"
#include "scanner.hpp"
#include "gestures.hpp"
#include "mic.hpp"
#include "yolo.hpp"
#include "imu.hpp"

#include <SDL2/SDL.h>
#include <imgui.h>
#include <backends/imgui_impl_sdl2.h>
#include <backends/imgui_impl_sdlrenderer2.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr int kPanelW = kinect::kRgbWidth;   // 640
constexpr int kPanelH = kinect::kRgbHeight;  // 480
constexpr float kConsoleW = 384.0f;

// ------------------------------------------------------------------ utilities

std::string timeStamp() {
    std::time_t now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&now));
    return stamp;
}

std::string toLower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// Expands 8-bit grayscale into packed RGB24.
void grayToRgb24(const uint8_t* gray, uint8_t* rgb, size_t pixels) {
    for (size_t i = 0; i < pixels; ++i) {
        uint8_t v = gray[i];
        rgb[i * 3 + 0] = v;
        rgb[i * 3 + 1] = v;
        rgb[i * 3 + 2] = v;
    }
}

// Maps a raw 11-bit depth code to millimeters (Kinect v1 phase-unwrap
// constants: k_shear = 271.422 mm, emitter DC = 2038). -1 = no return.
float mmFromDepthCode(uint16_t code) {
    if (code == 0) return -1.0f;
    const float den = 2.0f * (float)code - 2038.0f;
    if (den < 30.0f) return -1.0f;
    const float mm = 271422.0f / den;
    if (mm < 200.0f || mm > 4500.0f) return -1.0f;
    return mm;
}

// near=red -> mid=green -> far=blue LUT covering 0.3 m .. 4.0 m.
void buildDepthLut(std::vector<uint8_t>& lut, int entries = 2048) {
    lut.resize((size_t)entries * 3);
    for (int i = 0; i < entries; ++i) {
        const float t = (float)i / (float)(entries - 1);
        float r, g, b;
        if (t < 0.5f) {
            const float u = t / 0.5f;
            r = 255.0f + (90.0f - 255.0f) * u;
            g = 70.0f + (220.0f - 70.0f) * u;
            b = 50.0f + (90.0f - 50.0f) * u;
        } else {
            const float u = (t - 0.5f) / 0.5f;
            r = 90.0f + (50.0f - 90.0f) * u;
            g = 220.0f + (90.0f - 220.0f) * u;
            b = 90.0f + (255.0f - 90.0f) * u;
        }
        lut[(size_t)i * 3 + 0] = (uint8_t)r;
        lut[(size_t)i * 3 + 1] = (uint8_t)g;
        lut[(size_t)i * 3 + 2] = (uint8_t)b;
    }
}

// Writes a 24-bit uncompressed BMP (opens in any image viewer / slicer).
bool saveBmp(const std::string& path, const uint8_t* rgb24, int w, int h) {
    const int rowBytes = (w * 3 + 3) & ~3;
    const int pixelData = rowBytes * h;
    const int fileSize = 54 + pixelData;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint8_t hdr[54] = {
        'B','M',
        (uint8_t)fileSize, (uint8_t)(fileSize>>8), (uint8_t)(fileSize>>16), (uint8_t)(fileSize>>24),
        0,0, 0,0,
        54,0,0,0,
        40,0,0,0,
        (uint8_t)w, (uint8_t)(w>>8), (uint8_t)(w>>16), (uint8_t)(w>>24),
        (uint8_t)h, (uint8_t)(h>>8), (uint8_t)(h>>16), (uint8_t)(h>>24),
        1,0, 24,0,
        0,0,0,0,
        (uint8_t)pixelData, (uint8_t)(pixelData>>8), (uint8_t)(pixelData>>16), (uint8_t)(pixelData>>24),
        0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0,
    };
    std::fwrite(hdr, 1, 54, f);
    std::vector<uint8_t> row((size_t)rowBytes, 0);
    for (int y = h - 1; y >= 0; --y) {           // BMP rows are bottom-up
        std::memcpy(row.data(), rgb24 + (size_t)y * w * 3, (size_t)w * 3);
        std::fwrite(row.data(), 1, (size_t)rowBytes, f);
    }
    std::fclose(f);
    return true;
}

// Loads the first TTF found from a list of common locations (for ImGui).
std::string findFontFile() {
    const char* candidates[] = {
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        nullptr,
    };
    for (int i = 0; candidates[i]; ++i)
        if (std::filesystem::exists(candidates[i])) return candidates[i];
    return "";
}

} // namespace

// ---------------------------------------------------------------- app state

namespace {
struct UiState {
    bool showRgb = true;
    bool showIr = true;
    bool showDepth = false;
    bool scanning = false;
    std::string status;              // latest action result, shown in console
    float tiltTarget = 0.0f;
    int ledIndex = 0;
    int audioDeviceIndex = -1;       // index into the cached device list
    bool audioWanted = false;        // user asks for the mic to be open
    std::string recPath;             // last recorded WAV
    int depthColorMode = 0;          // 0 = auto-range, 1 = manual near/far
    float manualNearM = 0.3f;        // manual colour mapping range (metres)
    float manualFarM = 4.0f;
    float depthZoom = 1.0f;          // digital zoom for the depth panel
    bool gestureTrack = false;       // depth-based skeleton / gesture tracking
    bool showGestureWin = false;     // dedicated gesture/skeleton window
    bool showVoxelMap = false;       // interactive 3D model view window
    bool pinModelView = true;        // lock 3D model view window position
    bool yoloOn = false;             // YOLO object detection on RGB frames
    bool depthSmooth = true;         // edge-aware depth smoothing before fusion
    bool motionComp = true;          // accelerometer-seeded ICP during scans
    bool motionOverlay = true;       // tilt/motion readout on the depth panel
    float viewYaw = 0.7f;            // 3D model view orientation (radians)
    float viewPitch = 0.35f;
    float viewZoom = 1.0f;
};
} // namespace

int main(int argc, char** argv) {
    int deviceIndex = 0;
    if (argc > 1) deviceIndex = std::atoi(argv[1]);
    const int smokeFrames =
        std::atoi(std::getenv("KINECT_SMOKE_FRAMES") ? std::getenv("KINECT_SMOKE_FRAMES") : "0");

    std::filesystem::create_directories("out");

    // ---- capture + audio layers -------------------------------------------
    kinect::KinectCapture capture(deviceIndex);
    capture.start();
    kinect::MicRecorder mic;
    std::vector<kinect::MicDeviceInfo> micDevices = kinect::listCaptureDevices();

    // ---- SDL + ImGui setup -------------------------------------------------
    if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_EVENTS) != 0) {
        std::fprintf(stderr, "SDL_Init: %s\n", SDL_GetError());
        return 1;
    }
    SDL_Window* window = SDL_CreateWindow(
        "Kinect Console", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        1600, 900, SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE);
    if (!window) {
        std::fprintf(stderr, "SDL_CreateWindow: %s\n", SDL_GetError());
        return 1;
    }
    SDL_Renderer* renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED);
    if (!renderer) renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_SOFTWARE);
    if (!renderer) {
        std::fprintf(stderr, "SDL_CreateRenderer: %s\n", SDL_GetError());
        return 1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = "kinect_console.ini";
    ImGui::StyleColorsDark();
    ImGui_ImplSDL2_InitForSDLRenderer(window, renderer);
    ImGui_ImplSDLRenderer2_Init(renderer);
    {
        const std::string fontPath = findFontFile();
        if (!fontPath.empty())
            io.Fonts->AddFontFromFileTTF(fontPath.c_str(), 17.0f);
        else
            io.Fonts->AddFontDefault();
    }

    // One streaming texture per camera panel.
    auto makePanel = [&](SDL_Texture*& tex) {
        tex = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24,
                                SDL_TEXTUREACCESS_STREAMING, kPanelW, kPanelH);
    };
    SDL_Texture *rgbTex = nullptr, *irTex = nullptr, *depthTex = nullptr;
    makePanel(rgbTex);
    makePanel(irTex);
    makePanel(depthTex);
    SDL_Texture* voxelTex = SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGB24,
                                              SDL_TEXTUREACCESS_STREAMING, 480, 480);

    // ---- scratch buffers ----------------------------------------------------
    std::vector<uint8_t> rgbBuf((size_t)kPanelW * kPanelH * 3);
    std::vector<uint8_t> irGray((size_t)kPanelW * kPanelH);
    std::vector<uint8_t> irRgb((size_t)kPanelW * kPanelH * 3);
    std::vector<uint16_t> depthRaw(kinect::kDepthPixels);
    std::vector<uint8_t> depthRgb((size_t)kPanelW * kPanelH * 3);
    bool rgbGot = false;                      // an RGB frame has been received
    std::vector<uint8_t> depthLut;
    buildDepthLut(depthLut);
    bool depthRgbValid = false;
    std::vector<float> depthMm((size_t)kPanelW * kPanelH);  // scratch: per-pixel distance (mm)
    float dispLoMm = 0.0f, dispHiMm = 0.0f;                 // current colour mapping range
    int dispValidPct = 0;                                    // % of pixels with valid depth
    std::vector<uint8_t> voxelRgb(480 * 480 * 3);           // 3D model view raster
    size_t lastVoxelCount = 0;
    uint32_t lastVoxelBuild = 0;
    float lastViewYaw = -99.0f, lastViewPitch = -99.0f, lastViewZoom = -99.0f;

    // ---- scanner ------------------------------------------------------------
    kinect::ObjectScanner scanner;
    kinect::GestureTracker gestures;
    kinect::YoloDetector yolo;
    kinect::MotionTracker imu;                // accelerometer motion tracking
    std::vector<kinect::Detection> dets;      // latest YOLO results
    Uint32 lastYoloRun = 0;
    Uint32 lastImuPoll = 0;
    ImVec2 dragPrev(-1.0f, -1.0f);            // 3D view mouse-drag tracking
    UiState st;

    auto setStatus = [&](std::string s) {
        st.status = s;
        std::fprintf(stderr, "%s\n", s.c_str());
    };

    auto exportScan = [&]() {
        if (!scanner.hasModel()) {
            setStatus("[scan] nothing to export - no points captured");
            return;
        }
        std::string path = "out/kinect_scan_" + timeStamp() + ".stl";
        std::string err;
        const long tris = scanner.exportStl(path, &err);
        if (tris > 0) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                "[scan] exported %ld triangles (%zu voxels) -> %s",
                tris, scanner.voxelCount(), path.c_str());
            setStatus(buf);
        } else {
            setStatus("[scan] export failed: " + err);
        }
    };

    auto exportPly = [&]() {
        if (!scanner.hasModel()) {
            setStatus("[scan] nothing to export - no voxels captured");
            return;
        }
        std::string path = "out/kinect_scan_" + timeStamp() + ".ply";
        std::string err;
        const long n = scanner.exportPly(path, &err);
        if (n > 0) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                "[scan] exported %ld coloured points (%zu voxels) -> %s",
                n, scanner.voxelCount(), path.c_str());
            setStatus(buf);
        } else {
            setStatus("[scan] PLY export failed: " + err);
        }
    };

    // Capture and export are separate: Start/Stop only pause the capture so
    // the model survives and further runs fuse into it; "Clear capture" wipes.
    auto startScan = [&]() {
        if (st.scanning) return;
        capture.setDepthEnabled(true);
        capture.setDepthRegistered(true);   // mm, RGB-aligned
        st.showDepth = true;
        st.scanning = true;
        scanner.clearMotionPrior();   // prior is relative to the first fused frame
        imu.discardPending();
        setStatus(scanner.hasModel()
                      ? "[scan] capture resumed - new frames fuse into the existing model"
                      : "[scan] capture started - rotate/move the object slowly");
    };
    auto stopScan = [&]() {
        if (!st.scanning) return;
        st.scanning = false;
        capture.setDepthRegistered(false);  // back to raw codes
        setStatus("[scan] capture paused - model kept; use Export STL or Clear capture");
    };

    auto setCaptureMode = [&](kinect::CaptureMode m) { capture.setMode(m); };
    auto cycleCaptureMode = [&]() {
        using kinect::CaptureMode;
        switch (capture.mode()) {
            case CaptureMode::Both:    setCaptureMode(CaptureMode::RgbOnly); break;
            case CaptureMode::RgbOnly: setCaptureMode(CaptureMode::IrOnly);  break;
            case CaptureMode::IrOnly:  setCaptureMode(CaptureMode::Both);    break;
        }
    };

    // Audio helpers -----------------------------------------------------------
    auto preferredAudioDevice = [&]() -> int {
        for (size_t i = 0; i < micDevices.size(); ++i) {
            const std::string n = toLower(micDevices[i].name + " " + micDevices[i].desc);
            if (n.find("kinect") != std::string::npos ||
                n.find("nui") != std::string::npos ||
                n.find("mic") != std::string::npos)
                return (int)i;
        }
        return micDevices.empty() ? -1 : 0;
    };
    int preferredAudio = preferredAudioDevice();
    if (preferredAudio >= 0) st.audioDeviceIndex = preferredAudio;

    auto applyAudioWanted = [&]() {
        if (st.audioWanted && !mic.isOpen()) {
            if (st.audioDeviceIndex < 0 || st.audioDeviceIndex >= (int)micDevices.size()) {
                setStatus("[audio] no capture device selected");
                return;
            }
            if (!mic.open(micDevices[st.audioDeviceIndex].name))
                setStatus("[audio] " + mic.lastError());
            else
                setStatus("[audio] open: " + micDevices[st.audioDeviceIndex].name);
        } else if (!st.audioWanted && mic.isOpen()) {
            if (mic.isRecording()) setStatus("[audio] saved " + mic.stopRecording());
            mic.close();
        }
    };

    // ---- main loop -----------------------------------------------------------
    bool quit = false;
    int framesThisSecond = 0;
    int fps = 0;
    Uint32 lastFpsTick = SDL_GetTicks();
    int frameCount = 0;
    float curTilt = 0.0f;
    Uint32 lastTiltPoll = 0;
    int wheelDelta = 0;                      // accumulated mouse-wheel ticks

    auto updateTitle = [&]() {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "Kinect Console (device %d) - %d fps%s%s",
            deviceIndex, fps,
            st.scanning ? " - SCANNING" : "",
            st.status.empty() ? "" : (" - " + st.status).c_str());
        SDL_SetWindowTitle(window, buf);
    };
    updateTitle();

    while (!quit) {
        // ---- events ----
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL2_ProcessEvent(&ev);
            if (ev.type == SDL_QUIT) quit = true;
            if (ev.type == SDL_MOUSEWHEEL) wheelDelta += ev.wheel.y;
        }

        ImGui_ImplSDLRenderer2_NewFrame();
        ImGui_ImplSDL2_NewFrame();
        ImGui::NewFrame();

        // ---- keyboard shortcuts (ignored while typing in a widget) ----
        if (!io.WantCaptureKeyboard) {
            if (ImGui::IsKeyPressed(ImGuiKey_Escape) || ImGui::IsKeyPressed(ImGuiKey_Q))
                quit = true;
            if (ImGui::IsKeyPressed(ImGuiKey_M)) cycleCaptureMode();
            if (ImGui::IsKeyPressed(ImGuiKey_D)) st.showDepth = !st.showDepth;
            if (ImGui::IsKeyPressed(ImGuiKey_R)) { st.scanning ? stopScan() : startScan(); }
        }

        // ---- accelerometer polling (~12 Hz) -------------------------------
        // Feeds the motion tracker; while scanning, each device rotation is
        // composed into the scanner's ICP prior (motion compensation).
        {
            const Uint32 it = SDL_GetTicks();
            if (it - lastImuPoll >= 80) {
                lastImuPoll = it;
                float ax = 0, ay = 0, az = 0;
                if (capture.getAccel(ax, ay, az)) {
                    imu.update(ax, ay, az);
                    if (st.scanning && st.motionComp) {
                        double Rr[9];
                        if (imu.relativeRotation(Rr)) scanner.addMotionPrior(Rr);
                    }
                }
            }
        }

        // ---- pull frames, update textures ----
        const kinect::CaptureMode m = capture.mode();
        if (m != kinect::CaptureMode::IrOnly && rgbTex &&
            capture.takeLatestRgb(rgbBuf.data())) {
            rgbGot = true;
            SDL_UpdateTexture(rgbTex, nullptr, rgbBuf.data(), kPanelW * 3);
            ++framesThisSecond;
            // YOLO runs on the RGB feed, throttled to ~6 Hz (inference is pricey).
            if (st.yoloOn && yolo.loaded()) {
                const Uint32 yt = SDL_GetTicks();
                if (yt - lastYoloRun >= 160) {
                    lastYoloRun = yt;
                    yolo.detect(rgbBuf.data(), kPanelW, kPanelH);
                    dets = yolo.detections();
                }
            }
        }
        if (m != kinect::CaptureMode::RgbOnly && irTex &&
            capture.takeLatestIr(irGray.data())) {
            grayToRgb24(irGray.data(), irRgb.data(), (size_t)kPanelW * kPanelH);
            SDL_UpdateTexture(irTex, nullptr, irRgb.data(), kPanelW * 3);
            ++framesThisSecond;
        }
        if (st.showDepth || st.scanning || (st.gestureTrack && st.showGestureWin)) {
            if (capture.takeLatestDepth(depthRaw.data())) {
                // Registered depth is RGB-aligned: pass the latest RGB frame
                // so fused voxels carry colour (used by the PLY export + view).
                if (st.scanning)
                    scanner.addFrame(depthRaw.data(), rgbGot ? rgbBuf.data() : nullptr);
                const uint16_t* d = depthRaw.data();
                uint8_t* out = depthRgb.data();
                const bool mmInput = st.scanning || capture.depthRegistered();
                // Pass 1: convert to millimetres and measure the valid range.
                float lo = 1e9f, hi = -1e9f;
                int valid = 0;
                const int nPix = kPanelW * kPanelH;
                for (int i = 0; i < nPix; ++i) {
                    float mm = mmInput ? (float)d[i] : mmFromDepthCode(d[i]);
                    if (mmInput && (d[i] == 0 || mm > 8000.0f)) mm = -1.0f;  // 0/far = no return
                    depthMm[(size_t)i] = mm;
                    if (mm > 0.0f) { ++valid; lo = std::min(lo, mm); hi = std::max(hi, mm); }
                }
                dispValidPct = (int)(100.0f * valid / nPix);
                if (st.gestureTrack) gestures.process(depthMm.data(), kPanelW, kPanelH);
                // Pass 2: colourise. Auto-range stretches the colormap across the
                // frame's actual nearest/farthest valid return, so close-up scenes
                // show detail instead of collapsing into one flat colour.
                float mapLo = 300.0f, mapHi = 4000.0f;
                if (st.depthColorMode == 1) {
                    mapLo = st.manualNearM * 1000.0f;   // manual range from the console
                    mapHi = st.manualFarM * 1000.0f;
                } else if (valid > 100 && hi > lo) {
                    mapLo = lo;
                    mapHi = hi;
                    if (mapHi - mapLo < 100.0f) {   // flat scene: widen around the mean
                        const float c = 0.5f * (mapLo + mapHi);
                        mapLo = c - 50.0f;
                        mapHi = c + 50.0f;
                    }
                }
                dispLoMm = mapLo;
                dispHiMm = mapHi;
                const float invSpan = 2047.0f / (mapHi - mapLo);
                for (int i = 0; i < nPix; ++i) {
                    const float mm = depthMm[(size_t)i];
                    if (mm <= 0.0f) { out[0] = out[1] = out[2] = 20; out += 3; continue; }
                    int idx = (int)((mm - mapLo) * invSpan);
                    idx = std::min(std::max(idx, 0), 2047);
                    out[0] = depthLut[(size_t)idx * 3 + 0];
                    out[1] = depthLut[(size_t)idx * 3 + 1];
                    out[2] = depthLut[(size_t)idx * 3 + 2];
                    out += 3;
                }
                depthRgbValid = true;
                if (st.showDepth && depthTex) {
                    SDL_UpdateTexture(depthTex, nullptr, depthRgb.data(), kPanelW * 3);
                    ++framesThisSecond;
                }
            }
        }
        // Keep the depth stream on while the panel or a scan needs it.
        capture.setDepthEnabled(st.showDepth || st.scanning || st.gestureTrack);

        // ---- tilt readout (throttled) ----
        Uint32 now = SDL_GetTicks();
        if (now - lastTiltPoll >= 250) {
            lastTiltPoll = now;
            capture.getTilt(&curTilt);
        }

        // ================================================================
        //  CONTROL CONSOLE
        // ================================================================
        ImGui::SetNextWindowPos(ImVec2(8, 8), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(kConsoleW, 860), ImGuiCond_FirstUseEver);
        ImGui::Begin("Kinect Console");

        // ---- Cameras ----
        if (ImGui::CollapsingHeader("Cameras", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* modes[] = { "RGB + IR (alternating)", "RGB only", "IR only" };
            int modeIdx = m == kinect::CaptureMode::Both ? 0
                        : m == kinect::CaptureMode::RgbOnly ? 1 : 2;
            if (ImGui::Combo("Capture mode##cam", &modeIdx, modes, 3)) {
                setCaptureMode(modeIdx == 0 ? kinect::CaptureMode::Both
                               : modeIdx == 1 ? kinect::CaptureMode::RgbOnly
                                              : kinect::CaptureMode::IrOnly);
            }
            ImGui::Checkbox("Show RGB panel", &st.showRgb);
            ImGui::Checkbox("Show IR panel", &st.showIr);
            ImGui::Text("video fps: %d", fps);
            if (ImGui::Button("Save RGB frame")) {
                std::string p = "out/rgb_" + timeStamp() + ".bmp";
                setStatus(saveBmp(p, rgbBuf.data(), kPanelW, kPanelH)
                          ? "[save] " + p : "[save] failed: " + p);
            }
            ImGui::SameLine();
            if (ImGui::Button("Save IR frame")) {
                std::string p = "out/ir_" + timeStamp() + ".bmp";
                setStatus(saveBmp(p, irRgb.data(), kPanelW, kPanelH)
                          ? "[save] " + p : "[save] failed: " + p);
            }
        }

        // ---- Depth ----
        if (ImGui::CollapsingHeader("Depth", ImGuiTreeNodeFlags_DefaultOpen)) {
            bool depthOn = st.showDepth;
            if (ImGui::Checkbox("Show depth panel (D)", &depthOn))
                st.showDepth = depthOn;
            bool reg = capture.depthRegistered();
            if (ImGui::Checkbox("RGB-aligned (mm)", &reg))
                capture.setDepthRegistered(reg);
            ImGui::TextWrapped(reg
                ? "Depth is aligned to the RGB camera and reported in millimetres - this is what the 3D scanner consumes."
                : "Raw 11-bit depth codes. Switch on RGB-aligned for scanning / overlay work.");
            {
                const char* cmapModes[] = { "Auto-range (per-frame min/max)", "Manual range" };
                if (ImGui::Combo("Color mapping##dmap", &st.depthColorMode, cmapModes, 2)) {}
                if (st.depthColorMode == 1) {
                    ImGui::SliderFloat("Near (m)", &st.manualNearM, 0.2f, 4.0f, "%.2f");
                    ImGui::SliderFloat("Far (m)", &st.manualFarM, 0.4f, 8.0f, "%.2f");
                    if (st.manualFarM < st.manualNearM + 0.1f) st.manualFarM = st.manualNearM + 0.1f;
                }
            }
            ImGui::SliderFloat("Zoom (inspect close-up detail)", &st.depthZoom, 1.0f, 6.0f, "%.1fx");
            if (dispHiMm > dispLoMm && dispLoMm > 0.0f)
                ImGui::Text("showing %.2f-%.2f m - %d%% valid pixels",
                            dispLoMm / 1000.0f, dispHiMm / 1000.0f, dispValidPct);
            ImGui::TextWrapped(
                "Kinect v1 depth is unreliable below ~0.4 m and mostly invalid below ~0.25 m, "
                "so very close objects appear as dark gaps. Zoom + auto-range let you judge "
                "the detail actually captured on small objects.");
            if (ImGui::Button("Save depth frame")) {
                if (!depthRgbValid) {
                    setStatus("[save] no depth frame yet - enable the depth stream");
                } else {
                    std::string p = "out/depth_" + timeStamp() + ".bmp";
                    setStatus(saveBmp(p, depthRgb.data(), kPanelW, kPanelH)
                              ? "[save] " + p : "[save] failed: " + p);
                }
            }
        }

        // ---- 3D scan ----
        if (ImGui::CollapsingHeader("3D Scan", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (!st.scanning) {
                if (ImGui::Button("Start capture (R)", ImVec2(150, 0))) startScan();
            } else {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.25f, 0.2f, 1.0f));
                if (ImGui::Button("Stop capture (R)", ImVec2(150, 0))) stopScan();
                ImGui::PopStyleColor();
            }
            ImGui::SameLine();
            if (ImGui::Button("Export STL")) exportScan();
            ImGui::SameLine();
            if (ImGui::Button("Export PLY")) exportPly();
            ImGui::SameLine();
            if (ImGui::Button("Clear capture")) {
                scanner.reset();
                setStatus("[scan] capture cleared");
            }
            ImGui::Text("points: %zu", scanner.pointCount());
            ImGui::SameLine();
            ImGui::Text("voxels: %zu", scanner.voxelCount());
            if (ImGui::Checkbox("Smooth depth before fusion", &st.depthSmooth))
                scanner.setSmoothDepth(st.depthSmooth);
            if (ImGui::Checkbox("Show 3D model view (interactive)", &st.showVoxelMap)) {}
            if (scanner.hasCaptureArea()) {
                const auto a = scanner.captureArea();
                ImGui::Text("capture area: %d..%d x %d..%d px", a.x0, a.x1, a.y0, a.y1);
                if (ImGui::Button("Clear capture area")) {
                    scanner.clearCaptureArea();
                    setStatus("[scan] capture area cleared - fusing the full frame");
                }
            } else {
                ImGui::TextDisabled("capture area: full frame");
            }
            if (ImGui::Checkbox("Motion compensation (accelerometer)", &st.motionComp))
                scanner.setMotionCompensation(st.motionComp);
            ImGui::TextWrapped("Start/Stop only pauses the capture - the model is kept, so "
                               "you can scan in several runs. Clear capture wipes it. "
                               "Set a capture area from a YOLO detection to fuse only "
                               "that object. Exports write a binary STL (geometry) "
                               "or PLY (coloured points) to out/.");
        }

        // ---- Motion (accelerometer) ----
        if (ImGui::CollapsingHeader("Motion (accelerometer)")) {
            ImGui::Checkbox("Show motion overlay on depth", &st.motionOverlay);
            const float tilt = imu.tiltFromRestDeg();
            const float vel  = imu.motionDegS();
            ImGui::Text("tilt from rest: %.1f deg", tilt);
            ImGui::Text("motion: %.1f deg/s", vel);
            const float prior = scanner.motionPriorDeg();
            if (prior > 0.5f) {
                ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f),
                    "seeded ICP with %.1f deg of device rotation", prior);
            }
            if (vel > 40.0f) {
                ImGui::TextColored(ImVec4(1.0f, 0.5f, 0.3f, 1.0f),
                    "moving fast - pause capture for best fusion");
            }
            ImGui::TextWrapped("The KXSD9 3-axis accelerometer tracks device tilt "
                               "(gravity direction) while you scan. The rotation "
                               "between depth frames seeds the ICP alignment, so "
                               "the model stays coherent even if the device moves. "
                               "Yaw about the lens axis is not observable without "
                               "a gyroscope.");
        }

        // ---- Gestures ----
        if (ImGui::CollapsingHeader("Gestures", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::Checkbox("Enable gesture tracking", &st.gestureTrack)) {
                if (st.gestureTrack) {
                    gestures.resetBackground();
                    st.showGestureWin = true;   // open the skeleton window too
                }
                setStatus(st.gestureTrack
                              ? "[gestures] tracking on - hold still briefly to learn the background"
                              : "[gestures] tracking off");
            }
            if (st.gestureTrack) {
                if (ImGui::Checkbox("Show gesture window (skeleton overlay)",
                                    &st.showGestureWin)) {}
                if (ImGui::Button("Re-set background")) {
                    gestures.resetBackground();
                    setStatus("[gestures] background cleared");
                }
                const kinect::GestureTracker::Joints& j = gestures.joints();
                ImGui::Text("body: %s    gesture: %s",
                            j.valid ? "detected" : "none",
                            kinect::GestureTracker::gestureName(gestures.gesture()));
                if (j.haveHands)
                    ImGui::Text("hands: L(%.0f,%.0f) %.2fm  R(%.0f,%.0f) %.2fm",
                                j.handLX, j.handLY, j.handDepthL / 1000.0f,
                                j.handRX, j.handRY, j.handDepthR / 1000.0f);
                ImGui::TextWrapped(
                    "Skeleton is derived from depth motion (background subtraction + "
                    "blob clustering) - libfreenect has no ML skeleton API for the v1. "
                    "Best with a static background and a person 0.5-3 m away. "
                    "Recognises wave / push / hand raise. The dedicated Gestures window "
                    "shows the depth feed with the skeleton drawn on top.");
            }
        }

        // ---- Object detection (YOLO) ----
        if (ImGui::CollapsingHeader("Object Detection (YOLO)")) {
            if (ImGui::Checkbox("Enable detection", &st.yoloOn)) {
                if (st.yoloOn && !yolo.loaded()) {
                    std::string err;
                    if (!yolo.load("models/yolo11n.onnx", &err)) {
                        // fall back to a copy next to the executable
                        const std::filesystem::path p =
                            std::filesystem::path(argv[0]).parent_path() /
                            "models/yolo11n.onnx";
                        if (!yolo.load(p.string(), &err)) {
                            char buf[256];
                            std::snprintf(buf, sizeof buf,
                                "[yolo] could not load models/yolo11n.onnx: %s", err.c_str());
                            setStatus(buf);
                            st.yoloOn = false;
                        }
                    }
                }
                setStatus(st.yoloOn ? "[yolo] detection on (models/yolo11n.onnx, 6 Hz)"
                                    : "[yolo] detection off");
            }
            if (st.yoloOn && !yolo.loaded()) {
                ImGui::TextDisabled("model not loaded - see Status");
            } else if (st.yoloOn) {
                if (dets.empty())
                    ImGui::TextDisabled("no detections - point the camera at an object");
                for (size_t i = 0; i < dets.size(); ++i) {
                    ImGui::Text("%s  %.0f%%", dets[i].label.c_str(),
                                dets[i].confidence * 100.0f);
                    ImGui::SameLine();
                    const std::string btnLabel =
                        "Set capture area##det" + std::to_string(i);
                    if (ImGui::SmallButton(btnLabel.c_str())) {
                        kinect::ObjectScanner::CaptureArea a;
                        a.x0 = (int)(dets[i].x * kPanelW);
                        a.y0 = (int)(dets[i].y * kPanelH);
                        a.x1 = (int)((dets[i].x + dets[i].w) * kPanelW);
                        a.y1 = (int)((dets[i].y + dets[i].h) * kPanelH);
                        scanner.setCaptureArea(a);
                        char buf[160];
                        std::snprintf(buf, sizeof buf,
                            "[scan] capture area set to the %s box (%d..%d x %d..%d px)",
                            dets[i].label.c_str(), a.x0, a.x1, a.y0, a.y1);
                        setStatus(buf);
                    }
                }
                ImGui::TextWrapped("Boxes are drawn on the RGB panel. Depth is "
                                   "RGB-aligned during captures, so a box also selects "
                                   "the depth region fused into the 3D model.");
            }
        }

        // ---- Motor ----
        if (ImGui::CollapsingHeader("Motor", ImGuiTreeNodeFlags_DefaultOpen)) {
            const float prevTilt = st.tiltTarget;
            ImGui::SliderFloat("Tilt target (deg)", &st.tiltTarget, -31.0f, 31.0f, "%+.0f");
            if (ImGui::Button("-5 deg")) st.tiltTarget = std::max(-31.0f, st.tiltTarget - 5.0f);
            ImGui::SameLine();
            if (ImGui::Button("+5 deg")) st.tiltTarget = std::min(31.0f, st.tiltTarget + 5.0f);
            ImGui::SameLine();
            if (ImGui::Button("Level (0 deg)")) st.tiltTarget = 0.0f;
            if (st.tiltTarget != prevTilt) capture.setTilt(st.tiltTarget);
            ImGui::Text("current tilt: %+.1f deg", curTilt);

            const char* leds[] = { "Off", "Green", "Red", "Yellow", "Blink green", "Blink red/yellow" };
            if (ImGui::Combo("Status LED##led", &st.ledIndex, leds, 6))
                capture.setLed((kinect::KinectCapture::Led)st.ledIndex);
        }

        // ---- Audio ----
        if (ImGui::CollapsingHeader("Audio", ImGuiTreeNodeFlags_DefaultOpen)) {
            // Device picker
            std::string itemBuf;
            for (const auto& d : micDevices) {
                itemBuf += d.name;
                if (!d.desc.empty()) { itemBuf += " - "; itemBuf += d.desc; }
                itemBuf += '\0';
            }
            if (micDevices.empty()) {
                ImGui::TextDisabled("no ALSA capture devices found");
            } else {
                if (ImGui::Combo("Microphone##dev", &st.audioDeviceIndex,
                                 itemBuf.c_str(), (int)micDevices.size())) {
                    if (mic.isOpen()) { mic.close(); mic.open(micDevices[st.audioDeviceIndex].name); }
                }
            }
            if (ImGui::Checkbox("Enable microphone", &st.audioWanted)) applyAudioWanted();

            if (mic.isOpen()) {
                ImGui::Text("%d channel(s) @ %d Hz", mic.channels(), mic.sampleRate());
                const auto lv = mic.levels();
                for (int c = 0; c < mic.channels() && c < 4; ++c) {
                    char label[16];
                    std::snprintf(label, sizeof(label), "Mic %d##lvl", c + 1);
                    ImGui::ProgressBar(lv[c], ImVec2(-1, 14), label);
                }
                if (mic.isRecording()) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.2f, 0.2f, 1.0f));
                    if (ImGui::Button("Stop recording")) {
                        const std::string p = mic.stopRecording();
                        st.recPath = p;
                        setStatus(p.empty() ? "[audio] stop failed" : "[audio] saved " + p);
                    }
                    ImGui::PopStyleColor();
                } else if (ImGui::Button("Record WAV")) {
                    std::string p = "out/mic_" + timeStamp() + ".wav";
                    std::string err;
                    if (mic.startRecording(p, &err)) setStatus("[audio] recording -> " + p);
                    else setStatus("[audio] " + err);
                }
            } else if (!st.audioWanted) {
                ImGui::TextDisabled("microphone closed");
            }
            if (!mic.lastError().empty() && !mic.isOpen())
                ImGui::TextWrapped("%s", mic.lastError().c_str());
        }

        // ---- Status ----
        if (ImGui::CollapsingHeader("Status")) {
            ImGui::TextWrapped(st.status.empty() ? "(idle)" : st.status.c_str());
            if (!st.recPath.empty()) {
                ImGui::TextWrapped("last recording: %s", st.recPath.c_str());
            }
        }

        ImGui::End();  // console

        // ================================================================
        //  CAMERA PANELS
        // ================================================================
        // Software-renders the scanner's voxel model with the current view
        // rotation: yaw/pitch the points, perspective-project, painter's-algorithm
        // depth-sort, shade near=bright/warm vs far=dim/cool. Throttled rebuild.
        auto buildModelView = [&](uint8_t* dst) {
            const int W = 480, H = 480;
            std::fill(dst, dst + (size_t)W * H * 3, 24);
            const std::vector<kinect::ObjectScanner::Voxel> vox = scanner.voxels();
            if (vox.empty()) return;
            int xmin = 1 << 30, xmax = -(1 << 30), ymin = 1 << 30, ymax = -(1 << 30),
                zmin = 1 << 30, zmax = -(1 << 30);
            for (const auto& v : vox) {
                xmin = std::min(xmin, v.x); xmax = std::max(xmax, v.x);
                ymin = std::min(ymin, v.y); ymax = std::max(ymax, v.y);
                zmin = std::min(zmin, v.z); zmax = std::max(zmax, v.z);
            }
            // Centred world coordinates in metres (voxels are 4 mm).
            const float cxm = (xmin + xmax) * 0.5f * 0.004f;
            const float cym = (ymin + ymax) * 0.5f * 0.004f;
            const float czm = (zmin + zmax) * 0.5f * 0.004f;
            const float extent = 0.5f * std::max(
                { (float)(xmax - xmin), (float)(ymax - ymin), (float)(zmax - zmin) }) * 0.004f;
            const float radius = std::max(0.05f, extent * 1.4f);
            const float cyw = std::cos(st.viewYaw), syw = std::sin(st.viewYaw);
            const float cpit = std::cos(st.viewPitch), spit = std::sin(st.viewPitch);
            const float dist = radius * 3.0f;               // camera distance (m)
            const float focal = 0.46f * W * st.viewZoom;    // perspective focal (px)
            struct P { float sx, syv, depth; uint8_t r, g, b; };
            std::vector<P> proj;
            proj.reserve(vox.size());
            for (const auto& v : vox) {
                const float x = v.x * 0.004f - cxm;
                const float y = v.y * 0.004f - cym;
                const float z = v.z * 0.004f - czm;
                const float x1 = x * cyw + z * syw;         // yaw about Y
                const float z1 = -x * syw + z * cyw;
                const float y2 = y * cpit - z1 * spit;      // pitch about X
                const float z2 = y * spit + z1 * cpit;
                const float depth = z2 + dist;
                if (depth < 0.05f) continue;
                const float sx = W * 0.5f + focal * x1 / depth;
                const float syv = H * 0.5f + focal * y2 / depth;
                if (sx < -4.0f || sx > (float)W + 4.0f ||
                    syv < -4.0f || syv > (float)H + 4.0f) continue;
                const float t = std::max(0.0f,
                    std::min(1.0f, (radius - z2) / (2.0f * radius)));   // 1 = near
                // Shaded colour: real RGB when the voxel captured colour
                // (VoxelHashing-style colour fusion), else depth-based shading.
                const float lum = 0.35f + 0.65f * t;
                if (v.hasColor) {
                    proj.push_back(P{ sx, syv, depth,
                        (uint8_t)(v.r * lum), (uint8_t)(v.g * lum), (uint8_t)(v.b * lum) });
                } else {
                    proj.push_back(P{ sx, syv, depth,
                        (uint8_t)(50.0f + 205.0f * t),
                        (uint8_t)(70.0f + 120.0f * t),
                        (uint8_t)(150.0f - 90.0f * t) });
                }
            }
            std::sort(proj.begin(), proj.end(),
                      [](const P& a, const P& b) { return a.depth > b.depth; });
            const int dot = vox.size() > 30000 ? 1 : 2;
            for (const auto& p : proj) {
                for (int dy = 0; dy < dot; ++dy)
                    for (int dx = 0; dx < dot; ++dx) {
                        const int px = (int)p.sx + dx, py = (int)p.syv + dy;
                        if (px < 0 || py < 0 || px >= W || py >= H) continue;
                        uint8_t* q = dst + ((size_t)py * W + px) * 3;
                        q[0] = p.r; q[1] = p.g; q[2] = p.b;
                    }
            }
        };

        // Maps skeleton joints (full-res depth pixels) onto the on-screen
        // depth panel, accounting for the zoom crop.
        auto jointToScreen = [&](const ImVec2& org, const ImVec2& sz,
                                 const ImVec2& u0, const ImVec2& u1, float px, float py) {
            const float fx = (px / (float)kPanelW - u0.x) / (u1.x - u0.x);
            const float fy = (py / (float)kPanelH - u0.y) / (u1.y - u0.y);
            return ImVec2(org.x + fx * sz.x, org.y + fy * sz.y);
        };
        auto drawSkeleton = [&](ImDrawList* dl, ImVec2 org, ImVec2 sz,
                                ImVec2 u0, ImVec2 u1) {
            const kinect::GestureTracker::Joints& j = gestures.joints();
            if (!j.valid) return;
            const ImU32 col = IM_COL32(80, 255, 120, 220);
            const ImU32 handCol = IM_COL32(255, 220, 80, 235);
            auto P = [&](float x, float y) { return jointToScreen(org, sz, u0, u1, x, y); };
            const ImVec2 head = P(j.headX, j.headY), torso = P(j.torsoX, j.torsoY);
            dl->AddCircle(head, 14.0f, col, 20, 2.0f);
            dl->AddLine(head, torso, col, 3.0f);
            if (j.haveHands) {
                if (j.handLX > 0) {
                    const ImVec2 hl = P(j.handLX, j.handLY);
                    dl->AddLine(torso, hl, col, 2.5f);
                    // Confidence-scaled hand dots (kinect-skeleton style).
                    const float rc = 4.0f + 4.0f * std::min(1.0f, j.handConfL);
                    const ImU32 hc = IM_COL32(255, 220, 80,
                        (int)(120.0f + 115.0f * std::min(1.0f, j.handConfL)));
                    dl->AddCircleFilled(hl, rc, hc);
                }
                if (j.handRX > 0) {
                    const ImVec2 hr = P(j.handRX, j.handRY);
                    dl->AddLine(torso, hr, col, 2.5f);
                    const float rc = 4.0f + 4.0f * std::min(1.0f, j.handConfR);
                    const ImU32 hc = IM_COL32(255, 220, 80,
                        (int)(120.0f + 115.0f * std::min(1.0f, j.handConfR)));
                    dl->AddCircleFilled(hr, rc, hc);
                }
            }
        };

        using OverlayFn = std::function<void(ImDrawList*, ImVec2, ImVec2, ImVec2, ImVec2)>;
        auto cameraWindow = [&](const char* title, SDL_Texture* tex, bool* visible,
                                const char* subtitle, ImVec2 firstPos, float zoom = 1.0f,
                                OverlayFn overlay = nullptr) {
            if (!*visible || !tex) return;
            ImGui::SetNextWindowPos(firstPos, ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2((float)kPanelW + 16, (float)kPanelH + 52),
                                     ImGuiCond_FirstUseEver);
            if (ImGui::Begin(title, visible)) {
                ImGui::TextDisabled("%s", subtitle);
                // The video tracks the window size, keeping the 4:3 aspect.
                const ImVec2 avail = ImGui::GetContentRegionAvail();
                const float aspect = (float)kPanelW / (float)kPanelH;
                ImVec2 imgSize(avail.x, avail.x / aspect);
                if (imgSize.y > avail.y) { imgSize.y = avail.y; imgSize.x = avail.y * aspect; }
                const ImVec2 imgPos = ImGui::GetCursorScreenPos();
                ImVec2 uv0(0.0f, 0.0f), uv1(1.0f, 1.0f);
                if (zoom > 1.001f) {  // centred crop = digital zoom for close inspection
                    const float pad = (1.0f - 1.0f / zoom) * 0.5f;
                    uv0 = ImVec2(pad, pad);
                    uv1 = ImVec2(1.0f - pad, 1.0f - pad);
                }
                ImGui::Image((ImTextureID)(intptr_t)tex, imgSize, uv0, uv1);
                if (overlay) overlay(ImGui::GetWindowDrawList(), imgPos, imgSize, uv0, uv1);
                if (!strcmp(title, "Depth")) {
                    // colour-scale legend under the heatmap
                    ImDrawList* dl = ImGui::GetWindowDrawList();
                    ImVec2 p = ImGui::GetCursorScreenPos();
                    const float barH = 10.0f;
                    const float step = imgSize.x / 200.0f;
                    for (int i = 0; i < 200; ++i) {
                        int idx = i * 2047 / 199;
                        dl->AddRectFilled(
                            ImVec2(p.x + i * step, p.y),
                            ImVec2(p.x + i * step + step + 0.5f, p.y + barH),
                            IM_COL32(depthLut[idx*3], depthLut[idx*3+1], depthLut[idx*3+2], 255));
                    }
                    char loTxt[24], hiTxt[24];
                    std::snprintf(loTxt, sizeof loTxt, "%.2f m",
                                  dispLoMm > 0.0f ? dispLoMm / 1000.0f : 0.3f);
                    std::snprintf(hiTxt, sizeof hiTxt, "%.2f m",
                                  dispHiMm > 0.0f ? dispHiMm / 1000.0f : 4.0f);
                    dl->AddText(ImVec2(p.x, p.y + barH + 2), IM_COL32(180,180,180,255), loTxt);
                    dl->AddText(ImVec2(p.x + imgSize.x - 70, p.y + barH + 2), IM_COL32(180,180,180,255), hiTxt);
                    ImGui::Dummy(ImVec2(imgSize.x, barH + 18));
                }
            }
            ImGui::End();
        };

        cameraWindow("RGB Camera", rgbTex, &st.showRgb,
                     "640x480 - color camera (shares the sensor with IR)",
                     ImVec2(kConsoleW + 24, 8), 1.0f,
                     [&](ImDrawList* dl, ImVec2 org, ImVec2 sz, ImVec2, ImVec2) {
                         // YOLO detection boxes + labels
                         for (const auto& d : dets) {
                             const ImVec2 p0(org.x + d.x * sz.x, org.y + d.y * sz.y);
                             const ImVec2 p1(org.x + (d.x + d.w) * sz.x,
                                             org.y + (d.y + d.h) * sz.y);
                             dl->AddRect(p0, p1, IM_COL32(80, 220, 255, 230), 0.0f, 0, 2.0f);
                             char lbl[64];
                             std::snprintf(lbl, sizeof lbl, "%s %.0f%%",
                                           d.label.c_str(), d.confidence * 100.0f);
                             dl->AddText(ImVec2(p0.x + 2.0f, p0.y - 17.0f),
                                         IM_COL32(80, 220, 255, 255), lbl);
                         }
                     });
        cameraWindow("IR Camera", irTex, &st.showIr,
                     "640x480 - near-infrared, works in the dark",
                     ImVec2(kConsoleW + 24 + kPanelW + 24, 8));
        cameraWindow("Depth", depthTex, &st.showDepth,
                     st.scanning ? "registered depth (mm) - SCANNING"
                                 : "heatmap: red = near, blue = far",
                     ImVec2(kConsoleW + 24, (float)kPanelH + 68), st.depthZoom,
                     [&](ImDrawList* dl, ImVec2 org, ImVec2 sz, ImVec2 u0, ImVec2 u1) {
                         if (st.gestureTrack) drawSkeleton(dl, org, sz, u0, u1);
                         if (st.motionOverlay) {
                             char mbuf[96];
                             std::snprintf(mbuf, sizeof mbuf,
                                 "tilt %.1f deg | %.0f deg/s",
                                 imu.tiltFromRestDeg(), imu.motionDegS());
                             const ImU32 mcol = imu.motionDegS() > 40.0f
                                 ? IM_COL32(255, 130, 80, 255)
                                 : IM_COL32(140, 230, 255, 220);
                             dl->AddText(ImVec2(org.x + 8.0f, org.y + 8.0f), mcol, mbuf);
                         }
                         if (scanner.hasCaptureArea()) {
                             const auto a = scanner.captureArea();
                             const ImVec2 p0 = jointToScreen(org, sz, u0, u1,
                                                             (float)a.x0, (float)a.y0);
                             const ImVec2 p1 = jointToScreen(org, sz, u0, u1,
                                                             (float)(a.x1 + 1),
                                                             (float)(a.y1 + 1));
                             dl->AddRect(p0, p1, IM_COL32(255, 220, 60, 230), 0.0f, 0, 2.0f);
                         }
                     });

        // Dedicated gesture window: depth feed + skeleton overlay, independent
        // of the Depth panel (the user's complaint: no window showed it).
        cameraWindow("Gestures", depthTex, &st.showGestureWin,
                     "depth feed + skeleton overlay - gesture tracking",
                     ImVec2(kConsoleW + 24 + kPanelW + 24, (float)kPanelH + 68), 1.0f,
                     [&](ImDrawList* dl, ImVec2 org, ImVec2 sz, ImVec2 u0, ImVec2 u1) {
                         if (st.gestureTrack) drawSkeleton(dl, org, sz, u0, u1);
                     });

        // ---- 3D model view (interactive: drag = rotate, scroll = zoom) ----
        if (st.showVoxelMap && voxelTex) {
            const uint32_t vt = SDL_GetTicks();
            const bool viewChanged = st.viewYaw != lastViewYaw ||
                                     st.viewPitch != lastViewPitch ||
                                     st.viewZoom != lastViewZoom;
            if (scanner.voxelCount() != lastVoxelCount || viewChanged ||
                vt - lastVoxelBuild > 400) {
                buildModelView(voxelRgb.data());
                lastVoxelCount = scanner.voxelCount();
                lastViewYaw = st.viewYaw;
                lastViewPitch = st.viewPitch;
                lastViewZoom = st.viewZoom;
                lastVoxelBuild = vt;
                SDL_UpdateTexture(voxelTex, nullptr, voxelRgb.data(), 480 * 3);
            }
            ImGui::SetNextWindowPos(
                ImVec2(kConsoleW + 24 + 2 * (kPanelW + 32), 8), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(520, 560), ImGuiCond_FirstUseEver);
            // Pinned: the window itself can't be dragged, so left-drag inside it
            // only rotates the model. Unpin to reposition the window.
            const ImGuiWindowFlags mvFlags =
                st.pinModelView ? ImGuiWindowFlags_NoMove : ImGuiWindowFlags(0);
            if (ImGui::Begin("3D Model View", &st.showVoxelMap, mvFlags)) {
                ImGui::TextDisabled("drag: rotate - scroll: zoom - %zu voxels",
                                    scanner.voxelCount());
                ImGui::SameLine(ImGui::GetContentRegionAvail().x - 54.0f);
                ImGui::Checkbox("Pin", &st.pinModelView);
                // Left-drag rotates; wheel (queued from the event loop) zooms.
                if (ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByPopup)) {
                    if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
                        const ImVec2 mp = ImGui::GetMousePos();
                        if (dragPrev.x >= 0.0f) {
                            st.viewYaw += (mp.x - dragPrev.x) * 0.01f;
                            st.viewPitch = std::max(-1.5f, std::min(1.5f,
                                st.viewPitch - (mp.y - dragPrev.y) * 0.01f));
                        }
                        dragPrev = mp;
                    } else {
                        dragPrev = ImVec2(-1.0f, -1.0f);
                    }
                    if (wheelDelta != 0) {
                        st.viewZoom = std::max(0.25f, std::min(4.0f,
                            st.viewZoom * (1.0f + 0.12f * (float)wheelDelta)));
                        wheelDelta = 0;
                    }
                }
                const ImVec2 avail = ImGui::GetContentRegionAvail();
                const float side = std::max(50.0f, std::min(avail.x, avail.y));
                ImGui::Image((ImTextureID)(intptr_t)voxelTex, ImVec2(side, side));
                if (scanner.voxelCount() == 0)
                    ImGui::TextDisabled("no model yet - start a capture first");
                ImGui::End();
            }
            wheelDelta = 0;   // consumed or dropped for this frame
        }

        // ---- render ----
        ImGui::Render();
        // The SDLRenderer2 backend never clears the target; without this, frames
        // smear and dragging a window leaves ghosts of every previous frame.
        SDL_SetRenderDrawColor(renderer, 24, 24, 28, 255);
        SDL_RenderClear(renderer);
        ImGui_ImplSDLRenderer2_RenderDrawData(ImGui::GetDrawData(), renderer);
        SDL_RenderPresent(renderer);

        // ---- fps / title / smoke test ----
        Uint32 t = SDL_GetTicks();
        if (t - lastFpsTick >= 1000) {
            fps = framesThisSecond;
            framesThisSecond = 0;
            lastFpsTick = t;
            updateTitle();
        }
        if (smokeFrames > 0 && ++frameCount >= smokeFrames) quit = true;
    }

    // ---- shutdown ----
    if (st.scanning) stopScan();
    if (mic.isRecording()) mic.stopRecording();
    mic.close();
    capture.stop();
    if (smokeFrames > 0)
        std::fprintf(stderr, "[smoke] captured %d frames (last video fps: %d)\n",
                     frameCount, fps);

    ImGui_ImplSDLRenderer2_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();
    if (rgbTex) SDL_DestroyTexture(rgbTex);
    if (irTex) SDL_DestroyTexture(irTex);
    if (depthTex) SDL_DestroyTexture(depthTex);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}
