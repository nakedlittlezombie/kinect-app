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
    bool showVoxelMap = false;       // top-down voxel occupancy view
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
                                              SDL_TEXTUREACCESS_STREAMING, 320, 320);

    // ---- scratch buffers ----------------------------------------------------
    std::vector<uint8_t> rgbBuf((size_t)kPanelW * kPanelH * 3);
    std::vector<uint8_t> irGray((size_t)kPanelW * kPanelH);
    std::vector<uint8_t> irRgb((size_t)kPanelW * kPanelH * 3);
    std::vector<uint16_t> depthRaw(kinect::kDepthPixels);
    std::vector<uint8_t> depthRgb((size_t)kPanelW * kPanelH * 3);
    std::vector<uint8_t> depthLut;
    buildDepthLut(depthLut);
    bool depthRgbValid = false;
    std::vector<float> depthMm((size_t)kPanelW * kPanelH);  // scratch: per-pixel distance (mm)
    float dispLoMm = 0.0f, dispHiMm = 0.0f;                 // current colour mapping range
    int dispValidPct = 0;                                    // % of pixels with valid depth
    std::vector<uint8_t> voxelRgb(320 * 320 * 3);           // top-down voxel map raster
    size_t lastVoxelCount = 0;
    uint32_t lastVoxelBuild = 0;

    // ---- scanner ------------------------------------------------------------
    kinect::ObjectScanner scanner;
    kinect::GestureTracker gestures;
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

    auto startScan = [&]() {
        if (st.scanning) return;
        scanner.reset();
        capture.setDepthEnabled(true);
        capture.setDepthRegistered(true);   // mm, RGB-aligned
        st.showDepth = true;
        st.scanning = true;
        setStatus("[scan] started - rotate/move the object slowly");
    };
    auto stopScan = [&]() {
        if (!st.scanning) return;
        st.scanning = false;
        capture.setDepthRegistered(false);  // back to raw codes
        exportScan();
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

        // ---- pull frames, update textures ----
        const kinect::CaptureMode m = capture.mode();
        if (m != kinect::CaptureMode::IrOnly && rgbTex &&
            capture.takeLatestRgb(rgbBuf.data())) {
            SDL_UpdateTexture(rgbTex, nullptr, rgbBuf.data(), kPanelW * 3);
            ++framesThisSecond;
        }
        if (m != kinect::CaptureMode::RgbOnly && irTex &&
            capture.takeLatestIr(irGray.data())) {
            grayToRgb24(irGray.data(), irRgb.data(), (size_t)kPanelW * kPanelH);
            SDL_UpdateTexture(irTex, nullptr, irRgb.data(), kPanelW * 3);
            ++framesThisSecond;
        }
        if (st.showDepth || st.scanning) {
            if (capture.takeLatestDepth(depthRaw.data())) {
                if (st.scanning) scanner.addFrame(depthRaw.data());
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
                if (ImGui::Button("Start scan (R)", ImVec2(150, 0))) startScan();
            } else {
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.25f, 0.2f, 1.0f));
                if (ImGui::Button("Stop + export STL (R)", ImVec2(150, 0))) stopScan();
                ImGui::PopStyleColor();
            }
            ImGui::SameLine();
            if (ImGui::Button("Export STL now") && !st.scanning) exportScan();
            if (ImGui::Button("Reset model")) { scanner.reset(); setStatus("[scan] model reset"); }
            ImGui::Text("points: %zu", scanner.pointCount());
            ImGui::SameLine();
            ImGui::Text("voxels: %zu", scanner.voxelCount());
            if (ImGui::Checkbox("Show voxel map (top-down)", &st.showVoxelMap)) {}
            ImGui::TextWrapped("Rotate or move the object slowly while scanning; "
                               "the result is written to out/ as a binary STL.");
        }

        // ---- Gestures ----
        if (ImGui::CollapsingHeader("Gestures", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::Checkbox("Enable gesture tracking", &st.gestureTrack)) {
                if (st.gestureTrack) gestures.resetBackground();
                setStatus(st.gestureTrack
                              ? "[gestures] tracking on - hold still briefly to learn the background"
                              : "[gestures] tracking off");
            }
            if (st.gestureTrack) {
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
                    "Recognises wave / push / hand raise; the overlay is drawn on the "
                    "depth panel (enable it under Cameras if it is hidden).");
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
        // Rasterises the scanner's occupied voxel grid into a top-down image.
        // World y is DOWN in the scanner's frame, so brightness = height above
        // the lowest return.
        auto buildVoxelMap = [&](uint8_t* dst) {
            const int W = 320, H = 320;
            std::fill(dst, dst + (size_t)W * H * 3, 0);
            const std::vector<kinect::ObjectScanner::Voxel> vox = scanner.voxels();
            if (vox.empty()) return;
            int xmin = 1 << 30, xmax = -(1 << 30), zmin = 1 << 30, zmax = -(1 << 30);
            int ymin = 1 << 30, ymax = -(1 << 30);
            for (const auto& v : vox) {
                xmin = std::min(xmin, v.x); xmax = std::max(xmax, v.x);
                zmin = std::min(zmin, v.z); zmax = std::max(zmax, v.z);
                ymin = std::min(ymin, v.y); ymax = std::max(ymax, v.y);
            }
            const float sx = std::max(1, xmax - xmin);
            const float sz = std::max(1, zmax - zmin);
            const float sy = std::max(1, ymax - ymin);
            for (const auto& v : vox) {
                const int u = (int)((v.x - xmin) / (float)sx * (W - 1));
                const int w = (int)((v.z - zmin) / (float)sz * (H - 1));
                const float t = (float)(v.y - ymin) / sy;   // 0 = highest, 1 = lowest
                const uint8_t r = (uint8_t)(255.0f * std::min(1.0f, (1.0f - t) * 1.6f));
                const uint8_t g = (uint8_t)(60.0f + 195.0f * (1.0f - t));
                const uint8_t b = (uint8_t)(40.0f + 120.0f * t);
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx) {
                        const int uu = u + dx, vv = w + dy;
                        if (uu >= W || vv >= H) continue;
                        uint8_t* q = dst + ((size_t)vv * W + uu) * 3;
                        q[0] = r; q[1] = g; q[2] = b;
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
                    dl->AddCircleFilled(hl, 6.0f, handCol);
                }
                if (j.handRX > 0) {
                    const ImVec2 hr = P(j.handRX, j.handRY);
                    dl->AddLine(torso, hr, col, 2.5f);
                    dl->AddCircleFilled(hr, 6.0f, handCol);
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
                     ImVec2(kConsoleW + 24, 8));
        cameraWindow("IR Camera", irTex, &st.showIr,
                     "640x480 - near-infrared, works in the dark",
                     ImVec2(kConsoleW + 24 + kPanelW + 24, 8));
        cameraWindow("Depth", depthTex, &st.showDepth,
                     st.scanning ? "registered depth (mm) - SCANNING"
                                 : "heatmap: red = near, blue = far",
                     ImVec2(kConsoleW + 24, (float)kPanelH + 68), st.depthZoom,
                     [&](ImDrawList* dl, ImVec2 org, ImVec2 sz, ImVec2 u0, ImVec2 u1) {
                         if (st.gestureTrack) drawSkeleton(dl, org, sz, u0, u1);
                     });

        // ---- Voxel map (top-down occupancy of the scanned model) ----
        if (st.showVoxelMap && voxelTex) {
            const uint32_t vt = SDL_GetTicks();
            if (scanner.voxelCount() != lastVoxelCount || vt - lastVoxelBuild > 300) {
                buildVoxelMap(voxelRgb.data());
                lastVoxelCount = scanner.voxelCount();
                lastVoxelBuild = vt;
                SDL_UpdateTexture(voxelTex, nullptr, voxelRgb.data(), 320 * 3);
            }
            ImGui::SetNextWindowPos(
                ImVec2(kConsoleW + 24 + 2 * (kPanelW + 32), 8), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(376, 440), ImGuiCond_FirstUseEver);
            if (ImGui::Begin("Voxel Map", &st.showVoxelMap)) {
                ImGui::TextDisabled("top-down: X right, Z down - brighter = higher");
                const float side = ImGui::GetContentRegionAvail().x;
                ImGui::Image((ImTextureID)(intptr_t)voxelTex, ImVec2(side, side));
                if (scanner.voxelCount() == 0)
                    ImGui::TextDisabled("no model yet - start a 3D scan first");
                else
                    ImGui::Text("%zu voxels", scanner.voxelCount());
                ImGui::End();
            }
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
