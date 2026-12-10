// mic.hpp
//
// Microphone array capture for the Kinect v1 (4-ch USB audio, 16 kHz) via
// ALSA. On Linux the kernel snd-usb-audio driver normally owns the mic
// interface, so the app reads through ALSA rather than libusb.
//
// The interface is deliberately tiny:
//   listCaptureDevices()            - enumerate ALSA capture PCM devices
//   MicRecorder::open(name)/close() - connect/disconnect + capture thread
//   MicRecorder::levels()           - per-mic smoothed RMS (0..1) for meters
//   MicRecorder::startRecording(path) / stopRecording() - write a 16-bit WAV
//
// The capture thread owns the ALSA handle and the WAV file; everything it
// exposes to the UI thread is atomics or mutex-protected.

#pragma once

#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kinect {

struct MicDeviceInfo {
    std::string name;  // ALSA device name, usable with snd_pcm_open (e.g. "plughw:1,0")
    std::string desc;  // human-readable description from the ALSA hints (may be empty)
};

// Enumerates capture-capable PCM devices. Skips "null" devices and
// duplicates. Cheap enough to call once at startup.
std::vector<MicDeviceInfo> listCaptureDevices();

class MicRecorder {
public:
    MicRecorder() = default;
    ~MicRecorder();
    MicRecorder(const MicRecorder&) = delete;
    MicRecorder& operator=(const MicRecorder&) = delete;

    // Opens `deviceName` (as returned by listCaptureDevices) and starts the
    // capture thread. Tries 4/2/1 channels at 16k/48k/44.1k Hz, S32 or S16.
    // On failure returns false; lastError() explains why.
    bool open(const std::string& deviceName);
    void close();
    bool isOpen() const { return open_.load(); }

    // Smoothed per-mic RMS level, 0..1 (entries beyond channels() are 0).
    std::array<float, 4> levels() const;
    int  channels() const { return channels_; }
    int  sampleRate() const { return sampleRate_; }

    // Records interleaved mic samples to a 16-bit PCM WAV file until
    // stopRecording() finalizes it. Returns the path from stopRecording().
    bool startRecording(const std::string& path, std::string* err = nullptr);
    std::string stopRecording();  // returns the written path, or "" if not recording

    bool isRecording() const { return recording_.load(); }
    const std::string& lastError() const { return lastError_; }

private:
    void run();  // capture thread: reads ALSA, updates levels, writes WAV

    std::atomic<bool> open_{false};
    std::atomic<bool> quit_{false};
    std::atomic<bool> recording_{false};   // user asked to record
    std::atomic<bool> recActive_{false};  // capture thread has the WAV file open
    std::thread thread_;

    void* pcm_ = nullptr;  // snd_pcm_t* (kept opaque so this header needs no ALSA)
    int   channels_ = 0;
    int   sampleRate_ = 0;

    std::array<float, 4> levels_{};
    mutable std::mutex levelMtx_;
    std::string lastError_;

    // Recording sink - only touched by the capture thread, except recPath_
    // which is set before recording_ flips true.
    std::string recPath_;
    void* recFile_ = nullptr;  // FILE*
    long  recFrames_ = 0;
};

} // namespace kinect
