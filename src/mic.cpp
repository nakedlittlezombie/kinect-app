// mic.cpp - ALSA-backed Kinect microphone capture.

#include "mic.hpp"

#include <alsa/asoundlib.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>

namespace kinect {
namespace {

// Capture configurations tried in order by MicRecorder::open(): the Kinect
// mic array is 4ch/32-bit/16 kHz, but fall back gracefully for other mics.
struct Candidate { int channels; int rate; };
const Candidate kCandidates[] = {
    {4, 16000}, {2, 16000}, {4, 48000}, {2, 48000}, {2, 44100}, {1, 48000}, {1, 16000},
};

constexpr int kReadFrames = 512;     // frames per snd_pcm_readi call
constexpr int kLevelFrames = 256;    // frames between level-meter updates
constexpr float kLevelGain = 5.0f;   // RMS -> meter scaling
constexpr float kNoiseFloor = 0.004f;

std::string alsaErr(int err) {
    const char* s = snd_strerror(err);
    return s ? s : "ALSA error";
}

void writeLe16(std::FILE* f, uint16_t v) {
    uint8_t b[2] = { (uint8_t)(v & 0xFF), (uint8_t)(v >> 8) };
    std::fwrite(b, 1, 2, f);
}
void writeLe32(std::FILE* f, uint32_t v) {
    uint8_t b[4] = { (uint8_t)(v & 0xFF), (uint8_t)(v >> 8),
                     (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
    std::fwrite(b, 1, 4, f);
}

// Writes a placeholder 44-byte WAV header (sizes patched at finalize).
void writeWavHeader(std::FILE* f, int channels, int rate) {
    std::fwrite("RIFF", 1, 4, f);
    writeLe32(f, 0);                       // file size - 8 (patched later)
    std::fwrite("WAVEfmt ", 1, 8, f);
    writeLe32(f, 16);                     // fmt chunk size
    writeLe16(f, 1);                      // PCM
    writeLe16(f, (uint16_t)channels);
    writeLe32(f, (uint32_t)rate);
    writeLe32(f, (uint32_t)(rate * channels * 2));  // byte rate
    writeLe16(f, (uint16_t)(channels * 2));         // block align
    writeLe16(f, 16);                     // bits per sample
    std::fwrite("data", 1, 4, f);
    writeLe32(f, 0);                      // data size (patched later)
}

void patchWavSizes(std::FILE* f, long dataBytes) {
    std::fseek(f, 4, SEEK_SET);
    writeLe32(f, (uint32_t)(36 + dataBytes));
    std::fseek(f, 40, SEEK_SET);
    writeLe32(f, (uint32_t)dataBytes);
}

} // namespace

std::vector<MicDeviceInfo> listCaptureDevices() {
    std::vector<MicDeviceInfo> out;
    void** hints = nullptr;
    if (snd_device_name_hint(-1, "pcm", &hints) < 0) return out;

    for (void** h = hints; *h != nullptr; ++h) {
        char* name = snd_device_name_get_hint(*h, "NAME");
        char* iocb = snd_device_name_get_hint(*h, "IOCB");
        char* desc = snd_device_name_get_hint(*h, "DESC");
        if (name) {
            std::string n(name);
            // Skip the virtual null sink and duplicates (several hints can
            // point at the same PCM device).
            bool dup = false;
            for (const auto& d : out) if (d.name == n) dup = true;
            // Probe: keep only devices that actually open for capture, so
            // output-only entries never show up in the UI dropdown.
            bool captures = false;
            if (!dup && n != "null") {
                snd_pcm_t* probe = nullptr;
                if (snd_pcm_open(&probe, n.c_str(), SND_PCM_STREAM_CAPTURE, 0) >= 0) {
                    captures = true;
                    snd_pcm_close(probe);
                }
            }
            if (captures) {
                MicDeviceInfo info;
                info.name = n;
                info.desc = desc ? desc : (iocb ? iocb : "");
                out.push_back(info);
            }
        }
        std::free(name);
        std::free(iocb);
        std::free(desc);
    }
    snd_device_name_free_hint(hints);
    return out;
}

MicRecorder::~MicRecorder() { close(); }

bool MicRecorder::open(const std::string& deviceName) {
    close();

    snd_pcm_t* pcm = nullptr;
    int err = snd_pcm_open(&pcm, deviceName.c_str(), SND_PCM_STREAM_CAPTURE, 0);
    if (err < 0) {
        lastError_ = "snd_pcm_open('" + deviceName + "'): " + alsaErr(err);
        return false;
    }

    snd_pcm_hw_params_t* hp = nullptr;
    snd_pcm_hw_params_malloc(&hp);
    snd_pcm_uframes_t periodFrames = kReadFrames;
    bool ok = false;

    for (const Candidate& c : kCandidates) {
        snd_pcm_hw_params_any(pcm, hp);
        snd_pcm_hw_params_set_access(pcm, hp, SND_PCM_ACCESS_RW_INTERLEAVED);

        for (snd_pcm_format_t fmt : {SND_PCM_FORMAT_S32_LE, SND_PCM_FORMAT_S16_LE}) {
            snd_pcm_hw_params_set_format(pcm, hp, fmt);
            snd_pcm_hw_params_set_channels(pcm, hp, c.channels);
            unsigned rate = (unsigned)c.rate;
            snd_pcm_hw_params_set_rate_near(pcm, hp, &rate, nullptr);
            if (snd_pcm_hw_params(pcm, hp) == 0) { ok = true; break; }
        }
        if (ok) break;
    }
    if (!ok) {
        lastError_ = "no supported capture configuration for '" + deviceName + "'";
        snd_pcm_close(pcm);
        snd_pcm_hw_params_free(hp);
        return false;
    }

    // Start streaming as soon as a full read block is available so the
    // level meter reacts quickly.
    snd_pcm_sw_params_t* sp = nullptr;
    snd_pcm_sw_params_malloc(&sp);
    snd_pcm_sw_params_current(pcm, sp);
    snd_pcm_sw_params_set_start_threshold(pcm, sp, periodFrames);
    snd_pcm_sw_params_set_avail_min(pcm, sp, periodFrames);
    snd_pcm_sw_params(pcm, sp);
    snd_pcm_sw_params_free(sp);

    snd_pcm_hw_params_free(hp);
    const int prepErr = snd_pcm_prepare(pcm);
    if (prepErr < 0) {
        lastError_ = std::string("snd_pcm_prepare: ") + alsaErr(prepErr);
        snd_pcm_close(pcm);
        return false;
    }

    snd_pcm_hw_params_t* actual = nullptr;
    snd_pcm_hw_params_malloc(&actual);
    snd_pcm_hw_params_current(pcm, actual);
    unsigned ch = 0;
    snd_pcm_hw_params_get_channels(actual, &ch);
    channels_ = (int)ch;
    unsigned rate = 0;
    snd_pcm_hw_params_get_rate(actual, &rate, nullptr);
    sampleRate_ = (int)rate;
    snd_pcm_hw_params_free(actual);

    pcm_ = pcm;
    quit_ = false;
    levels_.fill(0.0f);
    lastError_.clear();
    open_ = true;
    thread_ = std::thread(&MicRecorder::run, this);
    return true;
}

void MicRecorder::close() {
    if (!open_.exchange(false)) {
        if (thread_.joinable()) thread_.join();
        return;
    }
    quit_ = true;
    if (thread_.joinable()) thread_.join();
    if (pcm_) {
        if (recFile_) {  // recording still active at close time
            patchWavSizes((std::FILE*)recFile_, recFrames_ * channels_ * 2);
            std::fclose((std::FILE*)recFile_);
            recFile_ = nullptr;
        }
        snd_pcm_drop((snd_pcm_t*)pcm_);
        snd_pcm_close((snd_pcm_t*)pcm_);
        pcm_ = nullptr;
    }
    channels_ = sampleRate_ = 0;
    levels_.fill(0.0f);
}

std::array<float, 4> MicRecorder::levels() const {
    std::lock_guard<std::mutex> lk(levelMtx_);
    return levels_;
}

bool MicRecorder::startRecording(const std::string& path, std::string* err) {
    if (!open_) {
        if (err) *err = "microphone is not open";
        return false;
    }
    if (recording_) return true;
    recPath_ = path;
    recFrames_ = 0;
    recording_ = true;   // the capture thread opens the file on its next pass
    return true;
}

std::string MicRecorder::stopRecording() {
    if (!recording_.exchange(false)) return "";
    // Wait (briefly) for the capture thread to finalize the WAV file.
    for (int i = 0; i < 100 && recActive_.load(); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::string path = recPath_;
    recPath_.clear();
    return path;
}

void MicRecorder::run() {
    snd_pcm_t* pcm = (snd_pcm_t*)pcm_;
    std::vector<int32_t> buf((size_t)kReadFrames * channels_);
    std::vector<int16_t> pcm16;
    std::array<double, 4> sq{};
    long sqFrames = 0;
    std::array<float, 4> meter{};

    while (!quit_.load()) {
        // Open/finish the WAV file as recording requests change.
        if (recording_.load() && !recFile_ && !recPath_.empty()) {
            recFile_ = std::fopen(recPath_.c_str(), "wb");
            if (recFile_) {
                writeWavHeader((std::FILE*)recFile_, channels_, sampleRate_);
                recFrames_ = 0;
                recActive_ = true;
            }
        }
        if (!recording_.load() && recFile_) {
            patchWavSizes((std::FILE*)recFile_, recFrames_ * channels_ * 2);
            std::fclose((std::FILE*)recFile_);
            recFile_ = nullptr;
            recActive_ = false;
        }

        snd_pcm_sframes_t n = snd_pcm_readi(pcm, buf.data(), kReadFrames);
        if (n == -EPIPE) {            // overrun: resync and continue
            snd_pcm_recover(pcm, (int)n, 1);
            continue;
        }
        if (n < 0) {
            if (quit_) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }

        // Per-channel RMS over the whole read.
        sq.fill(0.0);
        for (snd_pcm_sframes_t i = 0; i < n; ++i) {
            for (int c = 0; c < channels_ && c < 4; ++c) {
                const double v = (double)buf[(size_t)i * channels_ + c] / 2147483648.0;
                sq[c] += v * v;
            }
        }
        sqFrames += n;
        if (sqFrames >= kLevelFrames) {
            std::lock_guard<std::mutex> lk(levelMtx_);
            for (int c = 0; c < 4; ++c) {
                float target = 0.0f;
                if (c < channels_) {
                    const float rms = (float)std::sqrt(sq[c] / (double)sqFrames);
                    target = (rms - kNoiseFloor) * kLevelGain;
                    if (target < 0.0f) target = 0.0f;
                    if (target > 1.0f) target = 1.0f;
                }
                // Fast attack, slow release - reads as a responsive VU meter.
                meter[c] = std::max(target, meter[c] * 0.90f);
                levels_[c] = meter[c];
            }
            sq.fill(0.0);
            sqFrames = 0;
        }

        // Append to the WAV file (S32 -> S16).
        if (recFile_ && n > 0) {
            pcm16.resize((size_t)n * channels_);
            for (snd_pcm_sframes_t i = 0; i < n * channels_; ++i) {
                int v = buf[(size_t)i] >> 16;
                pcm16[(size_t)i] = (int16_t)(v < -32768 ? -32768 : (v > 32767 ? 32767 : v));
            }
            std::fwrite(pcm16.data(), 2, pcm16.size(), (std::FILE*)recFile_);
            recFrames_ += n;
        }
    }

    if (recFile_) {
        patchWavSizes((std::FILE*)recFile_, recFrames_ * channels_ * 2);
        std::fclose((std::FILE*)recFile_);
        recFile_ = nullptr;
        recActive_ = false;
    }
    std::lock_guard<std::mutex> lk(levelMtx_);
    levels_.fill(0.0f);
}

} // namespace kinect
