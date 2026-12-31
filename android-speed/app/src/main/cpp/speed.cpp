// Runs the whole note model natively at the pace of real playing, checks every answer against PyTorch, and times it.
#include <android/log.h>
#include <jni.h>
#include <sched.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <atomic>
#include <string>
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "pitch.h"

static constexpr int HOP = 256;
static std::atomic<int> current{0}, percent{0}; // the run that may go on, and how far it is
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static std::vector<float> read(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return {};
    fseek(f, 0, SEEK_END);
    std::vector<float> v(ftell(f) / 4);
    rewind(f);
    size_t got = fread(v.data(), 4, v.size(), f);
    fclose(f);
    v.resize(got);
    return v;
}
#define TRY(x) do { if (LiteRtStatus s_ = (x); s_ != kLiteRtStatusOk) return "error " + std::to_string(s_) + " in " #x; } while (0)

// Keep this thread off the slowest and the very biggest cores, or let Android choose again.
static std::string cores(bool middle) {
    long speed[64] = {}, lo = 1L << 60, hi = 0;
    int n = std::min<long>(64, sysconf(_SC_NPROCESSORS_CONF));
    for (int i = 0; i < n; i++) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq";
        if (FILE* f = fopen(p.c_str(), "r")) { if (fscanf(f, "%ld", &speed[i]) != 1) speed[i] = 0; fclose(f); }
        lo = std::min(lo, speed[i]);
        hi = std::max(hi, speed[i]);
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    std::string used;
    for (int i = 0; i < n; i++)
        if (!middle || (speed[i] > lo && speed[i] < hi)) { CPU_SET(i, &set); used += " " + std::to_string(i); }
    if (used.empty()) return "Could not tell the cores apart. ";
    if (sched_setaffinity(0, sizeof set, &set)) return "Android refused the choice of cores. ";
    return middle ? "Kept on cores" + used + ". " : "";
}

struct Buffers {
    std::vector<LiteRtTensorBuffer> in, out;
};

static std::string go(const char* path, const char* libs, const char* pcmPath, const char* wantPath, int unit, int seconds, int turn) {
    percent = 0;
    std::vector<float> pcm = read(pcmPath), want = read(wantPath);
    if (pcm.empty() || want.empty()) return "no test sound";
    double t0 = now();
    LiteRtEnvironment env; LiteRtModel model; LiteRtOptions options; LiteRtCompiledModel compiled; LiteRtSignature sig;
    LiteRtEnvOption o{kLiteRtEnvOptionTagDispatchLibraryDir, {}};
    o.value.type = kLiteRtAnyTypeString;
    o.value.str_value = libs;
    TRY(LiteRtCreateEnvironment(1, &o, &env));
    TRY(LiteRtCreateModelFromFile(env, path, &model));
    TRY(LiteRtCreateOptions(&options));
    TRY(LiteRtSetOptionsHardwareAccelerators(options, unit | kLiteRtHwAcceleratorCpu));
    TRY(LiteRtCreateCompiledModel(env, model, options, &compiled));
    bool other = false;
    TRY(LiteRtCompiledModelIsNonCpuFullyAccelerated(compiled, &other));
    TRY(LiteRtGetModelSignature(model, 0, &sig));
    LiteRtParamIndex nin, nout;
    TRY(LiteRtGetNumSignatureInputs(sig, &nin));
    TRY(LiteRtGetNumSignatureOutputs(sig, &nout));
    if (nin != nout) return "unexpected model";
    Buffers b;
    for (int side = 0; side < 2; side++)
        for (LiteRtParamIndex i = 0; i < nin; i++) {
            LiteRtTensor t; LiteRtRankedTensorType type; LiteRtTensorBufferRequirements r; LiteRtTensorBuffer x; const char* name;
            if (side) { TRY(LiteRtGetSignatureOutputTensorByIndex(sig, i, &t)); TRY(LiteRtGetSignatureOutputName(sig, i, &name)); }
            else { TRY(LiteRtGetSignatureInputTensorByIndex(sig, i, &t)); TRY(LiteRtGetSignatureInputName(sig, i, &name)); }
            if (name[strlen(name) - 1] != '0' + (int)i) return std::string("unexpected order: ") + name;
            TRY(LiteRtGetRankedTensorType(t, &type));
            if (side) { TRY(LiteRtGetCompiledModelOutputBufferRequirements(compiled, 0, i, &r)); }
            else { TRY(LiteRtGetCompiledModelInputBufferRequirements(compiled, 0, i, &r)); }
            TRY(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, r, &x));
            TRY(LiteRtClearTensorBuffer(x));
            (side ? b.out : b.in).push_back(x);
        }
    double load = now() - t0;

    Pitch pitch;
    std::vector<float> window(Pitch::WIN), features(Pitch::FEATURES), answer(3 * 88);
    std::vector<double> all, sound, late;
    int clip = pcm.size() / HOP, steps = seconds * 16000 / HOP, slow = 0;
    float off = 0;
    double begin = now() + 20;
    for (int i = 0; i < steps; i++) {
        int k = i % clip;
        if (turn != current) return "stopped";
        percent = 100 * i / steps;
        if (k == 0) { // the clip starts again: from silence, like the reference
            std::fill(window.begin(), window.end(), 0.f);
            for (LiteRtParamIndex j = 1; j < nin; j++) TRY(LiteRtClearTensorBuffer(b.in[j]));
        }
        double due = begin + i * 16.;
        timespec until{(time_t)(due / 1e3), (long)(fmod(due, 1e3) * 1e6)};
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, nullptr);
        double a = now();
        memmove(window.data(), window.data() + HOP, (Pitch::WIN - HOP) * 4);
        memcpy(window.data() + Pitch::WIN - HOP, &pcm[k * HOP], HOP * 4);
        pitch(window.data(), features.data());
        double m = now();
        void* p;
        TRY(LiteRtLockTensorBuffer(b.in[0], &p, kLiteRtTensorBufferLockModeWrite));
        memcpy(p, features.data(), features.size() * 4);
        TRY(LiteRtUnlockTensorBuffer(b.in[0]));
        TRY(LiteRtRunCompiledModel(compiled, 0, nin, b.in.data(), nout, b.out.data()));
        TRY(LiteRtLockTensorBuffer(b.out[0], &p, kLiteRtTensorBufferLockModeRead));
        memcpy(answer.data(), p, answer.size() * 4);
        TRY(LiteRtUnlockTensorBuffer(b.out[0]));
        for (LiteRtParamIndex j = 1; j < nin; j++) std::swap(b.in[j], b.out[j]);
        double e = now();
        all.push_back(e - a);
        sound.push_back(m - a);
        late.push_back(e - due);
        slow += e - due > 16;
        for (int j = 0; j < 3 * 88; j++) off = std::max(off, fabsf(answer[j] - want[k * 3 * 88 + j]));
    }
    auto at = [](std::vector<double>& v, double q) { std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(q * v.size()))]; };
    char s[600];
    snprintf(s, sizeof s, "%s. %d steps at real pace. Whole step: typical %.2f ms, 95%% within %.2f, 99%% within %.2f, worst %.1f. Pitch part %.2f. "
             "From sound ready to answer, with waiting: typical %.2f, 99%% within %.2f, worst %.1f. Over 16 ms: %d. Largest difference from PyTorch %.1e. Loaded in %.0f ms",
             unit == kLiteRtHwAcceleratorCpu ? "Ran on the processor" : other ? "Ran fully on the accelerator" : "NOT fully on the accelerator",
             steps, at(all, .5), at(all, .95), at(all, .99), all.back(), at(sound, .5), at(late, .5), at(late, .99), late.back(), slow, off, load);
    LiteRtDestroyCompiledModel(compiled);
    return s;
}

extern "C" JNIEXPORT jstring JNICALL Java_io_github_frankamp_notepadd_speed_MainActivity_run(JNIEnv* e, jclass, jstring m, jstring l, jstring p, jstring w, jint unit, jint seconds, jint turn) {
    auto c = [&](jstring s) { return std::string(e->GetStringUTFChars(s, nullptr)); };
    std::string where = cores(unit == 8); // 8 is the processor again, on the middle cores
    return e->NewStringUTF((where + go(c(m).c_str(), c(l).c_str(), c(p).c_str(), c(w).c_str(), unit == 8 ? 1 : unit, seconds, turn)).c_str());
}

extern "C" JNIEXPORT void JNICALL Java_io_github_frankamp_notepadd_speed_MainActivity_allow(JNIEnv*, jclass, jint turn) { current = turn; }
extern "C" JNIEXPORT jint JNICALL Java_io_github_frankamp_notepadd_speed_MainActivity_percent(JNIEnv*, jclass) { return percent; }

#ifdef COMMAND_LINE // speed model folder pcm.f32 want.f32 unit(1 cpu, 2 gpu, 4 tpu) seconds
int main(int, char** v) { puts(go(v[1], v[2], v[3], v[4], atoi(v[5]), atoi(v[6]), 0).c_str()); }
#endif
