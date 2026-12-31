// Opens the microphone the fastest way Android offers and notes when each knock arrives.
#include <aaudio/AAudio.h>
#include <jni.h>
#include <math.h>
#include <time.h>
#include <atomic>
#include <string>

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static AAudioStream* stream;
static std::atomic<double> knock{0};
static float before, level;
static double quietUntil;

// A knock: a jump far above the recent background. The page uses the same rule.
static aaudio_data_callback_result_t heard(AAudioStream*, void*, void* data, int32_t n) {
    const float* x = (const float*)data;
    double t = now();
    float top = 0;
    for (int i = 0; i < n; i++) { top = fmaxf(top, fabsf(x[i] - before)); before = x[i]; }
    if (t > quietUntil && level > 0 && top > 0.004f && top > 8 * level) { knock = t; quietUntil = t + 350; }
    float a = 1 - expf(-n / 9600.f);
    level = level ? level + a * (top - level) : top;
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}
#define J(type, name) extern "C" JNIEXPORT type JNICALL Java_io_github_frankamp_notepadd_mic_MainActivity_##name
J(jstring, open)(JNIEnv* e, jclass) {
    AAudioStreamBuilder* b;
    AAudio_createStreamBuilder(&b);
    AAudioStreamBuilder_setDirection(b, AAUDIO_DIRECTION_INPUT);
    AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    AAudioStreamBuilder_setSharingMode(b, AAUDIO_SHARING_MODE_EXCLUSIVE);
    AAudioStreamBuilder_setInputPreset(b, AAUDIO_INPUT_PRESET_UNPROCESSED);
    AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_FLOAT);
    AAudioStreamBuilder_setChannelCount(b, 1);
    AAudioStreamBuilder_setDataCallback(b, heard, nullptr);
    before = level = 0;
    quietUntil = now() + 500;
    aaudio_result_t r = AAudioStreamBuilder_openStream(b, &stream);
    AAudioStreamBuilder_delete(b);
    if (r == AAUDIO_OK) r = AAudioStream_requestStart(stream);
    if (r != AAUDIO_OK) return e->NewStringUTF((std::string("failed: ") + AAudio_convertResultToText(r)).c_str());
    std::string s = std::to_string(AAudioStream_getSampleRate(stream)) + " Hz, " + std::to_string(AAudioStream_getFramesPerBurst(stream)) + " samples at a time, " +
        (AAudioStream_getPerformanceMode(stream) == AAUDIO_PERFORMANCE_MODE_LOW_LATENCY ? "low latency" : "NOT low latency") + (AAudioStream_getSharingMode(stream) == AAUDIO_SHARING_MODE_EXCLUSIVE ? ", exclusive" : ", shared");
    return e->NewStringUTF(s.c_str());
}
J(void, close)(JNIEnv*, jclass) { if (stream) { AAudioStream_requestStop(stream); AAudioStream_close(stream); stream = nullptr; } }
J(jdouble, last)(JNIEnv*, jclass) { return knock; }
