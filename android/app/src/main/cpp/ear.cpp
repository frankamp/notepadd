// The microphone, opened the fastest way Android offers, and the note model behind it on a thread of its own.
// Sound stays in memory for a second or so and is never written anywhere.
#include <aaudio/AAudio.h>
#include <android/log.h>
#include <errno.h>
#include <jni.h>
#include <sched.h>
#include <semaphore.h>
#include <stdio.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include "listen.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "ear", __VA_ARGS__)
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

static JavaVM* vm;
static jobject app;       // MainActivity.Ears
static jmethodID heard;   // void heard(String json)

static constexpr size_t RING = 1 << 16; // 1.4 s at 48 kHz
static float ring[RING];
static std::atomic<size_t> wrote{0};
static std::atomic<double> arrived{0};
static sem_t some;
static std::atomic<bool> running{false};
static AAudioStream* stream;
static std::thread thinker, feeder;
static std::unique_ptr<NoteModel> model;
static std::mutex door; // opening and closing, one at a time

static void take(const float* x, int n) {
    size_t w = wrote;
    for (int i = 0; i < n; i++) ring[(w + i) % RING] = x[i];
    arrived = now();
    wrote = w + n;
    sem_post(&some);
}

static aaudio_data_callback_result_t callback(AAudioStream*, void*, void* data, int32_t n) {
    take((const float*)data, n);
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

static void tell(const std::string& json) {
    JNIEnv* e;
    bool attached = vm->GetEnv((void**)&e, JNI_VERSION_1_6) != JNI_OK;
    if (attached) vm->AttachCurrentThread(&e, nullptr);
    jstring s = e->NewStringUTF(json.c_str());
    e->CallVoidMethod(app, heard, s);
    e->DeleteLocalRef(s);
    if (attached) vm->DetachCurrentThread();
}

// Headphones pulled out, or another app took over: the page opens it again.
static void lost(AAudioStream*, void*, aaudio_result_t why) {
    LOG("microphone lost: %s", AAudio_convertResultToText(why));
    std::thread([] { if (running) tell("{\"type\":\"lost\"}"); }).detach();
}

// With so little to do, Android would move this thread to the slowest cores, three times slower. The biggest is no quicker here and costs more.
static void goodCores() {
    long speed[CPU_SETSIZE] = {}, lo = LONG_MAX, hi = 0;
    int n = std::min<long>(CPU_SETSIZE, sysconf(_SC_NPROCESSORS_CONF));
    for (int i = 0; i < n; i++) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq";
        if (FILE* f = fopen(p.c_str(), "r")) { if (fscanf(f, "%ld", &speed[i]) != 1) speed[i] = 0; fclose(f); }
        if (speed[i]) lo = std::min(lo, speed[i]), hi = std::max(hi, speed[i]);
    }
    cpu_set_t middle, upper;
    CPU_ZERO(&middle);
    CPU_ZERO(&upper);
    for (int i = 0; i < n; i++) if (speed[i] > lo) { CPU_SET(i, &upper); if (speed[i] < hi) CPU_SET(i, &middle); }
    if (CPU_COUNT(&middle)) sched_setaffinity(0, sizeof middle, &middle);
    else if (CPU_COUNT(&upper)) sched_setaffinity(0, sizeof upper, &upper);
}

static void think() {
    JNIEnv* e;
    vm->AttachCurrentThread(&e, nullptr);
    setpriority(PRIO_PROCESS, 0, -19);
    goodCores();
    Listener listen(*model);
    float block[Listener::BLOCK];
    size_t read = wrote;
    std::vector<double> cost, wait;
    while (true) {
        while (sem_wait(&some) && errno == EINTR) {}
        if (!running) break;
        if (wrote - read > 48000 / 2) read = wrote - Listener::BLOCK; // held up for half a second: skip it, never lag behind
        while (running && wrote - read >= Listener::BLOCK) {
            double t = now(), a = arrived;
            for (float& v : block) v = ring[read++ % RING];
            std::string news = listen(block);
            if (!listen.error.empty()) { LOG("%s", listen.error.c_str()); tell("{\"type\":\"failed\"}"); running = false; break; }
            if (cost.size() < 100000) cost.push_back(now() - t), wait.push_back(now() - a);
            if (!news.empty()) tell(news);
        }
    }
    if (cost.size()) {
        std::sort(cost.begin(), cost.end());
        std::sort(wait.begin(), wait.end());
        size_t n = cost.size();
        LOG("%zu steps: thinking %.2f ms, 99%% within %.2f, worst %.1f; sound arrived to answer %.2f, 99%% within %.2f, worst %.1f",
            n, cost[n / 2], cost[n * 99 / 100], cost[n - 1], wait[n / 2], wait[n * 99 / 100], wait[n - 1]);
    }
    vm->DetachCurrentThread();
}

static void shut() {
    running = false;
    if (stream) { AAudioStream_requestStop(stream); AAudioStream_close(stream); stream = nullptr; }
    sem_post(&some);
    if (feeder.joinable()) feeder.join();
    if (thinker.joinable()) thinker.join();
}

static std::string openMic() {
    AAudioStreamBuilder* b;
    AAudio_createStreamBuilder(&b);
    AAudioStreamBuilder_setDirection(b, AAUDIO_DIRECTION_INPUT);
    AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    AAudioStreamBuilder_setSharingMode(b, AAUDIO_SHARING_MODE_EXCLUSIVE);
    AAudioStreamBuilder_setInputPreset(b, AAUDIO_INPUT_PRESET_VOICE_RECOGNITION); // no noise removal or level changes, at a normal level
    AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_FLOAT);
    AAudioStreamBuilder_setChannelCount(b, 1);
    AAudioStreamBuilder_setSampleRate(b, 48000);
    AAudioStreamBuilder_setDataCallback(b, callback, nullptr);
    AAudioStreamBuilder_setErrorCallback(b, lost, nullptr);
    aaudio_result_t r = AAudioStreamBuilder_openStream(b, &stream);
    AAudioStreamBuilder_delete(b);
    if (r != AAUDIO_OK) { stream = nullptr; return AAudio_convertResultToText(r); }
    LOG("microphone: %d Hz, %d samples at a time, %s, %s", AAudioStream_getSampleRate(stream), AAudioStream_getFramesPerBurst(stream),
        AAudioStream_getPerformanceMode(stream) == AAUDIO_PERFORMANCE_MODE_LOW_LATENCY ? "low latency" : "not low latency",
        AAudioStream_getSharingMode(stream) == AAUDIO_SHARING_MODE_EXCLUSIVE ? "exclusive" : "shared");
    r = AAudioStream_requestStart(stream);
    return r == AAUDIO_OK ? "" : AAudio_convertResultToText(r);
}

// For tests: a file of raw 48 kHz floats at the pace of real sound, instead of the microphone.
static void feed(std::string path) {
    FILE* f = fopen(path.c_str(), "rb");
    float x[96];
    double t = now();
    for (int i = 1; running && f; i++) {
        size_t n = fread(x, 4, 96, f);
        for (; n < 96; n++) x[n] = 0;
        take(x, 96);
        double due = t + i * 2.;
        timespec until{(time_t)(due / 1e3), (long)(fmod(due, 1e3) * 1e6)};
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, nullptr);
    }
    if (f) fclose(f);
}

#define J(type, name) extern "C" JNIEXPORT type JNICALL Java_io_github_frankamp_notepadd_Ears_##name

J(void, init)(JNIEnv* e, jobject me) {
    static bool once = !sem_init(&some, 0, 0);
    (void)once;
    e->GetJavaVM(&vm);
    if (app) e->DeleteGlobalRef(app);
    app = e->NewGlobalRef(me);
    heard = e->GetMethodID(e->GetObjectClass(me), "heard", "(Ljava/lang/String;)V");
}

// network: the model file for piano, null for sound only. Returns what went wrong, or an empty string.
J(jstring, start)(JNIEnv* e, jobject, jbyteArray network, jstring test) {
    std::lock_guard<std::mutex> l(door);
    shut();
    if (network && !model) {
        std::vector<char> bytes(e->GetArrayLength(network));
        e->GetByteArrayRegion(network, 0, bytes.size(), (jbyte*)bytes.data());
        double t = now();
        auto m = std::make_unique<NoteModel>();
        std::string bad = m->load(std::move(bytes));
        LOG("model %s in %.0f ms", bad.empty() ? "loaded" : bad.c_str(), now() - t);
        if (!bad.empty()) return e->NewStringUTF(bad.c_str());
        model = std::move(m);
    }
    while (!sem_trywait(&some)) {}
    memset(ring, 0, sizeof ring);
    running = true;
    if (network) thinker = std::thread(think);
    std::string bad;
    if (test) {
        const char* p = e->GetStringUTFChars(test, nullptr);
        feeder = std::thread(feed, std::string(p));
        e->ReleaseStringUTFChars(test, p);
    } else bad = openMic();
    if (!bad.empty()) shut();
    return e->NewStringUTF(bad.c_str());
}

J(void, stop)(JNIEnv*, jobject) { std::lock_guard<std::mutex> l(door); shut(); }

// The newest n samples, for the listeners written in JavaScript.
J(void, latest)(JNIEnv* e, jobject, jshortArray out) {
    int n = e->GetArrayLength(out);
    std::vector<jshort> s(n);
    size_t w = wrote;
    for (int i = 0; i < n; i++) s[i] = (jshort)(std::max(-1.f, std::min(1.f, ring[(w - n + i) % RING])) * 32767);
    e->SetShortArrayRegion(out, 0, n, s.data());
}
