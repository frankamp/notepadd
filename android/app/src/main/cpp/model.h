// The note model, natively: 256 samples at 16 kHz in, three answers for each of the 88 keys out.
// The network file comes from ml/export_litert.py. LiteRT is opened at run time, so a phone without it still gets the web version.
#pragma once
#include <dlfcn.h>
#include <string.h>
#include <string>
#include <vector>
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "pitch.h"

#define LITERT_CALLS(X) X(CreateEnvironment) X(CreateModelFromBuffer) X(CreateOptions) X(SetOptionsHardwareAccelerators) X(CreateCompiledModel) \
    X(GetModelSignature) X(GetNumSignatureInputs) X(GetNumSignatureOutputs) X(GetSignatureInputTensorByIndex) X(GetSignatureOutputTensorByIndex) \
    X(GetRankedTensorType) X(GetCompiledModelInputBufferRequirements) X(GetCompiledModelOutputBufferRequirements) \
    X(CreateManagedTensorBufferFromRequirements) X(ClearTensorBuffer) X(LockTensorBuffer) X(UnlockTensorBuffer) X(RunCompiledModel)

class NoteModel {
#define X(name) decltype(&LiteRt##name) name = nullptr;
    LITERT_CALLS(X)
#undef X
    std::vector<char> bytes; // must outlive the model
    LiteRtCompiledModel compiled = nullptr;
    std::vector<LiteRtTensorBuffer> in, out;
    std::vector<float> window = std::vector<float>(Pitch::WIN);
    Pitch pitch;

public:
    static constexpr int HOP = 256, KEYS = 88;

    // Empty if all went well, otherwise what did not.
    std::string load(std::vector<char> file) {
        bytes = std::move(file);
        void* lib = dlopen("libLiteRt.so", RTLD_NOW);
        if (!lib) return dlerror();
#define X(name) if (!(name = (decltype(name))dlsym(lib, "LiteRt" #name))) return "no LiteRt" #name;
        LITERT_CALLS(X)
#undef X
#define TRY(x) do { if (LiteRtStatus s_ = (x); s_ != kLiteRtStatusOk) return "error " + std::to_string(s_) + " in " #x; } while (0)
        LiteRtEnvironment env; LiteRtModel model; LiteRtOptions options; LiteRtSignature sig; LiteRtParamIndex n, m;
        TRY(CreateEnvironment(0, nullptr, &env));
        TRY(CreateModelFromBuffer(env, bytes.data(), bytes.size(), &model));
        TRY(CreateOptions(&options));
        TRY(SetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu));
        TRY(CreateCompiledModel(env, model, options, &compiled));
        TRY(GetModelSignature(model, 0, &sig));
        TRY(GetNumSignatureInputs(sig, &n));
        TRY(GetNumSignatureOutputs(sig, &m));
        if (n != 8 || m != 8) return "not the expected model";
        for (int side = 0; side < 2; side++)
            for (LiteRtParamIndex i = 0; i < n; i++) {
                LiteRtTensor t; LiteRtRankedTensorType type; LiteRtTensorBufferRequirements need; LiteRtTensorBuffer b;
                TRY((side ? GetSignatureOutputTensorByIndex : GetSignatureInputTensorByIndex)(sig, i, &t));
                TRY(GetRankedTensorType(t, &type));
                TRY((side ? GetCompiledModelOutputBufferRequirements : GetCompiledModelInputBufferRequirements)(compiled, 0, i, &need));
                TRY(CreateManagedTensorBufferFromRequirements(env, &type, need, &b));
                (side ? out : in).push_back(b);
            }
        return reset();
    }

    // Forget everything heard so far.
    std::string reset() {
        std::fill(window.begin(), window.end(), 0.f);
        for (auto b : in) TRY(ClearTensorBuffer(b));
        return "";
    }

    // answer: guess, sure, sounding, 88 probabilities each.
    std::string step(const float* pcm, float* answer) {
        memmove(window.data(), window.data() + HOP, (Pitch::WIN - HOP) * sizeof(float));
        memcpy(window.data() + Pitch::WIN - HOP, pcm, HOP * sizeof(float));
        void* p;
        TRY(LockTensorBuffer(in[0], &p, kLiteRtTensorBufferLockModeWrite));
        pitch(window.data(), (float*)p);
        TRY(UnlockTensorBuffer(in[0]));
        TRY(RunCompiledModel(compiled, 0, in.size(), in.data(), out.size(), out.data()));
        TRY(LockTensorBuffer(out[0], &p, kLiteRtTensorBufferLockModeRead));
        memcpy(answer, p, 3 * KEYS * sizeof(float));
        TRY(UnlockTensorBuffer(out[0]));
        for (size_t i = 1; i < in.size(); i++) std::swap(in[i], out[i]);
        return "";
    }
#undef TRY
};
