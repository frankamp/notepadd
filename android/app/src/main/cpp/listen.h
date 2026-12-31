// From microphone samples at 48 kHz to note messages, the same ones prototypes/model-worker.js sends.
#pragma once
#include <map>
#include <set>
#include "model.h"

// 48 kHz to 16 kHz, with the filter the training sounds were made with (scipy's resample_poly). Adds 0.6 ms.
class Third {
    static constexpr int N = 61;
    float h[N], past[N - 1] = {};

    static double bessel(double x) {
        double s = 1, t = 1;
        for (int k = 1; k < 30; k++) s += t *= (x / 2 / k) * (x / 2 / k);
        return s;
    }

public:
    Third() {
        double sum = 0;
        for (int i = 0; i < N; i++) {
            double x = i - (N - 1) / 2, r = x / ((N - 1) / 2), s = x ? sin(M_PI * x / 3) / (M_PI * x) : 1. / 3;
            sum += h[i] = s * bessel(5 * sqrt(1 - r * r)) / bessel(5);
        }
        for (float& v : h) v /= sum;
    }
    void reset() { std::fill(past, past + N - 1, 0.f); }
    void operator()(const float* x, int n, float* y) { // n a multiple of 3; y gets a third of that
        static thread_local std::vector<float> all;
        all.assign(past, past + N - 1);
        all.insert(all.end(), x, x + n);
        for (int o = 0; o < n / 3; o++) {
            float s = 0;
            for (int i = 0; i < N; i++) s += h[i] * all[3 * o + 2 + i];
            y[o] = s;
        }
        std::copy(all.end() - (N - 1), all.end(), past);
    }
};

// Turns probabilities into live events. The same rules as Tracker in ml/common.py and tracker.js.
class Tracker {
    int t = 0;
    std::map<int, int> pending, last;

public:
    std::string step(const float* guess, const float* sure) { // a JSON list, or empty
        std::string out;
        auto say = [&](const char* what, int k) { out += (out.empty() ? "[\"" : ",[\"") + std::string(what) + "\"," + std::to_string(k + 21) + "]"; };
        for (int k = 0; k < NoteModel::KEYS; k++) {
            if (guess[k] <= .5f && sure[k] <= .5f) continue;
            if (sure[k] > .5f && pending.count(k)) {
                pending.erase(k);
                last[k] = t;
                say("confirm", k);
            } else if (t - (last.count(k) ? last[k] : -99) > 6 && !pending.count(k)) {
                last[k] = t;
                if (sure[k] > .5f) say("late", k);
                else { pending[k] = t; say("guess", k); }
            }
        }
        for (auto i = pending.begin(); i != pending.end();)
            if (t - i->second > 5) { say("retract", i->first); i = pending.erase(i); } else ++i;
        t++;
        return out;
    }
};

class Listener {
    NoteModel& model;
    Third third;
    Tracker tracker;
    std::set<int> ringing;
    std::string firm = "-";
    bool first = true;

public:
    static constexpr int BLOCK = 3 * NoteModel::HOP; // samples at 48 kHz per step
    std::string error;
    explicit Listener(NoteModel& m) : model(m) { error = model.reset(); }

    std::string operator()(const float* x) { // a JSON message when there is news, otherwise empty
        float pcm[NoteModel::HOP], a[3 * NoteModel::KEYS];
        third(x, BLOCK, pcm);
        error = model.step(pcm, a);
        if (!error.empty()) return "";
        const float* sounding = a + 2 * NoteModel::KEYS;
        std::string events = tracker.step(a, a + NoteModel::KEYS), on, surely;
        std::set<int> now;
        for (int k = 0; k < NoteModel::KEYS; k++) {
            if (sounding[k] > (ringing.count(k) ? .3f : .5f)) { now.insert(k); on += (on.empty() ? "" : ",") + std::to_string(k + 21); }
            if (sounding[k] > .7f) surely += (surely.empty() ? "" : ",") + std::to_string(k + 21);
        }
        bool news = first || !events.empty() || now != ringing || surely != firm;
        first = false;
        ringing = now;
        firm = surely;
        return news ? "{\"type\":\"heard\",\"events\":[" + events + "],\"sounding\":[" + on + "],\"firm\":[" + surely + "]}" : "";
    }
};
