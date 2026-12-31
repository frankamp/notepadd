// The pitch part of one step (Notes.stack in ml/model.py): 4096 samples in, 90 x 88 features out.
// Skips the zero start of each window, which is nearly half of the tables.
#pragma once
#include <arm_neon.h>
#include <math.h>
#include <algorithm>
#include <vector>

class Pitch {
    static constexpr int PER = 3, TOP = 97, BINS = PER * TOP, KEYS = 88;
    static constexpr int HARM[15] = {-12, 0, 12, 19, 24, 28, 31, 34, 36, 40, 43, 48, 55, 60, 64};
    struct Row { int n; std::vector<float> c, s; };
    std::vector<Row> bank[2];

    static std::vector<Row> make(int longest) {
        std::vector<Row> rows(BINS);
        for (int b = 0; b < BINS; b++) {
            double f = 27.5 * pow(2, (b - 1) / (12. * PER)), sum = 0;
            int n = (int)std::min<double>(longest, std::max(512., 34 * 16000 / f));
            std::vector<double> w(n);
            for (int t = 0; t < n; t++) {
                double u = (t + .5) / n, a = u < .8 ? sin(M_PI / 2 * u / .8) : cos(M_PI / 2 * (u - .8) / (1 - .8));
                sum += w[t] = a * a;
            }
            rows[b].n = n;
            for (int t = 0; t < n; t++) {
                double p = 2 * M_PI * f / 16000 * t, v = w[t] / sum * 2;
                rows[b].c.push_back(v * cos(p));
                rows[b].s.push_back(v * sin(p));
            }
        }
        return rows;
    }

    static float power(const float* x, const Row& r) {
        float32x4_t a[4] = {}, b[4] = {};
        int i = 0;
        for (; i + 16 <= r.n; i += 16)
            for (int j = 0; j < 4; j++) {
                float32x4_t v = vld1q_f32(x + i + 4 * j);
                a[j] = vfmaq_f32(a[j], v, vld1q_f32(&r.c[i + 4 * j]));
                b[j] = vfmaq_f32(b[j], v, vld1q_f32(&r.s[i + 4 * j]));
            }
        float re = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
        float im = vaddvq_f32(vaddq_f32(vaddq_f32(b[0], b[1]), vaddq_f32(b[2], b[3])));
        for (; i < r.n; i++) re += x[i] * r.c[i], im += x[i] * r.s[i];
        return log10f(re * re + im * im + 1e-10f) / 2;
    }

public:
    static constexpr int WIN = 4096, FEATURES = 90 * KEYS;
    Pitch() { bank[0] = make(WIN); bank[1] = make(512); }

    void operator()(const float* window, float* out) const {
        float p[2][BINS];
        for (int q = 0; q < 2; q++)
            for (int b = 0; b < BINS; b++) p[q][b] = power(window + WIN - bank[q][b].n, bank[q][b]);
        for (int h : HARM)
            for (int q = 0; q < 2; q++)
                for (int e = 0; e < PER; e++)
                    for (int k = 0; k < KEYS; k++) {
                        int b = (h + k) * PER + e;
                        *out++ = b >= 0 && b < BINS ? p[q][b] : -5;
                    }
    }
};
