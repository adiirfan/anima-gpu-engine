#pragma once
// The drawing loop every model shares (DRAW=<steps>): the app's sampler choice (SAMPLER=<name>, else the model's own),
// along the levels in sigmas.f32, through sampling.h. Prints "draw step i: ..." after each step for the app's progress.
//   SAMPLER   euler, euler_ancestral, dpmpp_2m, heun, lcm or er_sde (unknown or unset: the model's own)
//   ERFIRST   ER-SDE's first level for this model (sampling.h erSdeFirst)
//   SEED      the fresh noise some samplers add (default 42)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>
#include "sampling.h"

// The sampler the app asked for, or [own].
static int drawSampler(int own) {
    const char *s = getenv("SAMPLER");
    if (!s || !*s) return own;
    for (int k = 0; k < samp::KINDS; k++)
        if (!strcmp(samp::name(k), s)) return k;
    fprintf(stderr, "unknown SAMPLER %s: using the model's own\n", s);
    return own;
}

// Runs the steps on x (the starting noise, already scaled to the first level) along sg (the levels from sigmas.f32):
// step(x, sigma) gives the model's velocity, or step(x, sigma, v) fills v (already the right size) and says whether
// it worked. [noise] draws fresh noise in the model's own order (default: SEED's generator), [hold] puts back what
// must not change after every update (Wan's start frame). Adds each step's time to *total. False when it failed.
template <class F>
static bool drawSteps(std::vector<float> &x, const std::vector<float> &sg, int own, F step,
                      std::function<void(std::vector<float> &)> noise = nullptr,
                      std::function<void(std::vector<float> &)> hold = nullptr, double *total = nullptr) {
    std::vector<double> sig(sg.begin(), sg.end());
    if (sig.back() != 0.0) sig.push_back(0.0);
    const int kind = drawSampler(own);
    samp::Hooks h;
    if (getenv("ERFIRST")) h.erSdeFirst = atof(getenv("ERFIRST"));
    std::mt19937 rng(getenv("SEED") ? atoi(getenv("SEED")) : 42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    if (noise) h.noise = noise;
    else h.noise = [&](std::vector<float> &n) { for (auto &v : n) v = nd(rng); };
    h.hold = std::move(hold);
    auto t0 = std::chrono::steady_clock::now();
    h.eval = [&](const std::vector<float> &at, double s, int, std::vector<float> &v) {
        if constexpr (std::is_invocable_v<F &, const std::vector<float> &, float, std::vector<float> &>)
            return step(at, (float)s, v);
        else {
            v = step(at, (float)s);
            return v.size() == at.size();
        }
    };
    h.progress = [&](int i, int) {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
        *total += ms;
        printf("draw step %d: sigma %.3f -> %.3f, %.1f ms (%s)\n", i - 1, sig[i - 1], sig[i], ms, samp::name(kind));
        fflush(stdout);
        t0 = std::chrono::steady_clock::now();
    };
    std::string err;
    const bool ok = samp::run(kind, sig, x, h, &err);
    if (!ok) fprintf(stderr, "drawing failed: %s\n", err.c_str());
    return ok;
}
