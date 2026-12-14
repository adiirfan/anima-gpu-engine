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

// Guidance (GUIDANCE=<g>, used when above 1): a model that can run on its negative prompt sets drawNeg to that run
// (same arguments as a step, the direction into the last one). Every step then also runs the negative prompt and the
// direction becomes u + g (c - u), ComfyUI's cfg; at 1 nothing else runs, as there.
static std::function<bool(const std::vector<float> &, float, std::vector<float> &)> drawNeg;
// skip-layer guidance, SLG="<block> <noise level>": the negative pass leaves that block out while the noise level is
// at or above the given one (MOSS Base, as on the AI chip). block -1: off.
struct DrawSlg { int block = -1; float end = 0.0f; };
static DrawSlg drawSlg() {
    DrawSlg d;
    if (const char *e = getenv("SLG")) if (sscanf(e, "%d %f", &d.block, &d.end) != 2) d.block = -1;
    return d;
}
static float drawGuidance() {
    const char *g = getenv("GUIDANCE");
    return g && *g ? (float)atof(g) : 1.0f;
}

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
    const float g = drawGuidance();
    const bool guided = g > 1.0f && drawNeg;
    if (g > 1.0f && !drawNeg) fprintf(stderr, "GUIDANCE %.2f: this model has no negative run, drawing without\n", g);
    std::vector<float> u;
    h.eval = [&](const std::vector<float> &at, double s, int, std::vector<float> &v) {
        bool ok;
        if constexpr (std::is_invocable_v<F &, const std::vector<float> &, float, std::vector<float> &>)
            ok = step(at, (float)s, v);
        else {
            v = step(at, (float)s);
            ok = v.size() == at.size();
        }
        if (!ok || !guided) return ok;
        u.assign(at.size(), 0.0f);
        if (!drawNeg(at, (float)s, u) || u.size() != v.size()) return false;
        for (size_t i = 0; i < v.size(); i++) v[i] = u[i] + g * (v[i] - u[i]);
        return true;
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
