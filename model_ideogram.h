// Ideogram 4.6 dev wired from the shared building blocks (2026-12-14). Width 4608, 18 heads of 256, 34 single-stream
// blocks (b0..b33, see tools/pack_ideogram.py), SwiGLU 12288, RMS norms before AND after each layer (rmsAdd, eps 1e-5),
// q / k RMS-normed per head (eps 1e-5), Qwen3-VL interleaved rotations (sections 24 / 20 / 20, theta 5e6).
// Rows every step: [picture Ni | reference Nr | prompt Tp]. Every row carries the step's modulation (one set of four
// vectors per block). Prompt rows after the real T ones are padding: their keys get no weight (ComfyUI drops them).
// Once per prompt: the reader's 13 taps (T x 53248) RMS-normed on the host, then llm_cond_proj in 13 pieces of 4096
// inputs (one per tap) into the prompt rows. The model is fed 1 - sigma; its output is negated by the packer.
// Picture rows use the latent's own channel order (c * 4 + pi * 2 + pj); the packer permutes the layers to match.
// Test runner folder: info.txt "T h w [rh rw]", ctx.f32 (T x 53248), noise.f32 (Ni x 128), sigmas.f32, out.f32 (the
// first step's direction, optional), ref.f32 (edit: the reference latent, rh x rw rows of 128, model space).
// Guidance: nctx.f32 (Tn x 53248) is the negative prompt; it runs with the same picture and reference.
// An edit drops the last 3 rows of both prompts, as ComfyUI does (the reader rows are given whole).
#pragma once
#include "ops.h"

namespace ideogram {
using namespace ops;
static const int NB = 34, Dm = 4608, NHEADS = 18, F = 12288, FEAT = 53248, TAPS = 13, ADA = 512, VIN = 256;
static const int IMG_OFFSET = 65536, EDIT_DROP = 3;

// rotations in the engine's form (q * P + swap(q) * Q, swap = halves exchanged): P = [cos, cos], Q = [-sin, sin];
// frequency i uses the time position, except every third from 1 (height) and from 2 (width) inside 3 * section
static void rope(const std::vector<float> &pos3, int n, std::vector<float> &P, std::vector<float> &Q) {
    const int HDm = 256, half = HDm / 2, sec[3] = {24, 20, 20};
    P.assign((size_t)n * HDm, 0.0f); Q.assign((size_t)n * HDm, 0.0f);
    std::vector<int> axis(half, 0);
    for (int a = 1; a < 3; a++) for (int i = a; i < sec[a] * 3; i += 3) axis[i] = a;
    for (int r = 0; r < n; r++)
        for (int i = 0; i < half; i++) {
            const double inv = 1.0 / std::pow(5e6, 2.0 * i / HDm), ang = pos3[(size_t)r * 3 + axis[i]] * inv;
            P[(size_t)r * HDm + i] = P[(size_t)r * HDm + half + i] = (float)std::cos(ang);
            Q[(size_t)r * HDm + i] = -(float)std::sin(ang); Q[(size_t)r * HDm + half + i] = (float)std::sin(ang);
        }
}

static int run(const std::string &R, int loops) {
    int T = 0, h = 0, wd = 0, rh = 0, rw = 0;
    if (FILE *f = fopen((R + "/info.txt").c_str(), "r")) {
        if (fscanf(f, "%d %d %d", &T, &h, &wd) != 3) T = 0;
        if (fscanf(f, "%d %d", &rh, &rw) != 2) rh = rw = 0;
        fclose(f);
    }
    if (!T) { fprintf(stderr, "%s/info.txt missing or bad\n", R.c_str()); return 1; }
    const bool edit = rh > 0 && rw > 0;
    if (edit && (rh % 2 || rw % 2)) { fprintf(stderr, "the reference latent needs even sides\n"); return 1; }
    const int Ni = h * wd, Nr = edit ? (rh / 2) * (rw / 2) : 0;
    if (Ni % 8 || Nr % 8) { fprintf(stderr, "picture and reference row counts must be multiples of 8\n"); return 1; }
    const bool guided = drawGuidance() > 1.0f && access((R + "/nctx.f32").c_str(), R_OK) == 0;
    int Tn = 0;
    if (guided) {
        FILE *f = fopen((R + "/nctx.f32").c_str(), "rb");
        fseek(f, 0, SEEK_END); Tn = (int)(ftell(f) / 4 / FEAT); fclose(f);
        if (Tn < 1) { fprintf(stderr, "nctx.f32 holds no prompt rows\n"); return 1; }
    }
    if (edit) {   // references continue the user turn: the prompt's trailing "<|im_start|>assistant\n" (3 rows) goes
        T -= EDIT_DROP; if (guided) Tn -= EDIT_DROP;
        if (T < 1 || (guided && Tn < 1)) { fprintf(stderr, "an edit prompt needs more than %d rows\n", EDIT_DROP); return 1; }
    }
    const int TpM = std::max((T + 7) / 8 * 8, (Tn + 7) / 8 * 8), NA = Ni + Nr + TpM;
    if (!getenv("QGS")) QGS = 32;
    BIASES = 1; RMSN = 1; LNEPS = 1e-5f;
    LHOSTSUF = ".mod";   // LoRAs on the time-step layers: applied here (modsFor), not as tables
    HD = 256; QKEPS = 1e-5f; RAEPS = 1e-5f;
    ops::init(NHEADS, Dm, NA, F);
    biasInit();
    printf("%dx%d %s: %d picture + %d reference rows, prompt %d (rows %d), attention %d heads at a time\n",
           wd * 16, h * 16, edit ? "edit" : "picture", Ni, Nr, T, TpM, HC);

    // ---- rotations: prompt rows t (all three axes), references from T on, picture at IMG_OFFSET ----
    auto ropeFor = [&](int t, cl_mem &bP, cl_mem &bQ) {
        std::vector<float> pos((size_t)NA * 3, 0.0f), P, Q;
        for (int y = 0; y < h; y++) for (int x = 0; x < wd; x++) {
            const size_t r = (size_t)y * wd + x;
            pos[r * 3] = IMG_OFFSET; pos[r * 3 + 1] = (float)(IMG_OFFSET + y); pos[r * 3 + 2] = (float)(IMG_OFFSET + x);
        }
        for (int y = 0; y < rh / 2; y++) for (int x = 0; x < rw / 2; x++) {
            const size_t r = (size_t)Ni + (size_t)y * (rw / 2) + x;
            pos[r * 3] = (float)t; pos[r * 3 + 1] = (float)(t + y); pos[r * 3 + 2] = (float)(t + x);
        }
        for (int i = 0; i < TpM; i++) for (int a = 0; a < 3; a++) pos[((size_t)Ni + Nr + i) * 3 + a] = (float)i;
        rope(pos, NA, P, Q);
        bP = buf(P.size() * 4, P.data()); bQ = buf(Q.size() * 4, Q.data());
    };
    cl_mem bP, bQ, bPn = nullptr, bQn = nullptr;
    ropeFor(T, bP, bQ);
    if (guided && edit && Tn != T) ropeFor(Tn, bPn, bQn);   // the references' positions start after the prompt
    else { bPn = bP; bQn = bQ; }

    // ---- buffers ----
    cl_mem res = buf((size_t)NA * Dm * 4), resT = buf((size_t)TpM * Dm * 4), resTn = guided ? buf((size_t)TpM * Dm * 4) : nullptr;
    cl_mem QKV = img(NA, 3 * Dm / 8), O = img(NA, Dm / 8), A = img(NA, Dm / 8), Hh = img(NA, F / 8), Yout = img(NA, 128 / 8);
    cl_mem bE = buf(Dm * 4), bT1 = buf(Dm * 4), bT2 = buf(Dm * 4), bPre = buf(ADA * 4), bA = buf(ADA * 4), bSA = buf(ADA * 4);
    cl_mem bM = buf(4 * Dm * 4), bOs = buf(Dm * 4);
    std::vector<float> zeros(Dm, 0.0f), ones(Dm, 1.0f);
    cl_mem bZero = buf(Dm * 4, zeros.data()), bOnes = buf(Dm * 4, ones.data());
    // per block: [pre-attention scale - 1, after-attention weight, pre-MLP scale - 1, after-MLP weight]
    cl_mem mAll = buf((size_t)NB * 4 * Dm * 4);
    std::vector<std::array<cl_mem, 4>> mv(NB);
    for (int b = 0; b < NB; b++) for (int j = 0; j < 4; j++) mv[b][j] = sub(mAll, ((size_t)b * 4 + j) * Dm * 4, Dm * 4);
    auto rdv = [&](const std::string &n, int cnt = Dm) {
        std::vector<float> v(cnt);
        CK(clEnqueueReadBuffer(q, w(n), CL_TRUE, 0, (size_t)cnt * 4, v.data(), 0, 0, 0));
        return v;
    };
    loraFor("");   // reads the LoRA file now (its time-step parts are needed before the first table)
    for (auto &kv : LHOST) for (auto &e : kv.second)
        if (e.k != ADA || e.row < 0 || e.row + e.rows > 4 * Dm) { fprintf(stderr, "LoRA: %s does not fit the time-step layer\n", kv.first.c_str()); return 1; }
    struct BN { std::vector<float> n1, n2, f1, f2; };
    std::vector<BN> bn(NB);
    for (int b = 0; b < NB; b++) {
        const std::string p = "b" + std::to_string(b) + ".";
        bn[b] = {rdv(p + "n1"), rdv(p + "n2"), rdv(p + "f1"), rdv(p + "f2")};
    }

    // noise level s -> every block's four vectors (above) and the output layer's scale - 1 (bOs)
    auto silu = [](float v) { return v / (1.0f + expf(-v)); };
    auto modsFor = [&](float s) {
        const int half = Dm / 2;
        const float t = 1e4f * (1.0f - s);
        std::vector<float> e(Dm);
        for (int i = 0; i < half; i++) {
            const float a = t * expf(-(float)i * logf(1e4f) / (half - 1));
            e[i] = sinf(a); e[half + i] = cosf(a);
        }
        CK(clEnqueueWriteBuffer(q, bE, CL_TRUE, 0, Dm * 4, e.data(), 0, 0, 0));
        gemv("gemv", w("t1"), bE, w("t1.b"), bT1, Dm, Dm, 0);
        gemv("gemv", w("t2"), bT1, w("t2.b"), bT2, Dm, Dm, 1);
        gemv("gemv", w("tp"), bT2, w("tp.b"), bPre, ADA, Dm, 0);
        std::vector<float> a(ADA), sa(ADA);
        CK(clEnqueueReadBuffer(q, bPre, CL_TRUE, 0, ADA * 4, a.data(), 0, 0, 0));
        for (int i = 0; i < ADA; i++) { a[i] = silu(a[i]); sa[i] = silu(a[i]); }
        CK(clEnqueueWriteBuffer(q, bA, CL_TRUE, 0, ADA * 4, a.data(), 0, 0, 0));
        CK(clEnqueueWriteBuffer(q, bSA, CL_TRUE, 0, ADA * 4, sa.data(), 0, 0, 0));
        gemv("gemv", w("out_scale"), bSA, w("out_scale.b"), bOs, Dm, ADA, 0);
        std::vector<float> all((size_t)NB * 4 * Dm), m(4 * Dm);
        for (int b = 0; b < NB; b++) {
            const std::string p = "b" + std::to_string(b) + ".";
            gemv("gemv", w(p + "mod"), bA, w(p + "mod.b"), bM, 4 * Dm, ADA, 0);
            CK(clEnqueueReadBuffer(q, bM, CL_TRUE, 0, m.size() * 4, m.data(), 0, 0, 0));
            auto lh = LHOST.find(p + "mod");
            if (lh != LHOST.end()) for (const HostLora &e : lh->second) {   // m += up (down a)
                std::vector<float> t(e.rank, 0.0f);
                for (int j = 0; j < e.rank; j++) for (int k = 0; k < ADA; k++) t[j] += e.down[(size_t)j * ADA + k] * a[k];
                for (int r = 0; r < e.rows; r++) {
                    float d = 0; for (int j = 0; j < e.rank; j++) d += e.up[(size_t)r * e.rank + j] * t[j];
                    m[e.row + r] += d;
                }
            }
            float *o = &all[(size_t)b * 4 * Dm];
            const BN &n = bn[b];
            for (int k = 0; k < Dm; k++) {   // mods: scale, gate, scale, gate (gates through tanh)
                o[k] = n.n1[k] * (1.0f + m[k]) - 1.0f;
                o[Dm + k] = n.n2[k] * tanhf(m[Dm + k]);
                o[2 * Dm + k] = n.f1[k] * (1.0f + m[2 * Dm + k]) - 1.0f;
                o[3 * Dm + k] = n.f2[k] * tanhf(m[3 * Dm + k]);
            }
        }
        CK(clEnqueueWriteBuffer(q, mAll, CL_TRUE, 0, all.size() * 4, all.data(), 0, 0, 0));
    };

    // ---- once per prompt: the reader rows, normed on the host, through llm_cond_proj one tap at a time ----
    auto promptPass = [&](const std::string &file, const int T, cl_mem resT) {
        const int Tp = (T + 7) / 8 * 8;
        auto a0 = std::chrono::steady_clock::now();
        auto ctx = rdf(R + "/" + file);
        if ((int)(ctx.size() / FEAT) < T) { fprintf(stderr, "%s holds %zu rows, not %d\n", file.c_str(), ctx.size() / FEAT, T); exit(1); }
        auto cn = rdv("cond_norm", FEAT);
        for (int t = 0; t < T; t++) {   // llm_cond_norm (eps 1e-6), in double: the last taps reach thousands
            float *r = &ctx[(size_t)t * FEAT];
            double ss = 0;
            for (int k = 0; k < FEAT; k++) ss += (double)r[k] * r[k];
            const float rs = (float)(1.0 / std::sqrt(ss / FEAT + 1e-6));
            for (int k = 0; k < FEAT; k++) r[k] *= rs * cn[k];
        }
        CK(clEnqueueFillBuffer(q, resT, &zeros[0], 4, 0, (size_t)TpM * Dm * 4, 0, 0, 0));
        for (int tap = 0; tap < TAPS; tap++) {   // feature h * 13 + tap -> piece "txt<tap>" (4096 inputs)
            std::vector<float> xv((size_t)Tp * 4096, 0.0f);
            for (int t = 0; t < T; t++) for (int k = 0; k < 4096; k++) xv[(size_t)t * 4096 + k] = ctx[(size_t)t * FEAT + k * TAPS + tap];
            cl_mem X = toX(xv, Tp, 4096);
            linear(tap ? 2 : 3, "txt", X, "txt" + std::to_string(tap), TpM, Dm, 4096, resT, bOnes, 0, Tp);
            clFinish(q);
            clReleaseMemObject(X);
        }
        printf("prompt rows %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count());
    };
    promptPass("ctx.f32", T, resT);
    if (guided) promptPass("nctx.f32", Tn, resTn);
    cl_mem useT = resT, useP = bP, useQ = bQ; int useValid = Ni + Nr + T;   // which prompt the step runs on
    auto promptIn = [&]() {   // resT (c4 * TpM + t) -> res rows Ni + Nr + t
        size_t so[3] = {0, 0, 0}, dor[3] = {(size_t)(Ni + Nr) * 16, 0, 0}, reg[3] = {(size_t)TpM * 16, (size_t)Dm / 4, 1};
        CK(clEnqueueCopyBufferRect(q, useT, res, so, dor, reg, (size_t)TpM * 16, 0, (size_t)NA * 16, 0, 0, 0, 0));
    };
    auto readRows = [&](cl_mem im, int n, int C) {
        std::vector<h16> y((size_t)n * C);
        size_t org[3] = {0, 0, 0}, reg[3] = {(size_t)n, (size_t)C / 8, 1};
        CK(clEnqueueReadImage(q, im, CL_TRUE, org, reg, 0, 0, y.data(), 0, 0, 0));
        std::vector<float> out((size_t)n * C);
        for (int k8 = 0; k8 < C / 8; k8++) for (int r = 0; r < n; r++) for (int j = 0; j < 8; j++)
            out[(size_t)r * C + k8 * 8 + j] = y[((size_t)k8 * n + r) * 8 + j];
        return out;
    };

    // ---- the reference rows' input (once): ComfyUI's token order (patch row, patch col, row cell, pi, col cell, pj, c) ----
    cl_mem Xref = nullptr;
    if (edit) {
        auto lat = rdf(R + "/ref.f32");   // (rh x rw rows of 128): channel c * 4 + pi * 2 + pj
        if ((int)lat.size() != 128 * rh * rw) { fprintf(stderr, "ref.f32 must hold %d x %d rows of 128\n", rh, rw); return 1; }
        std::vector<float> xr((size_t)NA * 512, 0.0f);
        const int gh = rh / 2, gw = rw / 2;
        for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
            float *o = &xr[((size_t)Ni + (size_t)y * gw + x) * 512];
            int k = 0;
            for (int ry = 0; ry < 2; ry++) for (int pi = 0; pi < 2; pi++) for (int rx = 0; rx < 2; rx++) for (int pj = 0; pj < 2; pj++)
                for (int c = 0; c < 32; c++, k++)
                    o[k] = lat[((size_t)(2 * y + ry) * rw + (2 * x + rx)) * 128 + c * 4 + pi * 2 + pj];
        }
        Xref = toX(xr, NA, 512);
    }

    // ---- one step ----
    std::vector<float> xin((size_t)NA * VIN, 0.0f);
    cl_mem Xin = nullptr;
    auto step = [&](const std::vector<float> &x, float s) {
        modsFor(s);
        for (int r = 0; r < Ni; r++) std::copy(x.begin() + (size_t)r * 128, x.begin() + (size_t)(r + 1) * 128, xin.begin() + (size_t)r * VIN);
        if (Xin) clReleaseMemObject(Xin);
        Xin = toX(xin, NA, VIN);
        linear(3, "x_in", Xin, "x_in", NA, Dm, VIN, res, nullptr, 0, Ni);
        if (edit) linear(3, "r_in", Xref, "r_in", NA, Dm, 512, res, nullptr, Ni, Ni + Nr);
        promptIn();
        for (int b = 0; b < NB; b++) {
            const std::string p = "b" + std::to_string(b) + ".";
            streamer.use(b, NB);
            auto &m = mv[b];
            normLinear(0, "qkv", res, bZero, m[0], p + "qkv", NA, 3 * Dm, Dm, QKV);
            attnPrep(QKV, NA, 0, NA, 0, Dm / 8, 2 * Dm / 8, w(p + "qn"), w(p + "kn"), useP, useQ);
            attnCore(NA, O, useValid);
            linear(0, "o", O, p + "o", NA, Dm, Dm, A);
            rmsAdd(A, res, m[1], NA, Dm, 0, NA);
            normLinear(4, "mlp_in", res, bZero, m[2], p + "mlp_in", NA, 2 * F, Dm, Hh);
            linear(0, "down", Hh, p + "down", NA, Dm, F, A);
            rmsAdd(A, res, m[3], NA, Dm, 0, NA);
        }
        LNNEXT = 1; LNEPS = 1e-6f;   // the output layer's own norm: a layer norm, eps 1e-6
        normLinear(0, "out", res, bZero, bOs, "out", NA, 128, Dm, Yout, nullptr, 0, Ni);
        LNNEXT = 0; LNEPS = 1e-5f;
        return readRows(Yout, Ni, 128);
    };

    auto x = rdf(R + "/noise.f32"), sg = rdf(R + "/sigmas.f32");
    if ((int)x.size() != Ni * 128) { fprintf(stderr, "noise.f32 must hold %d x 128\n", Ni); return 1; }
    sg.push_back(0.0f);
    if (getenv("DRAW")) {
        if (sg[0] != 1.0f) for (auto &v : x) v *= sg[0];   // levels starting below 1: the noise scaled to the first
        double total = 0;
        auto dir = [&](const std::vector<float> &x, float s) { clFinish(q); return step(x, s); };
        if (guided) drawNeg = [&](const std::vector<float> &x, float s, std::vector<float> &v) {
            useT = resTn; useP = bPn; useQ = bQn; useValid = Ni + Nr + Tn;
            v = dir(x, s);
            useT = resT; useP = bP; useQ = bQ; useValid = Ni + Nr + T;
            return v.size() == x.size();
        };
        const bool drew = drawSteps(x, sg, samp::EULER, dir, nullptr, nullptr, &total);
        drawNeg = nullptr;
        if (!drew) return 1;
        FILE *f = fopen((R + "/draw.f32").c_str(), "wb");
        fwrite(x.data(), 4, x.size(), f); fclose(f);
        printf("drawing: %.1f s of steps, latent in %s/draw.f32\n", total / 1000, R.c_str());
        return 0;
    }
    if (sg[0] != 1.0f) for (auto &v : x) v *= sg[0];
    const std::vector<float> o = step(x, sg[0]);
    if (FILE *vf = fopen((R + "/out.f32").c_str(), "rb")) {
        fclose(vf);
        printf("  first step     error %.5f\n", relerr(o, rdf(R + "/out.f32")));
    }
    if (const char *d = getenv("DUMPOUT"))   // the first step's direction, for the LoRA checks
        if (FILE *f = fopen(d, "wb")) { fwrite(o.data(), 4, o.size(), f); fclose(f); }
    tsum.clear();
    for (int l = 0; l < loops; l++) {
        clFinish(q); auto a = std::chrono::steady_clock::now();
        step(x, sg[0]);
        clFinish(q);
        printf("step %d: %.1f ms\n", l, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
    }
    if (prof) {
        double tot = 0; for (auto &kv : tsum) tot += kv.second;
        for (auto &kv : tsum) printf("  %-12s %8.1f ms  %4.1f%%\n", kv.first.c_str(), kv.second / loops, 100 * kv.second / tot);
    }
    return 0;
}

}  // namespace ideogram
