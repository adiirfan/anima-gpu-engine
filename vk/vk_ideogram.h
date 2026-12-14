// Ideogram 4.6 dev on Vulkan (width 4608, 18 heads of 256, 34 blocks b0..b33, SwiGLU 12288), the same test folders and
// file as the OpenCL engine (model_ideogram.h, which explains the layout). Rows every step: [picture Ni | reference Nr
// | prompt]; every row carries the step's modulation; prompt rows after the real ones are padding (no key weight).
// Once per prompt: the reader's 13 taps RMS-normed on the processor, then llm_cond_proj one tap (4096 inputs) at a time.
// The time-step layers run as small multiplies (gemv); their LoRA parts are applied on the processor.
//   env: DRAW=1 (whole picture from noise.f32 along sigmas.f32 into draw.f32)
#pragma once
#include "vkops.h"
#include "../drawsamp.h"

namespace ideogram {
static const int NB = 34, Dm = 4608, HEADS = 18, HDm = 256, F = 12288, FEAT = 53248, TAPS = 13, ADA = 512, VIN = 256;
static const int IMG_OFFSET = 65536, EDIT_DROP = 3;

// as model_ideogram.h: P = [cos, cos], Q = [-sin, sin]; frequency i on the time axis, every third from 1 / 2 on height /
// width inside 3 * section (24 / 20 / 20)
static void rope(const std::vector<float> &pos3, int n, std::vector<float> &P, std::vector<float> &Q) {
    const int half = HDm / 2, sec[3] = {24, 20, 20};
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

static int run(const std::string &Rd, int loops) {
    if (autoDeclines("b0.qkv")) return 3;
    const bool stream = streamWanted();
    if (stream) streamOf = [](const std::string &n) { int b; char suf[32]; return sscanf(n.c_str(), "b%d.%31s", &b, suf) == 2 ? b : -1; };
    auto t0 = std::chrono::steady_clock::now();
    int T = 0, h = 0, wd = 0, rh = 0, rw = 0;
    if (FILE *f = fopen((Rd + "/info.txt").c_str(), "r")) {
        if (fscanf(f, "%d %d %d", &T, &h, &wd) != 3) T = 0;
        if (fscanf(f, "%d %d", &rh, &rw) != 2) rh = rw = 0;
        fclose(f);
    }
    if (!T) { fprintf(stderr, "%s/info.txt missing or bad\n", Rd.c_str()); return 1; }
    const bool edit = rh > 0 && rw > 0;
    if (edit && (rh % 2 || rw % 2)) { fprintf(stderr, "the reference latent needs even sides\n"); return 1; }
    const int Ni = h * wd, Nr = edit ? (rh / 2) * (rw / 2) : 0;
    if (Ni % 8 || Nr % 8) { fprintf(stderr, "picture and reference row counts must be multiples of 8\n"); return 1; }
    const bool guided = drawGuidance() > 1.0f && fexists(Rd + "/nctx.f32");
    std::vector<float> ctx = rdf(Rd + "/ctx.f32"), nctx;
    if (guided) nctx = rdf(Rd + "/nctx.f32");
    int Tn = (int)(nctx.size() / FEAT);
    if (guided && !Tn) { fprintf(stderr, "nctx.f32 holds no prompt rows\n"); return 1; }
    if ((int)(ctx.size() / FEAT) < T) { fprintf(stderr, "ctx.f32 needs %d x %d numbers\n", T, FEAT); return 1; }
    if (edit) {   // references continue the user turn: the prompt's trailing "<|im_start|>assistant\n" (3 rows) goes
        T -= EDIT_DROP; if (guided) Tn -= EDIT_DROP;
        if (T < 1 || (guided && Tn < 1)) { fprintf(stderr, "an edit prompt needs more than %d rows\n", EDIT_DROP); return 1; }
    }
    const int TpM = std::max((T + 7) / 8 * 8, (Tn + 7) / 8 * 8), NA = Ni + Nr + TpM, Na = pad128(NA);
    HDv = HDm; QKEPSv = 1e-5f; RAEPSv = 1e-5f;
    vk::Graph::Chunk = 4;   // its blocks are heavy: short command buffers, so the phone driver never thinks the chip hung (vkrt.h)
    LHOSTSUF = ".mod";   // LoRAs on the time-step layers: applied in modsFor, not as tables
    const int hc = headsPerPass(HEADS, Na);
    printf("%dx%d %s: %d picture + %d reference rows, prompt %d (rows %d), attention over %d rows, %d heads at a time\n",
           wd * 16, h * 16, edit ? "edit" : "picture", Ni, Nr, T, TpM, Na, hc);

    // ---- rotations: picture at IMG_OFFSET, references from the prompt length t on, prompt rows i (all three axes) ----
    auto ropeFor = [&](int t) {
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
        return std::make_pair(up(P.data(), P.size() * 4), up(Q.data(), Q.size() * 4));
    };
    auto pq = ropeFor(T), pqn = guided && edit && Tn != T ? ropeFor(Tn) : pq;

    // ---- work buffers ----
    auto zeroed = [](size_t bytes) { Buf b = vk::buf(bytes); memset(b.map, 0, bytes); return b; };
    Buf res = vk::buf((size_t)NA * Dm * 4), resT = zeroed((size_t)TpM * Dm * 4), resTn;
    if (guided) resTn = zeroed((size_t)TpM * Dm * 4);
    Buf QKV = vk::buf((size_t)NA * 3 * Dm * 2), O = zeroed((size_t)Na * Dm * 2), A = vk::buf((size_t)NA * Dm * 2);
    Buf Hh = vk::buf((size_t)NA * F * 2), Yout = vk::buf((size_t)Ni * 128 * 2), Xin = zeroed((size_t)Ni * VIN * 2), Xref;
    Buf Qh = zeroed((size_t)HEADS * Na * HDm * 2), Kh = zeroed((size_t)HEADS * Na * HDm * 2), Vh = zeroed((size_t)HEADS * Na * HDm * 2);
    Buf S = vk::buf((size_t)hc * Na * Na * 2);
    scratch(NA, F);
    Buf bE = vk::buf(Dm * 4), bT1 = vk::buf(Dm * 4), bT2 = vk::buf(Dm * 4), bPre = vk::buf(ADA * 4), bA = vk::buf(ADA * 4), bSA = vk::buf(ADA * 4);
    Buf bOs = vk::buf(Dm * 4), mraw = vk::buf((size_t)NB * 4 * Dm * 4), mAll = vk::buf((size_t)NB * 4 * Dm * 4);
    Buf zero = zeroed(Dm * 4), ones = vk::buf(Dm * 4);
    for (int k = 0; k < Dm; k++) ((float *)ones.map)[k] = 1.0f;
    auto mv = [&](int b, int j) { return R(mAll, ((size_t)b * 4 + j) * Dm * 4, Dm * 4); };
    auto vec = [&](const std::string &n) { return (const float *)ft(n).src; };
    const float qscale = 1.0f / sqrtf((float)HDm);
    const size_t rowD4 = (size_t)Dm * 4;
    Ref none = R(dummy);
    loraFor("");   // reads the LoRA file now (its time-step parts are needed before the first table)
    for (auto &kv : LHOST) for (auto &e : kv.second)
        if (e.k != ADA || e.row < 0 || e.row + e.rows > 4 * Dm) { fprintf(stderr, "LoRA: %s does not fit the time-step layer\n", kv.first.c_str()); return 1; }

    // ---- graph 1: the prompt rows (once per prompt): normed on the processor, llm_cond_proj one tap at a time ----
    const float *cn = vec("cond_norm");
    std::vector<Buf> Xt, Xtn;
    auto taps = [&](std::vector<float> &c, const int T, std::vector<Buf> &Xt) {
        const int Tp = (T + 7) / 8 * 8;
        for (int t = 0; t < T; t++) {   // llm_cond_norm (eps 1e-6), in double: the last taps reach thousands
            float *r = &c[(size_t)t * FEAT];
            double ss = 0;
            for (int k = 0; k < FEAT; k++) ss += (double)r[k] * r[k];
            const float rs = (float)(1.0 / std::sqrt(ss / FEAT + 1e-6));
            for (int k = 0; k < FEAT; k++) r[k] *= rs * cn[k];
        }
        std::vector<float> xv((size_t)Tp * 4096);
        Xt.resize(TAPS);
        for (int tap = 0; tap < TAPS; tap++) {   // feature h * 13 + tap -> piece "txt<tap>"
            std::fill(xv.begin(), xv.end(), 0.0f);
            for (int t = 0; t < T; t++) for (int k = 0; k < 4096; k++) xv[(size_t)t * 4096 + k] = c[(size_t)t * FEAT + k * TAPS + tap];
            Xt[tap] = vk::buf((size_t)Tp * 4096 * 2);
            putH(Xt[tap], xv.data(), xv.size());
        }
    };
    taps(ctx, T, Xt);
    std::vector<float>().swap(ctx);
    if (guided) { taps(nctx, Tn, Xtn); std::vector<float>().swap(nctx); }
    auto recordPrompt = [&](std::vector<Buf> &Xt, Buf &resT, const int T) {
        const int Tp = (T + 7) / 8 * 8;
        for (int tap = 0; tap < TAPS; tap++) {
            const std::string n = "txt" + std::to_string(tap);
            rotX(n, R(Xt[tap]), 4096, 4096, Tp);
            mulq(tap ? 2 : 3, "txt", n, none, R(resT), tap ? R(ones) : none, Tp);
        }
    };
    vk::Graph gtxt; G = &gtxt;
    recordPrompt(Xt, resT, T);
    vk::Graph gtxtn;
    if (guided) { G = &gtxtn; recordPrompt(Xtn, resTn, Tn); }

    // ---- graphs 2 and 3: the time vector, then (after its SiLUs on the processor) the modulations ----
    vk::Graph gtime; G = &gtime;
    gemv(wh("t1"), R(bE), R(wf("t1.b")), R(bT1), Dm, Dm, 0);
    gemv(wh("t2"), R(bT1), R(wf("t2.b")), R(bT2), Dm, Dm, 1);
    gemv(wh("tp"), R(bT2), R(wf("tp.b")), R(bPre), ADA, Dm, 0);
    vk::Graph gmod; G = &gmod;
    gemv(wh("out_scale"), R(bSA), R(wf("out_scale.b")), R(bOs), Dm, ADA, 0);
    for (int b = 0; b < NB; b++) {
        const std::string p = "b" + std::to_string(b) + ".";
        gemv(wh(p + "mod"), R(bA), R(wf(p + "mod.b")), R(mraw, (size_t)b * 4 * Dm * 4, 4 * Dm * 4), 4 * Dm, ADA, 0);
    }

    // ---- the reference rows' input (once): ComfyUI's token order (patch row, patch col, row cell, pi, col cell, pj, c) ----
    if (edit) {
        auto lat = rdf(Rd + "/ref.f32");   // (rh x rw rows of 128): channel c * 4 + pi * 2 + pj
        if ((int)lat.size() != 128 * rh * rw) { fprintf(stderr, "ref.f32 must hold %d x %d rows of 128\n", rh, rw); return 1; }
        std::vector<float> xr((size_t)Nr * 512);
        const int gh = rh / 2, gw = rw / 2;
        for (int y = 0; y < gh; y++) for (int x = 0; x < gw; x++) {
            float *o = &xr[((size_t)y * gw + x) * 512];
            int k = 0;
            for (int ry = 0; ry < 2; ry++) for (int pi = 0; pi < 2; pi++) for (int rx = 0; rx < 2; rx++) for (int pj = 0; pj < 2; pj++)
                for (int c = 0; c < 32; c++, k++)
                    o[k] = lat[((size_t)(2 * y + ry) * rw + (2 * x + rx)) * 128 + c * 4 + pi * 2 + pj];
        }
        Xref = vk::buf(xr.size() * 2);
        putH(Xref, xr.data(), xr.size());
    }

    // ---- graph 4: one step ----
    auto recordStep = [&](Buf &resT, Buf &bP, Buf &bQ, const int valid) {
        rotX("x_in", R(Xin), VIN, VIN, Ni);
        mulq(3, "x_in", "x_in", none, R(res), none, Ni);
        if (edit) {
            rotX("r_in", R(Xref), 512, 512, Nr);
            mulq(3, "r_in", "r_in", none, R(res, (size_t)Ni * rowD4), none, Nr);
        }
        copyf(R(resT), R(res, (size_t)(Ni + Nr) * rowD4), (size_t)TpM * Dm);
        for (int b = 0; b < NB; b++) {
            const std::string p = "b" + std::to_string(b) + ".";
            if (b) G->mark();   // segment b: block b (the first also the inputs, the last also the output layer)
            rotLn(p + "qkv", R(res), R(zero), mv(b, 0), Dm, NA, 1e-5f, true);
            mulq(0, "qkv", p + "qkv", R(QKV), none, none, NA);
            prep(R(QKV), 3 * Dm, 0, R(wf(p + "qn")), R(bP), R(bQ), R(Qh), NA, Na, HEADS, true, true, qscale, "prep q");
            prep(R(QKV), 3 * Dm, Dm, R(wf(p + "kn")), R(bP), R(bQ), R(Kh), NA, Na, HEADS, true, true, 1.0f, "prep k");
            prep(R(QKV), 3 * Dm, 2 * Dm, none, R(bP), R(bQ), R(Vh), NA, Na, HEADS, false, false, 1.0f, "prep v");
            attend(Qh, Kh, Vh, S, R(O), Na, valid, HEADS, hc, Dm);
            rotX(p + "o", R(O), Dm, Dm, NA);
            mulq(0, "o", p + "o", R(A), none, none, NA);
            rmsadd(R(A), Dm, R(res), mv(b, 1), NA, Dm);
            rotLn(p + "mlp_in", R(res), R(zero), mv(b, 2), Dm, NA, 1e-5f, true);
            mulq(4, "mlp_in", p + "mlp_in", R(Hh), none, none, NA);
            rotX(p + "down", R(Hh), F, F, NA);
            mulq(0, "down", p + "down", R(A), none, none, NA);
            rmsadd(R(A), Dm, R(res), mv(b, 3), NA, Dm);
        }
        rotLn("out", R(res), R(zero), R(bOs), Dm, Ni, 1e-6f, false);   // the output layer's norm is a layer norm
        mulq(0, "out", "out", R(Yout), none, none, Ni);
    };
    vk::Graph gstep; G = &gstep;
    recordStep(resT, pq.first, pq.second, Ni + Nr + T);
    vk::Graph gnstep;
    if (guided) { G = &gnstep; recordStep(resTn, pqn.first, pqn.second, Ni + Nr + Tn); }
    vk::savePipelines();
    printf("setup: %.1f s rearranging weights, %.1f s building shaders\n", tWeights, tKern);
    printf("loaded and recorded in %.1f s: %.0f MB of weights on the chip, %zu dispatches per step\n",
           secsSince(t0), chipBytes / 1e6, gstep.ops.size());
    if (stream) printf("streaming the blocks from storage: %.0f MB of slots\n", slotBytes / 1e6);

    {   // the prompt rows, then the prompt tables and inputs are not needed again
        auto a = std::chrono::steady_clock::now();
        gtxt.run();
        if (guided) gtxtn.run();
        printf("prompt rows %.0f ms\n", secsSince(a) * 1000);
        size_t freed = dropTables([](const std::string &n) { return !n.compare(0, 3, "txt"); });
        for (auto &b : Xt) { freed += b.size; vk::freeBuf(b); }
        for (auto &b : Xtn) { freed += b.size; vk::freeBuf(b); }
        printf("freed %.0f MB used only for the prompt\n", freed / 1e6);
    }

    // noise level s -> every block's four vectors and the output layer's scale - 1
    struct BN { const float *n1, *n2, *f1, *f2; };
    std::vector<BN> bn(NB);
    for (int b = 0; b < NB; b++) {
        const std::string p = "b" + std::to_string(b) + ".";
        bn[b] = {vec(p + "n1"), vec(p + "n2"), vec(p + "f1"), vec(p + "f2")};
    }
    auto silu = [](float v) { return v / (1.0f + expf(-v)); };
    auto modsFor = [&](float s) {
        const int half = Dm / 2;
        const float t = 1e4f * (1.0f - s);
        float *e = (float *)bE.map;
        for (int i = 0; i < half; i++) {
            const float a = t * expf(-(float)i * logf(1e4f) / (half - 1));
            e[i] = sinf(a); e[half + i] = cosf(a);
        }
        gtime.run();
        const float *pre = (const float *)bPre.map;
        float *a = (float *)bA.map, *sa = (float *)bSA.map;
        for (int i = 0; i < ADA; i++) { a[i] = silu(pre[i]); sa[i] = silu(a[i]); }
        gmod.run();
        float *mr = (float *)mraw.map, *all = (float *)mAll.map;
        for (int b = 0; b < NB; b++) {
            float *m = mr + (size_t)b * 4 * Dm;
            auto lh = LHOST.find("b" + std::to_string(b) + ".mod");
            if (lh != LHOST.end()) for (const HostLora &l : lh->second) {   // m += up (down a)
                std::vector<float> tv(l.rank, 0.0f);
                for (int j = 0; j < l.rank; j++) for (int k = 0; k < ADA; k++) tv[j] += l.down[(size_t)j * ADA + k] * a[k];
                for (int r = 0; r < l.rows; r++) {
                    float d = 0; for (int j = 0; j < l.rank; j++) d += l.up[(size_t)r * l.rank + j] * tv[j];
                    m[l.row + r] += d;
                }
            }
            float *o = all + (size_t)b * 4 * Dm;
            const BN &n = bn[b];
            for (int k = 0; k < Dm; k++) {   // scale, gate, scale, gate (gates through tanh)
                o[k] = n.n1[k] * (1.0f + m[k]) - 1.0f;
                o[Dm + k] = n.n2[k] * tanhf(m[Dm + k]);
                o[2 * Dm + k] = n.f1[k] * (1.0f + m[2 * Dm + k]) - 1.0f;
                o[3 * Dm + k] = n.f2[k] * tanhf(m[3 * Dm + k]);
            }
        }
    };

    auto x = rdf(Rd + "/noise.f32"), sg = rdf(Rd + "/sigmas.f32");
    if (x.size() != (size_t)Ni * 128) { fprintf(stderr, "noise.f32 needs %d x 128 numbers\n", Ni); return 1; }
    sg.push_back(0.0f);
    std::vector<float> xin((size_t)Ni * VIN, 0.0f);
    std::vector<std::pair<std::string, double>> times;
    vk::Graph *useStep = &gstep;   // which prompt the step runs on
    auto step = [&](float s, const std::vector<float> &x) {
        vk::Graph &gs = *useStep;
        modsFor(s);
        for (int r = 0; r < Ni; r++) std::copy(x.begin() + (size_t)r * 128, x.begin() + (size_t)(r + 1) * 128, xin.begin() + (size_t)r * VIN);
        putH(Xin, xin.data(), xin.size());
        if (stream) gs.runStreamed([](size_t i) { fillBlock((int)i); }, &times);
        else gs.run(&times);
        return readH(Yout, (size_t)Ni * 128);
    };
    if (sg[0] != 1.0f) for (auto &v : x) v *= sg[0];   // levels starting below 1: the noise scaled to the first
    if (getenv("DRAW")) {
        double total = 0;
        if (guided) drawNeg = [&](const std::vector<float> &x, float s, std::vector<float> &v) {
            useStep = &gnstep; v = step(s, x); useStep = &gstep; return v.size() == x.size();
        };
        const bool drew = drawSteps(x, sg, samp::EULER, [&](const std::vector<float> &x, float s) { return step(s, x); }, nullptr, nullptr, &total);
        drawNeg = nullptr;
        if (!drew) return 1;
        wrf(Rd + "/draw.f32", x.data(), x.size());
        printf("drawing: %.1f s of steps, latent in %s/draw.f32\n", total / 1000, Rd.c_str());
        if (stream) printf("reading blocks from storage: %.1f s in all (alongside the chip); the chip waited for it %zu times\n", tFill, vk::Graph::stalls);
    } else {
        auto v = step(sg[0], x);
        if (fexists(Rd + "/out.f32")) {
            auto ref = rdf(Rd + "/out.f32");
            printf("  first step     error %.5f\n", relerr(v.data(), ref.data(), v.size()));
        }
        if (getenv("VELOUT")) wrf(Rd + "/vel_vk.f32", v.data(), v.size());
        for (int l = 0; l < loops; l++) {
            auto a = std::chrono::steady_clock::now();
            step(sg[0], x);
            printf("step %d: %.1f ms\n", l, secsSince(a) * 1000);
        }
    }
    printTimes(times);
    return 0;
}

}  // namespace ideogram
