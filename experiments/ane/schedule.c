#define DS4_ANE_BENCH
#include "../../ds4.c"
static char err[512];
static void fail(const char *s) {
    fprintf(stderr, "schedule: %s %s\n", s, err);
    exit(1);
}
#include "pack.h"
static ds4_engine *engine;
static int ctx;
static ds4_session *create(ds4_session_snapshot *ss) {
    ds4_session *s = NULL;
    if (ds4_session_create(&s, engine, ctx) || (ss && ds4_session_load_snapshot(s, ss, err, sizeof(err))))
        fail("create");
    return s;
}
static void append(ds4_session *s, const int *p, int n) {
    ds4_tokens full = {0};
    ds4_tokens_copy(&full, &s->checkpoint);
    for (int j = 0; j < n; j++)
        token_vec_push(&full, p[j]);
    if (ds4_session_sync(s, &full, err, sizeof(err)))
        fail("sync");
    ds4_tokens_free(&full);
}
static void step(ds4_decode_item *b, int c) {
    for (int i = 0; i < c; i++)
        b[i].token = ds4_session_argmax(b[i].session);
    if (ds4_sessions_eval_batch(b, c, err, sizeof(err)))
        fail("decode");
}
static void validate(ds4_session_snapshot *ss, ds4_tokens *src, int c) {
    ds4_decode_item b[8] = {0};
    int n[8], ref[8][32];
    const int *x[8];
    float *logits[8];
    size_t bytes = DS4_N_VOCAB * sizeof(float);
    double elapsed[2] = {0}, worst = 0;
    int same = 0, top = 0;
    for (int mode = 0; mode < 2; mode++) {
        for (int i = 0; i < c; i++) {
            b[i].session = create(ss);
            n[i] = 128;
            x[i] = src->v + 211 * i;
            if (i)
                append(b[i].session, x[i] + 129, i);
        }
        double t = now_sec();
        if (mode)
            pack_suffix(b, x, n, c);
        else
            for (int i = 0; i < c; i++)
                append(b[i].session, x[i], n[i]);
        elapsed[mode] = now_sec() - t;
        for (int i = 0; i < c; i++) {
            float *v = b[i].session->logits;
            if (!mode) {
                logits[i] = xmalloc(bytes);
                memcpy(logits[i], v, bytes);
            } else {
                double a = 0, d = 0;
                for (unsigned k = 0; k < DS4_N_VOCAB; k++) {
                    double z = logits[i][k];
                    a += z * z;
                    d += (v[k] - z) * (v[k] - z);
                }
                if (!isfinite(d) || a <= 0)
                    fail("logits");
                worst = fmax(worst, sqrt(d / a));
                free(logits[i]);
            }
        }
        for (int j = 0; j < 32; j++) {
            step(b, c);
            for (int i = 0; i < c; i++)
                if (!mode)
                    ref[i][j] = b[i].token;
                else if (ref[i][j] == b[i].token) {
                    same++;
                    if (!j)
                        top++;
                }
        }
        for (int i = 0; i < c; i++)
            ds4_session_free(b[i].session);
    }
    printf("{\"width\":%d,\"serial\":%.6f,\"pack\":%.6f,\"max_rel_l2\":%.9g,\"top\":%d,\"matched\":%d}\n", c,
           elapsed[0], elapsed[1], worst, top, same);
    fflush(stdout);
}
#include "dispatch.h"
#include "pack_profile.h"
#include "gdn_match.h"
int main(int argc, char **argv) {
    (void)bench_collect;
    (void)seed_collect;
    (void)seed_submit;
    if (argc != 4)
        return 2;
    int prefix = atoi(argv[3]);
    ctx = prefix + 1024;
    ds4_engine_options opt = {.model_path = argv[1],
                              .backend = DS4_BACKEND_METAL,
                              .n_threads = 1,
                              .context_size = ctx,
                              .prefill_chunk = 1024,
                              .placement_session_count_hint = 32,
                              .share_session_prefill_workspace = true};
    if (ds4_engine_open(&engine, &opt))
        fail("open");
    static char text[500001];
    FILE *f = fopen(argv[2], "rb");
    if (!f || !fread(text, 1, 500000, f))
        fail("source");
    fclose(f);
    ds4_tokens src = {0};
    ds4_tokenize_text(engine, text, &src);
    if (src.len < prefix + 10000 || prefix < 128 || DS4_MODEL_VARIANT != DS4_VARIANT_QWEN4_35B)
        fail("fixture");
    ds4_session *s = create(NULL);
    append(s, src.v, prefix);
    ds4_session_snapshot ss = {0};
    if (ds4_session_save_snapshot(s, &ss, err, sizeof(err)))
        fail("snapshot");
    ds4_session_free(s);
    src.v += prefix;
    if (getenv("DS4_GDN_MATCH")) {
        match_gates(&ss, &src, prefix);
    } else if (getenv("DS4_PACK_PROFILE")) {
        pack_profile(&ss, &src, prefix);
    } else if (getenv("DS4_PACE_RAM")) {
        // Hold residency fixed and bracket paced admission with paired runs.
        int ref[32][16] = {0};
        const int order[] = {0, 1, 5, 5, 1, 0};
        for (int i = 0; i < 6; i++)
            dispatch(&ss, &src, 32, order[i], ref);
    } else if (getenv("DS4_DISPATCH")) {
        int ref[32][16] = {0};
        for (int c = 8; c <= 32; c *= 2)
            for (int m = 0; m < 5; m++)
                dispatch(&ss, &src, c, m, ref);
    } else
        for (int i = 1; i <= 8; i *= 2)
            validate(&ss, &src, i);
    src.v -= prefix;
    ds4_tokens_free(&src);
    ds4_session_snapshot_free(&ss);
    ds4_engine_close(engine);
}
