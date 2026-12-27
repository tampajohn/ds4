#ifdef DS4_BLOCK_ZERO
#define STAGE_BYTES (block_stride << 17)
#else
#define STAGE_BYTES (48u << 20)
#endif
/* One outstanding suffix pack. Inputs are derived from a copy of each
 * session's history. Only DS4's ordinary embedding pass advances it. */
typedef struct {
    int n, ids[32], tokens[32][128], fd;
    float *shared, *logits;
    uint32_t rows[4096 * DS4_MAX_PLE_HEADS];
    double decode_start, decode_end, wait, prep, copy;
    double events[192][7];
    int calls;
#ifdef DS4_RUST_LIVE
    void *queue;
    double gather;
#endif
} ple_pack;

#ifdef DS4_RUST_LIVE
extern void *rs_open(void);
extern void rs_submit(void *, const void *, const uint32_t *, int, float *);
extern void rs_finish(void *, double *);
extern void rs_close(void *);
#ifdef DS4_BLOCK_ZERO
extern void block_open(const char *, uint32_t);
#else
extern void live_open(const char *);
#endif
extern double live_project(int, float *);

#ifdef DS4_PIPE_ZERO
#include "token_front.h"
#endif
double live_front(int n, float *planes) {
#ifdef DS4_PIPE_ZERO
    if (front_cache.slot) return front_project(n * 128, planes);
#endif
    return live_project(n, planes);
}

double live_time(void) { return now_sec(); }
bool live_gather(const void *model, const uint32_t *rows, int n, float *planes) {
#ifdef DS4_BLOCK_ZERO
    const ds4_engine *e = model;
#ifdef DS4_PIPE_ZERO
    if (front_cache.slot) return front_gather(e, rows, n * 128, planes);
#endif
    for (int i = 0; i < n * 128; i++) {
        if (rows[i] >= DS4_N_VOCAB) return false;
        qwen4_ref_row(&e->model, e->weights.token_embd, rows[i], planes + i * 2048);
    }
    return true;
#else
    return qwen4_ngram_read(model, rows, n * 128 * DS4_N_PLE_HEADS, planes);
#endif
}
#endif

#ifdef DS4_BLOCK_ZERO
static bool block_opened;
#endif
static void ple_open(ple_pack *p) {
    if (getenv("DS4_PLE_LOGITS"))
        p->logits = xcalloc(192u * DS4_N_VOCAB, sizeof(float));
    if (!getenv("DS4_PLE_KIND"))
        return;
#ifdef DS4_RUST_LIVE
    if (DS4_N_EMBD != 2048 || DS4_N_HC != 4 || DS4_N_PLE_HEADS != 16)
        fail("Rust PLE shape");
#ifdef DS4_BLOCK_ZERO
    if (!block_opened) block_open(getenv("DS4_PLE_KIND"), block_stride);
    block_opened = true;
#else
    live_open(getenv("DS4_PLE_KIND"));
#endif
    p->queue = rs_open();
#ifdef DS4_BLOCK_ZERO
    if (DS4_N_PLE_LAYER != 1 || DS4_N_HC_LOWRANK != 256 || DS4_N_LIN_CONV_DIM != 8192 ||
        DS4_N_LIN_V_HEAD != 32 || DS4_QWEN4_HC_CHUNKS != 8) fail("block zero geometry");
    block0.full = !getenv("DS4_FRONT_ONLY");
#endif
    p->shared = mmap(NULL, STAGE_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
#else
    if (!getenv("DS4_PLE_SOCKET") || !getenv("DS4_PLE_MAP") || !getenv("DS4_FLOW_BULK") ||
        DS4_N_EMBD != 2048 || DS4_N_HC != 4 || DS4_N_PLE_HEADS != 16)
        fail("PLE settings");
    p->fd = atoi(getenv("DS4_PLE_SOCKET"));
    p->shared = mmap(NULL, 48u << 20, PROT_READ | PROT_WRITE, MAP_SHARED, atoi(getenv("DS4_PLE_MAP")), 0);
#endif
    if (p->shared == MAP_FAILED)
        fail("PLE map");
}

static void ple_prepare(ple_pack *p, ds4_engine *e, request_state *req, repair_case *cases, int count,
                        int *ids, int n) {
    if (p->n || n < 1 || n > bench_pack_cap)
        fail("PLE reservation");
    double begin = now_sec();
    p->n = n;
    p->decode_start = p->decode_end = 0;
    for (int j = 0; j < n; j++) {
        int id = ids[j], turn = req[id].turn;
        p->ids[j] = id;
        live_tokens(e, cases + count * (turn / 2) + id, turn, p->tokens[j]);
        if (!p->shared)
            continue;
#ifdef DS4_BLOCK_ZERO
        memcpy(p->rows + 128 * j, p->tokens[j], 128 * sizeof(int));
#else
        int prev[DS4_MAX_PLE_NGRAM];
        memcpy(prev, req[id].history, sizeof(prev));
        for (int t = 0; t < 128; t++)
            qwen4_ple_step(p->tokens[j][t], prev, p->rows + (128 * j + t) * DS4_N_PLE_HEADS);
#endif
    }
    if (p->shared) {
#ifdef DS4_BLOCK_ZERO
        rs_submit(p->queue, e, p->rows, n, p->shared);
#elif defined(DS4_RUST_LIVE)
        rs_submit(p->queue, &e->model, p->rows, n, p->shared);
#else
        uint8_t b = n;
        if (!qwen4_ngram_read(&e->model, p->rows, n * 128 * DS4_N_PLE_HEADS, p->shared) ||
            !bench_transfer(p->fd, &b, 1, true))
            fail("PLE submit");
#endif
    }
    p->prep += now_sec() - begin;
}

static void ple_finish(ple_pack *p, ds4_engine *e, double start) {
    if (!p->shared)
        return;
    double begin = now_sec(), times[4];
#ifdef DS4_RUST_LIVE
    rs_finish(p->queue, times);
    p->gather += times[3];
#else
    if (!bench_transfer(p->fd, times, 3 * sizeof(double), false))
        fail("PLE response");
#endif
    double loaded = now_sec();
    if (!(times[0] >= start && times[1] >= times[0] && times[1] <= loaded && times[2] >= 0))
        fail("PLE clock");
    p->wait += loaded - begin;
#ifdef DS4_BLOCK_ZERO
    (void)e;
    block0.planes = p->shared;
    block0.n = p->n * 128;
    block0.tokens = p->rows;
#else
    ds4_qwen4_gpu_graph *g = e->qwen4_shared_workspace;
    uint64_t bytes = (uint64_t)p->n * 128 * 2048 * sizeof(float);
    if (!ds4_gpu_tensor_write(g->ple_key, 0, p->shared + 2097152, bytes * 4) ||
        !ds4_gpu_tensor_write(g->ple_val, 0, p->shared + 10485760, bytes))
        fail("PLE upload");
    p->copy += now_sec() - loaded;
    bench_ple_ids = p->rows;
#endif
    double *ev = p->events[p->calls++];
    ev[0] = p->n;
    ev[1] = times[0] - start;
    ev[2] = times[1] - start;
    ev[3] = times[2];
    ev[4] = p->decode_start ? p->decode_start - start : 0;
    ev[5] = p->decode_end ? p->decode_end - start : 0;
    ev[6] = loaded - start;
}

static void ple_print(ple_pack *p) {
    if (!getenv("DS4_PLE_EXPERIMENT"))
        return;
    printf("\"ple_rows\":%u,\"prep_s\":%.9f,\"copy_s\":%.9f,\"wait_s\":%.9f,\"events\":[", bench_ple_used,
           p->prep, p->copy, p->wait);
    for (int i = 0; i < p->calls; i++) {
        double *x = p->events[i];
        printf("%s[%.0f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f]", i ? "," : "", x[0], x[1], x[2], x[3], x[4], x[5],
               x[6]);
    }
    printf("],");
}
