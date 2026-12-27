/* Experimental static sides of block zero. Never redirect decode. Offsets
 * are in units of block_stride floats and match rust/block.swift. */
#define block_stride (128u * bench_pack_cap)
extern double live_project(int, float *);
static struct {
    float *planes;
    const uint32_t *tokens;
    unsigned n, front_rows, tail_rows;
    bool full;
    double fence, service, core, upload;
} block0;

static bool block_write(ds4_gpu_tensor *dst, unsigned plane, unsigned width) {
    return ds4_gpu_tensor_write(dst, 0, block0.planes + block_stride * plane,
                                (uint64_t)block0.n * width * sizeof(float));
}

static bool block_front(ds4_qwen4_gpu_graph *g, const qwen4_batch_member *mem, int count, unsigned n) {
    if (!block0.planes || block0.n != n || n != 128u * count || n > block_stride)
        return false;
    for (int i = 0; i < count; i++)
        if (!mem[i].suffix || mem[i].n != 128 || mem[i].row0 != 128u * i ||
            memcmp(mem[i].suffix, block0.tokens + mem[i].row0, 128 * sizeof(int)))
            return false;
    double t = now_sec();
    bool ok = block_write(g->qkv, 2048, 8192) && block_write(g->z, 10240, 4096) &&
              block_write(g->gb, 14336, 32) && block_write(g->ga, 14368, 32) &&
              block_write(g->inj, 14400, 128);
    block0.upload += now_sec() - t;
    if (ok) block0.front_rows += n;
    return ok;
}

#ifdef DS4_PIPE_ZERO
extern void pipe_start(int, int, float *);
extern double pipe_join(void);
static unsigned early_rows;
#endif
static bool block_tail(ds4_qwen4_gpu_graph *g, unsigned n, const ds4_model *m,
                       const uint32_t *ids, bool *ngrams_staged) {
    double t = now_sec();
    if (!ds4_gpu_end_commands() ||
        !ds4_gpu_tensor_read(g->lin_o, 0, block0.planes + 14528u * block_stride, (uint64_t)n * 4096 * sizeof(float)))
        return false;
    double begin = now_sec();
    block0.fence += begin - t;
#ifdef DS4_PIPE_ZERO
    if (getenv("DS4_EARLY_GATHER")) {
        pipe_start(0, n / 128, block0.planes);
        bool loaded = qwen4_batch_stage_ngrams(n, m, g, ids);
        block0.core += pipe_join();
        if (!loaded) return false;
        *ngrams_staged = true;
        early_rows += n;
    } else
#else
    (void)m; (void)ids; (void)ngrams_staged;
#endif
        block0.core += live_project(-(int)(n / 128), block0.planes);
    t = now_sec();
    block0.service += t - begin;
    bool ok = block_write(g->R, 18624, 8192) && block_write(g->mixed, 26816, 2048) &&
              block_write(g->sh_out, 28864, 2048) && block_write(g->inj, 14400, 128);
    block0.upload += now_sec() - t;
    if (ok) block0.tail_rows += n;
    return ok && ds4_gpu_begin_commands();
}
