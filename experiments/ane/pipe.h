/* Compile only for pipe-rs. A pack is partitioned at a session boundary.
 * Each lane owns disjoint rows of every persistent input/output. Metal
 * scratch can be reused because two Metal batches never run together. */
extern int pipe_end(double *);
extern void pipe_start(int, int, float *);
extern double pipe_wait(double *);

enum { PIPE_GPU, PIPE_WHOLE, PIPE_SERIAL, PIPE_OVERLAP };
static int pipe_mode;
typedef struct {
    double seconds, gpu[4], core[2], overlap[2], wait[2];
    unsigned packs, rows;
} pipe_metrics;
static pipe_metrics pipe_totals;

static void pipe_stats(const pipe_metrics *p) {
    printf("\"pipeline\":{\"seconds\":%.9f,\"packs\":%u,\"rows\":%u,"
           "\"gpu\":[%.9f,%.9f,%.9f,%.9f],\"core\":[%.9f,%.9f],"
           "\"overlap\":[%.9f,%.9f],\"wait\":[%.9f,%.9f]},",
           p->seconds, p->packs, p->rows, p->gpu[0], p->gpu[1], p->gpu[2], p->gpu[3],
           p->core[0], p->core[1], p->overlap[0], p->overlap[1], p->wait[0], p->wait[1]);
}

#define PIPE_FIELDS(X) X(qkv,8192) X(z,4096) X(ga,32) X(gb,32) X(lin_o,4096) \
                       X(R,8192) X(mixed,2048) X(sh_out,2048) X(inj,128)
typedef struct {
    ds4_qwen4_gpu_graph *g;
    unsigned first, count, rows;
} pipe_lane;

static pipe_lane pipe_view(ds4_qwen4_gpu_graph *base, unsigned first, unsigned count) {
    ds4_qwen4_gpu_graph *g = xmalloc(sizeof(*g));
    *g = *base;
#define VIEW(name,width) g->name = qwen4_rows_view(base->name, first * 128, count * 128, width); \
    if (!g->name) abort();
    PIPE_FIELDS(VIEW)
#undef VIEW
    return (pipe_lane){g, first, count, count * 128};
}

static void pipe_free(pipe_lane a) {
#define RELEASE(name,width) ds4_gpu_tensor_free(a.g->name);
    PIPE_FIELDS(RELEASE)
#undef RELEASE
    free(a.g);
}
#undef PIPE_FIELDS

static bool pipe_scan(pipe_lane a, ds4_qwen4_gpu_graph *sessions, const ds4_model *m,
                      const ds4_layer_weights *l, double *interval) {
    ds4_qwen4_gpu_graph *g = a.g;
    for (unsigned i = a.first; i < a.first + a.count; i++) {
        ds4_qwen4_gpu_graph *r = &sessions[i];
        if (!ds4_gpu_qwen4_conv_stream_tensor(r->qkv, r->layer_lin_hist[0], m->map, m->size,
                l->lin_conv->abs_offset, 128, DS4_N_LIN_CONV_DIM, DS4_N_LIN_CONV, true)) return false;
    }
    if (!ds4_gpu_qwen4_gdn_prep_tensor(g->qkv, g->ga, g->gb, m->map, m->size,
            l->lin_a->abs_offset, l->lin_dt_bias->abs_offset, a.rows, DS4_N_LIN_K_HEAD,
            DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM)) return false;
    for (unsigned i = a.first; i < a.first + a.count; i++) {
        ds4_qwen4_gpu_graph *r = &sessions[i];
        if (!ds4_gpu_qwen4_gdn_scan_tensor(r->lin_o, r->layer_lin_state[0], r->qkv, r->ga,
                r->gb, 128, DS4_N_LIN_K_HEAD, DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM,
                NULL, 0u, NULL, 1u)) return false;
    }
    return ds4_gpu_qwen4_gdn_out_tensor(g->lin_o, g->z, m->map, m->size, l->lin_norm->abs_offset,
               a.rows, DS4_N_LIN_V_HEAD, DS4_N_LIN_HEAD_DIM, DS4_RMS_EPS) &&
           pipe_end(interval) && ds4_gpu_tensor_read(g->lin_o, 0,
               block0.planes + 14528u * 1024 + a.first * 128u * 4096, (uint64_t)a.rows * 4096 * 4);
}

static bool pipe_experts(pipe_lane a, const ds4_model *m, const ds4_layer_weights *l, double *interval) {
    double t = now_sec();
#define SEND(name,plane,width) ds4_gpu_tensor_write(a.g->name, 0, \
    block0.planes + (plane)*1024u + a.first*128u*(width), (uint64_t)a.rows*(width)*sizeof(float))
    bool ok = SEND(R,18624,8192) && SEND(mixed,26816,2048) && SEND(sh_out,28864,2048) &&
              SEND(inj,14400,128);
#undef SEND
    block0.upload += now_sec() - t;
    block_shared = true;
    ok = ok && ds4_gpu_begin_commands() && qwen4_graph_moe(a.g, m, l, 0, a.rows) && pipe_end(interval);
    block_shared = false;
    return ok;
}

static void pipe_collect(unsigned index, pipe_lane a, const double *gpu) {
    double stamps[16], t = now_sec();
    block0.core += pipe_wait(stamps);
    pipe_totals.wait[index] += now_sec() - t;
    block0.tail_rows += a.rows;
    for (unsigned i = 0; i < a.count; i++) {
        double lo = stamps[2*i], hi = stamps[2*i+1];
        pipe_totals.core[index] += hi - lo;
        if (gpu) pipe_totals.overlap[index] += fmax(0, fmin(hi, gpu[1]) - fmax(lo, gpu[0]));
    }
}

static bool pipe_split(ds4_qwen4_gpu_graph *g, ds4_qwen4_gpu_graph *sessions,
                       const ds4_model *m, const ds4_layer_weights *l, unsigned count) {
    double begin = now_sec(), gpu[4][2] = {{0}};
    unsigned cut = count / 2;
    pipe_lane a = pipe_view(g, 0, cut), b = pipe_view(g, cut, count - cut);
    bool parallel = pipe_mode == PIPE_OVERLAP;
    bool ok = pipe_scan(a, sessions, m, l, gpu[0]);
    if (ok) {
        pipe_start(a.first, a.count, block0.planes);
        if (!parallel) pipe_collect(0, a, NULL);
        ok = ds4_gpu_begin_commands() && pipe_scan(b, sessions, m, l, gpu[1]);
        if (parallel) pipe_collect(0, a, gpu[1]);
    }
    if (ok) {
        pipe_start(b.first, b.count, block0.planes);
        if (!parallel) pipe_collect(1, b, NULL);
        ok = pipe_experts(a, m, l, gpu[2]);
        if (parallel) pipe_collect(1, b, gpu[2]);
    }
    if (ok) ok = pipe_experts(b, m, l, gpu[3]);
    pipe_free(a);
    pipe_free(b);
    for (int i = 0; i < 4; i++) pipe_totals.gpu[i] += gpu[i][1] - gpu[i][0];
    pipe_totals.packs++;
    pipe_totals.rows += count * 128;
    pipe_totals.seconds += now_sec() - begin;
    return ok && ds4_gpu_begin_commands();
}
