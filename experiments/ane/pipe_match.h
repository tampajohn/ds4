// Rotate first position and predecessor across four arms. Compare both
// the admission distribution and continuation after another decode step.
static int pipe_match(ds4_engine *e, int ctx, ds4_session_snapshot *snapshot,
                      ds4_decode_item *batch, repair_case *cases, int count) {
    const int width = bench_pack_cap;
    if (count != 2 * width || !getenv("DS4_PLE_KIND") || getenv("DS4_PLE_LOGITS") ||
        getenv("DS4_FRONT_ONLY")) fail("pipeline match configuration");
    static const int order[4][4] = {{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
    ple_pack *p = xcalloc(1, sizeof(*p));
    ple_open(p);
    float *mapping = p->shared;
    char err[512] = {0};
    int ids[16], parents[4][32];
    size_t bytes = DS4_N_VOCAB * sizeof(float);
    unsigned char *scores = xmalloc(bytes * count * 4);
    ds4_qwen4_gpu_graph *g = &batch[0].session->qwen4_graph;
    size_t hist = ds4_gpu_tensor_bytes(g->layer_lin_hist[0]);
    size_t state = ds4_gpu_tensor_bytes(g->layer_lin_state[0]);
    // The depth sweep compares unsplit, then concurrent rejoin at layers 1, 2 and 3.
    const bool sweep = getenv("DS4_PIPE_COMPARE") != NULL;
    const unsigned checked = sweep ? 2 : pipe_depth;
    size_t ple = checked ? ds4_gpu_tensor_bytes(g->ple_hist) : 0;
    size_t stride = (checked + 1) * (hist + state) + ple;
    size_t cache = width * stride;
    unsigned char *saved = xmalloc(4 * cache);
    bench_live = true;
    printf("{\"c\":%d,\"sweep\":%d,\"cycles\":[", count, sweep);
    for (int rep = 0; rep <= 8; rep++) {
        printf("%s{\"runs\":[", rep ? "," : "");
        for (int side = 0; side < 4; side++) {
            const int arm = order[rep % 4][side];
            pipe_mode = sweep ? (arm ? PIPE_OVERLAP : PIPE_WHOLE) : arm;
            if (sweep) pipe_depth = arm ? arm - 1 : 0;
            pipe_totals = (pipe_metrics){0};
            p->shared = pipe_mode == PIPE_GPU ? NULL : mapping;
            request_state req[32] = {0};
            flow_metrics m = {0};
            for (int i = 0; i < count; i++) {
                ds4_session *s = batch[i].session;
                if (ds4_session_load_snapshot(s, snapshot, err, sizeof(err))) fail(err);
                memcpy(req[i].history, s->qwen4_graph.ple_prev, sizeof(req[i].history));
                if (i < width) ids[i] = i;
                else batch[i].token = ds4_session_argmax(s);
            }
            repair_case *jobs = cases + width * ((rep / 2) % 2);
            double begin = now_sec(), admission = 0;
            ple_prepare(p, e, req, jobs, count, ids, width);
            p->decode_start = now_sec();
            if (ds4_sessions_eval_batch(batch + width, width, err, sizeof(err))) fail(err);
            p->decode_end = now_sec();
            live_admit(e, ctx, req, batch, jobs, count, ids, width, 1, begin, false, &m, &admission, p);
            double wall = now_sec() - begin;
            printf("%s{\"mode\":%d,\"seconds\":%.9f,\"admission\":%.9f,", side ? "," : "", arm, wall, admission);
            pipe_stats(&pipe_totals);
            printf("\"decode\":%.9f}", p->decode_end - p->decode_start);
            fflush(stdout);
            for (int i = 0; i < width; i++) {
                g = &batch[i].session->qwen4_graph;
                unsigned char *dst = saved + cache * arm + i * stride;
                for (unsigned il = 0; il <= checked; il++) {
                    if (!ds4_gpu_tensor_read(g->layer_lin_hist[il], 0, dst, hist) ||
                        !ds4_gpu_tensor_read(g->layer_lin_state[il], 0, dst + hist, state)) fail("state read");
                    dst += hist + state;
                }
                if (ple && !ds4_gpu_tensor_read(g->ple_hist, 0, dst, ple)) fail("PLE state read");
                batch[i].token = req[i].parent;
            }
            for (int pass = 0; pass < 2; pass++) {
                if (pass && ds4_sessions_eval_batch(batch, width, err, sizeof(err))) fail(err);
                for (int i = 0; i < width; i++) {
                    int j = width * pass + i;
                    parents[arm][j] = ds4_session_argmax(batch[i].session);
                    memcpy(scores + bytes * (count * arm + j), batch[i].session->logits, bytes);
                }
            }
        }
        printf("],\"comparisons\":[");
        for (int k = 0; k < 3; k++) {
            int top = 0, diff = 0;
            for (int j = 0; j < count; j++) {
                top += parents[k][j] != parents[PIPE_OVERLAP][j];
                diff += memcmp(scores + bytes * (count*k+j), scores + bytes * (count*PIPE_OVERLAP+j), bytes) != 0;
            }
            printf("%s{\"mode\":%d,\"top\":%d,\"scores\":%d,\"state_equal\":%s}", k ? "," : "", k, top, diff,
                   memcmp(saved + k*cache, saved + PIPE_OVERLAP*cache, cache) ? "false" : "true");
        }
        printf("]}");
    }
    const unsigned expected = sweep ? 36 : 27;
    if (bench_ple_used != expected * width * 128 || p->calls != (int)expected) fail("pipeline coverage");
    puts("]}");
    rs_close(p->queue);
    live_project(0, mapping);
    munmap(mapping, STAGE_BYTES);
    free(p);
    free(scores);
    free(saved);
    ds4_session_snapshot_free(snapshot);
    for (int i = 0; i < count; i++) ds4_session_free(batch[i].session);
    ds4_engine_close(e);
    return 0;
}
