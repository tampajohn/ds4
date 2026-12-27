// Rotate first position and predecessor across four arms. Compare both
// the admission distribution and continuation after another decode step.
static int pipe_match(ds4_engine *e, int ctx, ds4_session_snapshot *snapshot,
                      ds4_decode_item *batch, repair_case *cases, int count) {
    if (count != 16 || !getenv("DS4_PLE_KIND") || getenv("DS4_PLE_LOGITS") ||
        getenv("DS4_FRONT_ONLY")) fail("pipeline match configuration");
    static const int order[4][4] = {{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
    ple_pack *p = xcalloc(1, sizeof(*p));
    ple_open(p);
    float *mapping = p->shared;
    char err[512] = {0};
    int ids[8], parents[4][16];
    size_t bytes = DS4_N_VOCAB * sizeof(float);
    unsigned char *scores = xmalloc(bytes * 16 * 4);
    ds4_qwen4_gpu_graph *g = &batch[0].session->qwen4_graph;
    size_t hist = ds4_gpu_tensor_bytes(g->layer_lin_hist[0]);
    size_t state = ds4_gpu_tensor_bytes(g->layer_lin_state[0]);
    size_t cache = 8 * (hist + state);
    unsigned char *saved = xmalloc(4 * cache);
    bench_live = true;
    printf("{\"c\":16,\"cycles\":[");
    for (int rep = 0; rep <= 8; rep++) {
        printf("%s{\"runs\":[", rep ? "," : "");
        for (int side = 0; side < 4; side++) {
            pipe_mode = order[rep % 4][side];
            pipe_totals = (pipe_metrics){0};
            p->shared = pipe_mode == PIPE_GPU ? NULL : mapping;
            request_state req[16] = {0};
            flow_metrics m = {0};
            for (int i = 0; i < 16; i++) {
                ds4_session *s = batch[i].session;
                if (ds4_session_load_snapshot(s, snapshot, err, sizeof(err))) fail(err);
                memcpy(req[i].history, s->qwen4_graph.ple_prev, sizeof(req[i].history));
                if (i < 8) ids[i] = i;
                else batch[i].token = ds4_session_argmax(s);
            }
            repair_case *jobs = cases + 8 * ((rep / 2) % 2);
            double begin = now_sec(), admission = 0;
            ple_prepare(p, e, req, jobs, count, ids, 8);
            p->decode_start = now_sec();
            if (ds4_sessions_eval_batch(batch + 8, 8, err, sizeof(err))) fail(err);
            p->decode_end = now_sec();
            live_admit(e, ctx, req, batch, jobs, count, ids, 8, 1, begin, false, &m, &admission, p);
            double wall = now_sec() - begin;
            printf("%s{\"mode\":%d,\"seconds\":%.9f,\"admission\":%.9f,", side ? "," : "", pipe_mode, wall, admission);
            pipe_stats(&pipe_totals);
            printf("\"decode\":%.9f}", p->decode_end - p->decode_start);
            fflush(stdout);
            for (int i = 0; i < 8; i++) {
                g = &batch[i].session->qwen4_graph;
                unsigned char *dst = saved + cache * pipe_mode + i * (hist + state);
                if (!ds4_gpu_tensor_read(g->layer_lin_hist[0], 0, dst, hist) ||
                    !ds4_gpu_tensor_read(g->layer_lin_state[0], 0, dst + hist, state)) fail("state read");
                batch[i].token = req[i].parent;
            }
            for (int pass = 0; pass < 2; pass++) {
                if (pass && ds4_sessions_eval_batch(batch, 8, err, sizeof(err))) fail(err);
                for (int i = 0; i < 8; i++) {
                    int j = 8 * pass + i;
                    parents[pipe_mode][j] = ds4_session_argmax(batch[i].session);
                    memcpy(scores + bytes * (16 * pipe_mode + j), batch[i].session->logits, bytes);
                }
            }
        }
        printf("],\"comparisons\":[");
        for (int k = 0; k < 3; k++) {
            int top = 0, diff = 0;
            for (int j = 0; j < 16; j++) {
                top += parents[k][j] != parents[PIPE_OVERLAP][j];
                diff += memcmp(scores + bytes * (16*k+j), scores + bytes * (16*PIPE_OVERLAP+j), bytes) != 0;
            }
            printf("%s{\"mode\":%d,\"top\":%d,\"scores\":%d,\"state_equal\":%s}", k ? "," : "", k, top, diff,
                   memcmp(saved + k*cache, saved + PIPE_OVERLAP*cache, cache) ? "false" : "true");
        }
        printf("]}");
    }
    if (bench_ple_used != 27 * 1024 || p->calls != 27) fail("pipeline coverage");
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
