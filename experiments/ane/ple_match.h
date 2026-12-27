/* Alternate both paths in the same process. Use identical snapshots, arrivals
 * and incumbent tokens on the two visits to each ticket block. */
static int ple_match(ds4_engine *e, int ctx, ds4_session_snapshot *snapshot, ds4_decode_item *batch,
                     repair_case *cases, int count) {
    if (count != 16 || !getenv("DS4_PLE_KIND") || getenv("DS4_PLE_LOGITS"))
        fail("match configuration");
    ple_pack *p = xcalloc(1, sizeof(*p));
    ple_open(p);
    float *mapping = p->shared;
    char err[512] = {0};
    int ids[8], parents[16];
    bench_live = true;
    printf("{\"c\":16,\"pairs\":[");
    for (int pair = 0; pair <= 10; pair++) {
        for (int side = 0; side < 2; side++) {
            bool worker = (pair + side) % 2;
            request_state req[16] = {0};
            flow_metrics m = {0};
            for (int i = 0; i < 16; i++) {
                ds4_session *s = batch[i].session;
                if (ds4_session_load_snapshot(s, snapshot, err, sizeof(err)))
                    fail(err);
                memcpy(req[i].history, s->qwen4_graph.ple_prev, sizeof(req[i].history));
                if (i < 8) {
                    ids[i] = i;
                } else {
                    batch[i].token = ds4_session_argmax(s);
                    if (side && parents[i] != batch[i].token)
                        fail("incumbent mismatch");
                    parents[i] = batch[i].token;
                }
            }
            p->shared = worker ? mapping : NULL;
            double wait = p->wait, copy = p->copy;
            repair_case *jobs = cases + 8 * ((pair / 2) % 2);
            double begin = now_sec(), admission = 0;
            ple_prepare(p, e, req, jobs, count, ids, 8);
            p->decode_start = now_sec();
            if (ds4_sessions_eval_batch(batch + 8, 8, err, sizeof(err)))
                fail(err);
            p->decode_end = now_sec();
            live_admit(e, ctx, req, batch, jobs, count, ids, 8, 1, begin, false, &m, &admission, p);
            double wall = now_sec() - begin;
            int changed = 0;
            for (int i = 0; i < 8; i++) {
                if (side && parents[i] != req[i].parent)
                    changed++;
                parents[i] = req[i].parent;
            }
            double overlap = 0;
            if (worker) {
                double *ev = p->events[p->calls - 1];
                overlap = fmax(0, fmin(ev[2], ev[5]) - fmax(ev[1], ev[4]));
            }
            printf("%s{\"block\":%d,\"worker\":%d,\"seconds\":%.9f,\"decode\":%.9f,\"wait\":%.9f,"
                   "\"copy\":%.9f,\"overlap\":%.9f,\"changed\":%d}",
                   pair || side ? "," : "", pair, worker, wall, p->decode_end - p->decode_start,
                   p->wait - wait, p->copy - copy, overlap, changed);
        }
    }
    if (bench_ple_used != 11 * 1024 || p->calls != 11)
        fail("match coverage");
    printf("],\"ple_rows\":%u}\n", bench_ple_used);
#ifdef DS4_RUST_LIVE
    rs_close(p->queue);
    live_project(0, mapping);
#endif
    munmap(mapping, STAGE_BYTES);
    free(p);
    ds4_session_snapshot_free(snapshot);
    for (int i = 0; i < count; i++)
        ds4_session_free(batch[i].session);
    ds4_engine_close(e);
    return 0;
}
