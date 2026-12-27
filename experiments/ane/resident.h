/* Keep the model open between trials. Each trial restores every session
 * from the same prefix snapshot and owns a fresh set of repair cases. */
static int resident_trials(ds4_engine *e, int ctx, int context, int width, repair_case *cases,
                           ds4_decode_item *batch, ds4_session_snapshot *snapshot, double build,
                           double restore) {
    const char *seq = getenv("DS4_SEQUENCE");
    if (!seq || !*seq || strspn(seq, "gbhaucfsmwx") != strlen(seq) || !getenv("DS4_PLE_KIND") ||
        !getenv("DS4_PLE_LOGITS") || getenv("DS4_FRONT_ONLY") || getenv("DS4_PLE_MATCH") ||
        !getenv("DS4_LIVE")) fail("invalid trial sequence");
    char *bundle = strdup(getenv("DS4_PLE_KIND")), *prefix = strdup(getenv("DS4_PLE_LOGITS"));
    if (!bundle || !prefix) fail("sequence variables");
    char *order = strdup(seq);
    if (!order) fail("sequence order");
    int count = 2 * width;
    for (int i = 0; order[i]; i++) {
        char mode = order[i], path[1024], err[512] = {0};
        bool cached = mode == 'c' || mode == 'f' || mode == 's' || mode == 'x';
        full_admission = mode == 'w' || mode == 'x';
        stagger = mode == 's' || mode == 'm';
        bool tail = mode == 'h' || mode == 'c';
        bool ane = cached || mode == 'h' || mode == 'a';
        front_reset(cached);
        bool optimized = mode != 'b';
        if (snprintf(path, sizeof(path), "%s-%d.f32", prefix, i) >= (int)sizeof(path))
            fail("sequence path");
        if (setenv("DS4_PLE_LOGITS", path, 1) ||
            (ane ? setenv("DS4_PLE_KIND", bundle, 1) : unsetenv("DS4_PLE_KIND")) ||
            (ane && !tail ? setenv("DS4_FRONT_ONLY", "1", 1) : unsetenv("DS4_FRONT_ONLY")) ||
            (tail ? setenv("DS4_EARLY_GATHER", "1", 1) : unsetenv("DS4_EARLY_GATHER")) ||
            (optimized ? setenv("DS4_MERGE_DECODE", "1", 1) : unsetenv("DS4_MERGE_DECODE")))
            fail("sequence configuration");
        pipe_mode = ane ? PIPE_WHOLE : PIPE_GPU;
        pipe_fused = optimized && mode != 'u';
        memset(&block0, 0, sizeof(block0));
        bench_ple_used = block_shared_rows = early_rows = 0;
        if (i) {
            double start = now_sec();
            for (int j = 0; j < count; j++) {
                batch[j].token = 0;
                if (ds4_session_load_snapshot(batch[j].session, snapshot, err, sizeof(err))) fail(err);
            }
            restore = now_sec() - start;
        }
        repair_case *trial = xmalloc(sizeof(*trial) * count * 3);
        memcpy(trial, cases, sizeof(*trial) * count * 3);
        fprintf(stderr, "trial %d %c\n", i, mode);
        live_jobs(e, ctx, context, width, true, trial, batch, build, restore);
        free(trial);
        fflush(stdout);
    }
    front_reset(false);
    if (block_opened) live_project(0, NULL);
    for (int i = 0; i < count; i++) ds4_session_free(batch[i].session);
    ds4_session_snapshot_free(snapshot);
    ds4_gpu_tensor_free(bench_indices);
    ds4_gpu_tensor_free(bench_scratch);
    ds4_engine_close(e);
    free(bundle);
    free(prefix);
    free(order);
    return 0;
}
