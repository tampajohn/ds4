/* One outstanding suffix pack. Inputs are derived from a copy of each
 * session's history. Only DS4's ordinary embedding pass advances it. */
typedef struct {
    int n, ids[8], tokens[8][128], fd;
    float *shared, *logits;
    uint32_t rows[1024 * DS4_MAX_PLE_HEADS];
    double decode_start, decode_end, wait, prep, copy;
    double events[192][7];
    int calls;
} ple_pack;

static void ple_open(ple_pack *p) {
    if (getenv("DS4_PLE_LOGITS"))
        p->logits = xcalloc(192u * DS4_N_VOCAB, sizeof(float));
    if (!getenv("DS4_PLE_KIND"))
        return;
    if (!getenv("DS4_PLE_SOCKET") || !getenv("DS4_PLE_MAP") || !getenv("DS4_FLOW_BULK") ||
        DS4_N_EMBD != 2048 || DS4_N_HC != 4 || DS4_N_PLE_HEADS != 16)
        fail("PLE settings");
    p->fd = atoi(getenv("DS4_PLE_SOCKET"));
    p->shared = mmap(NULL, 48u << 20, PROT_READ | PROT_WRITE, MAP_SHARED, atoi(getenv("DS4_PLE_MAP")), 0);
    if (p->shared == MAP_FAILED)
        fail("PLE map");
}

static void ple_prepare(ple_pack *p, ds4_engine *e, request_state *req, repair_case *cases, int count,
                        int *ids, int n) {
    if (p->n || n < 1 || n > 8)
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
        int prev[DS4_MAX_PLE_NGRAM];
        memcpy(prev, req[id].history, sizeof(prev));
        for (int t = 0; t < 128; t++)
            qwen4_ple_step(p->tokens[j][t], prev, p->rows + (128 * j + t) * DS4_N_PLE_HEADS);
    }
    if (p->shared) {
        uint8_t b = n;
        if (!qwen4_ngram_read(&e->model, p->rows, n * 128 * DS4_N_PLE_HEADS, p->shared) ||
            !bench_transfer(p->fd, &b, 1, true))
            fail("PLE submit");
    }
    p->prep += now_sec() - begin;
}

static void ple_finish(ple_pack *p, ds4_engine *e, double start) {
    if (!p->shared)
        return;
    double begin = now_sec(), times[3];
    if (!bench_transfer(p->fd, times, sizeof(times), false))
        fail("PLE response");
    double loaded = now_sec();
    if (!(times[0] >= start && times[1] >= times[0] && times[1] <= loaded && times[2] >= 0))
        fail("PLE clock");
    p->wait += loaded - begin;
    ds4_qwen4_gpu_graph *g = e->qwen4_shared_workspace;
    uint64_t bytes = (uint64_t)p->n * 128 * 2048 * sizeof(float);
    if (!ds4_gpu_tensor_write(g->ple_key, 0, p->shared + 2097152, bytes * 4) ||
        !ds4_gpu_tensor_write(g->ple_val, 0, p->shared + 10485760, bytes))
        fail("PLE upload");
    p->copy += now_sec() - loaded;
    bench_ple_ids = p->rows;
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
