/* Slice the existing Metal timeline at completed pack boundaries. */
static long long trace_bytes(void) {
    const char *path = getenv("DS4_METAL_ENCODER_TIMELINE");
    if (!path)
        return 0;
    struct stat s;
    if (stat(path, &s) || !s.st_size)
        fail("missing timeline");
    return s.st_size;
}

static void pack_profile(ds4_session_snapshot *ss, ds4_tokens *src, int prefix) {
    const int widths[] = {8, 1, 4, 8, 8, 4, 1};
    if (getenv("DS4_GDN_SOCKET")) {
        gate_open();
        gate_trace = true;
        gate.mode = 2;
    }
    for (int pass = 0; pass < (gate_trace ? 1 : 7); pass++) {
        ds4_decode_item b[8] = {0};
        int n[8], c = widths[pass];
        const int *x[8];
        for (int i = 0; i < c; i++) {
            b[i].session = create(ss);
            n[i] = 128;
            x[i] = src->v + 211 * i;
        }
        long long start = trace_bytes();
        double ng = bench_ngram_time, t = now_sec();
        pack_suffix(b, x, n, c);
        double elapsed = now_sec() - t;
        long long end = trace_bytes();
        printf("{\"context\":%d,\"pass\":%d,\"width\":%d,\"start\":%lld,\"end\":%lld,"
               "\"seconds\":%.9f,\"ngram\":%.9f,\"top\":[",
               prefix, pass, c, start, end, elapsed, bench_ngram_time - ng);
        for (int i = 0; i < c; i++) {
            printf("%s%d", i ? "," : "", ds4_session_argmax(b[i].session));
            ds4_session_free(b[i].session);
        }
        if (gate_trace) {
            printf("],\"intervals\":[");
            for (unsigned i = 0; i < gate.calls; i++)
                printf("%s[%.9f,%.9f]", i ? "," : "", gate_intervals[i][0], gate_intervals[i][1]);
            munmap(gate.shared, 24u << 20);
        }
        puts("]}");
        fflush(stdout);
    }
}
