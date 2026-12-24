#include <pthread.h>
#define io_clock now_sec
#include "read_ahead.h"

/* Four suspended tools. The least recently touched are spilled first.
 * Persist the real session payload and release its live state. */
typedef struct {
    ds4_session *live;
    checkpoint file;
    int touch;
    size_t bytes;
} parked;

static double trim(parked *p, size_t budget) {
    size_t total = 0;
    for (int i = 0; i < 4; i++)
        total += p[i].bytes;
    double t = now_sec();
    while (total > budget) {
        int k = -1;
        for (int i = 0; i < 4; i++)
            if (p[i].live && (k < 0 || p[i].touch < p[k].touch))
                k = i;
        if (k < 0)
            fail("retention");
        FILE *f = tmpfile();
        if (!f || fcntl(fileno(f), F_NOCACHE, 1) ||
            ds4_session_save_payload(p[k].live, f, err, sizeof(err)) || fflush(f) || fsync(fileno(f)) ||
            ftello(f) != (off_t)p[k].bytes)
            fail("spill");
        p[k].file = (checkpoint){f, p[k].bytes};
        total -= p[k].bytes;
        ds4_session_free(p[k].live);
        p[k].live = NULL;
    }
    return now_sec() - t;
}

static void dispatch(ds4_session_snapshot *ss, ds4_tokens *src, int c, int mode, int ref[32][16]) {
    int hot = c - 4;
    parked p[4] = {0};
    ds4_decode_item b[32] = {0};
    for (int i = 0; i < hot; i++) {
        b[i].session = create(ss);
        append(b[i].session, src->v + 200 * i, 8);
    }
    size_t bytes = 0;
    for (int i = 0; i < 4; i++) {
        p[i].live = create(ss);
        p[i].touch = i;
        append(p[i].live, src->v + 7000 + 200 * i, 16);
        p[i].bytes = ds4_session_payload_bytes(p[i].live);
        bytes += p[i].bytes;
    }
    bool pressure = mode >= 2 && mode <= 4;
    bool predict = mode == 3 || mode == 4;
    if (p[0].bytes != p[1].bytes || p[0].bytes * 4 != bytes)
        fail("unequal fixture lengths");
    double spill = trim(p, pressure ? bytes / 2 : bytes);
    ticket t = {0};
    pthread_t reader;
    if (pressure) {
        t.buf.cap = p[0].bytes;
        t.buf.ptr = xmalloc(t.buf.cap);
        memset(t.buf.ptr, 0, t.buf.cap);
    }
    int order[4] = {0, 3, 1, 2}, ready = 0, completed[32] = {0}, hits = 0, matched = 0, pairs = 0;
    double maxgap = 0, waits = 0, loads = 0, first = 0, worst = 0, gap = 0, arrive = 0;
    double start = now_sec(), last = start;
    for (int tick = 0; tick < 16; tick++) {
        // Next predicted return is the oldest outstanding spilled tool.
        if (predict && (tick == 0 || tick == 3)) {
            int oldest = -1;
            for (int j = 0; j < 4; j++)
                if (!p[j].live &&
                    (oldest < 0 || (mode == 4 ? p[j].touch > p[oldest].touch : p[j].touch < p[oldest].touch)))
                    oldest = j;
            if (oldest < 0)
                fail("no prediction");
            t.source = &p[oldest].file;
            if (pthread_create(&reader, NULL, fetch, &t))
                fail("prefetch");
        }
        if (tick == 2 || tick == 4)
            arrive = now_sec();
        int pending = (tick >= 4 ? 4 : tick >= 2 ? 2 : 0) - ready;
        if (pending) {
            // Back off to one admission after a long decode step.
            int take = (mode >= 2 && gap > 0.085) ? 1 : pending;
            int n[2] = {128, 128};
            const int *x[2];
            for (int k = 0; k < take; k++) {
                int id = order[ready + k];
                parked *a = p + id;
                if (!a->live) {
                    double q = now_sec();
                    if (predict) {
                        void *rc = NULL;
                        if (pthread_join(reader, &rc) || rc)
                            fail("prefetch join");
                        if (t.source == &a->file)
                            hits++;
                    }
                    if (!predict || t.source != &a->file) {
                        t.source = &a->file;
                        if (fetch(&t))
                            fail("demand");
                    }
                    waits += now_sec() - q;
                    q = now_sec();
                    a->live = create(&t.buf);
                    loads += now_sec() - q;
                    if (memcmp(a->live->checkpoint.v + a->live->checkpoint.len - 16, src->v + 7000 + 200 * id,
                               16 * sizeof(int)))
                        fail("wrong session");
                }
                b[hot + ready + k].session = a->live;
                x[k] = src->v + 7016 + 200 * id;
            }
            if (mode && take == 2) {
                pack_suffix(b + hot + ready, x, n, 2);
                pairs++;
            } else
                for (int k = 0; k < take; k++)
                    append(b[hot + ready + k].session, x[k], 128);
            for (int k = 0; k < take; k++) {
                double delay = now_sec() - arrive;
                first += delay;
                worst = fmax(worst, delay);
            }
            ready += take;
        }
        ds4_decode_item work[32];
        int ids[32], width = 0;
        for (int i = 0; i < hot + ready; i++)
            if (completed[i] < (i < hot ? 16 : 8)) {
                ids[width] = i;
                work[width++] = b[i];
            }
        step(work, width);
        for (int j = 0; j < width; j++) {
            int i = ids[j], k = completed[i]++;
            if (!mode)
                ref[i][k] = work[j].token;
            matched += ref[i][k] == work[j].token;
        }
        double end = now_sec();
        gap = end - last;
        last = end;
        if (tick == 0 || gap > maxgap)
            maxgap = gap;
    }
    int tokens = hot * 16 + 32;
    for (int i = 0; i < c; i++) {
        if (completed[i] != (i < hot ? 16 : 8))
            fail("completion");
        ds4_session_free(b[i].session);
    }
    for (int i = 0; i < 4; i++)
        if (p[i].file.fp)
            fclose(p[i].file.fp);
    free(t.buf.ptr);
    printf("{\"c\":%d,\"mode\":%d,\"elapsed\":%.6f,\"max_gap\":%.6f,\"mean_first\":%.6f,\"worst_first\":%.6f,"
           "\"spill\":%.6f,\"evicted_bytes\":%zu,\"wait\":%.6f,\"load\":%.6f,\"hits\":%d,\"pairs\":%d,"
           "\"tokens\":%d,\"matched\":%d}\n",
           c, mode, last - start, maxgap, first / 4, worst, spill, pressure ? bytes / 2 : 0, waits, loads,
           hits, pairs, tokens, matched);
    fflush(stdout);
}
