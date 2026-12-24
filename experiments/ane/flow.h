/* The CPU controls admission and I/O. Only the scheduler thread owns live sessions.
 * Spill files are private to this run and can resume only via a fresh suffix. */
#include <pthread.h>
#define io_clock now_sec
#include "read_ahead.h"

typedef struct {
    checkpoint file;
    ticket io;
    pthread_t thread;
    ds4_tokens identity;
    bool pending;
} cold_row;
typedef struct {
    int turn, admitted, steps, mask;
    double due, previous, step_time, last, max_gap, max_return;
    double round_ms[6];
    bool worker;
} lane;
typedef struct {
    double spill, wait, load, io, idle, bytes, hidden;
    int reads, ahead, packs4, packs8, interleaved;
} flow_metrics;

static void park_row(ds4_decode_item *item, cold_row *cold, flow_metrics *m, bool predict) {
    double start = now_sec();
    ds4_session *s = item->session;
    char err[512] = {0};
    FILE *fp = tmpfile();
    if (cold->file.fp || !fp || fcntl(fileno(fp), F_NOCACHE, 1) ||
        ds4_session_save_payload(s, fp, err, sizeof(err)) || fflush(fp) || fsync(fileno(fp)))
        fail("park");
    cold->file = (checkpoint){fp, ds4_session_payload_bytes(s)};
    if (ftello(fp) != (off_t)cold->file.size)
        fail("spill length");
    ds4_tokens_copy(&cold->identity, &s->checkpoint);
    ds4_session_free(s);
    item->session = NULL;
    cold->io.source = &cold->file;
    cold->io.buf.cap = cold->file.size;
    m->bytes += cold->file.size;
    m->spill += now_sec() - start;
    if (predict) {
        cold->io.buf.ptr = xmalloc(cold->file.size);
        if (pthread_create(&cold->thread, NULL, fetch, &cold->io))
            fail("read launch");
        cold->pending = true;
        m->ahead++;
    }
}
static void resume_row(ds4_engine *e, int ctx, ds4_decode_item *item, cold_row *cold, flow_metrics *m) {
    if (item->session)
        return;
    char err[512] = {0};
    double t = now_sec();
    if (!cold->file.fp)
        fail("missing spill");
    if (cold->pending) {
        void *rc = NULL;
        if (pthread_join(cold->thread, &rc) || rc)
            fail("read join");
    } else {
        cold->io.buf.ptr = xmalloc(cold->file.size);
        if (fetch(&cold->io))
            fail("demand read");
    }
    double loaded = now_sec();
    m->wait += loaded - t;
    m->reads++;
    m->io += cold->io.elapsed;
    if (cold->pending)
        m->hidden += fmax(0, cold->io.elapsed - (loaded - t));
    if (ds4_session_create(&item->session, e, ctx) ||
        ds4_session_load_snapshot(item->session, &cold->io.buf, err, sizeof(err)))
        fail("load");
    ds4_tokens *got = &item->session->checkpoint;
    if (got->len != cold->identity.len || memcmp(got->v, cold->identity.v, got->len * sizeof(int)))
        fail("session mismatch");
    fclose(cold->file.fp);
    ds4_tokens_free(&cold->identity);
    free(cold->io.buf.ptr);
    *cold = (cold_row){0};
    m->load += now_sec() - loaded;
}

static int flow(ds4_engine *e, int ctx, int context, int width, bool plain, repair_case *cases,
                ds4_decode_item *batch, double build, double restore) {
    int count = width * 2;
    lane lanes[2] = {0};
    cold_row cold[32] = {0};
    flow_metrics m = {0};
    const char *limit = getenv("DS4_ROUTE_MS");
    double threshold = limit ? strtod(limit, NULL) : 0;
    int keep = getenv("DS4_KEEP") ? atoi(getenv("DS4_KEEP")) : width;
    bool predict = getenv("DS4_AHEAD") != NULL;
    bool rolling = getenv("DS4_FLOW_ROLL") != NULL;
    int deferred = 0;
    bool pace = getenv("DS4_FLOW_BULK") == NULL;
    if (keep < 0 || keep > width || (limit && (!bench_seed || threshold <= 0)))
        fail("flow settings");
    int tokens = 0, accepted = 0, proposed = 0, rounds = 0, priority = 0;
    double admission = 0, decode = 0, start = now_sec();
    while (lanes[0].turn < 6 || lanes[1].turn < 6) {
        // At most one pack before the next opportunity for both groups to decode.
        int selected = -1;
        for (int j = 0; j < 2; j++) {
            int g = (priority + j) % 2;
            if (lanes[g].turn < 6 && lanes[g].admitted < width && lanes[g].due <= now_sec()) {
                selected = g;
                break;
            }
        }
        if (selected >= 0) {
            int group = selected, base = group * width;
            priority = 1 - group;
            lane *l = lanes + group, *peer = lanes + 1 - group;
            int turn = l->turn % 2;
            repair_case *cases_wave = cases + (l->turn / 2) * count;
            bool busy = peer->admitted == width && peer->turn < 6;
            if (!l->admitted) {
                l->worker = bench_seed && (!limit || 2 * l->previous >= threshold);
                if (l->worker)
                    l->mask |= 1 << l->turn;
                bench_seen[group] = 0;
                memset(bench_next[group], 0, sizeof(bench_next[group]));
            }
            int pack = pace && busy && peer->previous > 42.5 ? 4 : 8;
            if (pack > width - l->admitted)
                pack = width - l->admitted;
            if (pack == 4)
                m.packs4++;
            else
                m.packs8++;
            if (busy)
                m.interleaved++;
            int first = base + l->admitted;
            for (int i = first; i < first + pack; i++)
                resume_row(e, ctx, batch + i, cold + i, &m);
            double t = now_sec();
            int storage[8][128], lengths[8];
            const int *suffix[8];
            for (int i = first; i < first + pack; i++) {
                repair_case *j = &cases_wave[i];
                ds4_tokens add = {0}, pad = {0};
                job_prompt(e, j, turn, &add, &pad);
                int k = i - first;
                for (int r = 0; r < 128 - add.len; r++)
                    storage[k][r] = pad.v[0];
                memcpy(storage[k] + 128 - add.len, add.v, add.len * sizeof(int));
                ds4_tokens_free(&add);
                ds4_tokens_free(&pad);
                suffix[k] = storage[k];
                lengths[k] = 128;
            }
            pack_suffix(batch + first, suffix, lengths, pack);
            if (l->worker) {
                for (int k = 0; k < pack; k++) {
                    ds4_tokens tail = {.v = storage[k], .len = 128, .cap = 128};
                    if (k >= 2 && !seed_collect(k % 2))
                        fail("flow seed ack");
                    if (!seed_submit(batch[first + k].session, &tail, first + k, 128 * k))
                        fail("flow seed");
                }
                if (!seed_collect(0) || !seed_collect(1))
                    fail("flow seed drain");
                memset(bench_slots, 0, 2 * SLOT_BYTES);
            }
            l->admitted += pack;
            admission += now_sec() - t;
        }
        bool active[2] = {0};
        double begin = now_sec(), stamp[2] = {0};
        for (int group = 0; group < 2; group++) {
            lane *l = lanes + group;
            if (l->turn == 6 || l->admitted != width)
                continue;
            active[group] = true;
            rounds++;
            double tick = now_sec();
            bool ordinary = plain || (bench_seed && !l->worker);
            int turn = l->turn % 2;
            repair_case *cases_wave = cases + (l->turn / 2) * count;
            job_step(e, batch, cases_wave, group, width, turn, ordinary, &tokens, &accepted, &proposed);
            stamp[group] = now_sec();
            l->step_time += stamp[group] - tick;
        }
        // Replies share one FIFO. When both groups continue, job_step can
        // collect each reply just before reusing its slot on the next tick.
        // Always drain before changing group membership or seeding new rows.
        bool finished[2] = {false, false};
        for (int g = 0; g < 2; g++)
            if (active[g]) {
                lane *l = lanes + g;
                int turn = l->turn % 2;
                repair_case *rows = cases + (l->turn / 2) * count + g * width;
                bool done = true;
                for (int i = 0; i < width; i++)
                    if (!strchr(rows[i].output[turn], '\n'))
                        done = false;
                finished[g] = done || l->steps + 1 >= (turn ? 24 : 10);
            }
        bool carry = rolling && active[0] && active[1] && !finished[0] && !finished[1];
        for (int g = 0; g < 2; g++)
            if (carry && bench_pending[g])
                deferred++;
            else if (active[g]) {
                bench_cohort = g;
                double t = now_sec();
                if (!bench_collect(batch + g * width))
                    fail("flow drain");
                lanes[g].step_time += now_sec() - t;
            }
        decode += now_sec() - begin;
        for (int g = 0; g < 2; g++)
            if (active[g]) {
                lane *l = lanes + g;
                int turn = l->turn % 2;
                repair_case *rows = cases + (l->turn / 2) * count + g * width;
                if (l->steps)
                    l->max_gap = fmax(l->max_gap, stamp[g] - l->last);
                else if (turn)
                    l->max_return = fmax(l->max_return, stamp[g] - l->due);
                l->last = stamp[g];
                l->steps++;
                if (!finished[g])
                    continue;
                l->previous = 1000 * l->step_time / l->steps;
                l->round_ms[l->turn] = l->previous;
                l->turn++;
                l->steps = 0;
                l->step_time = 0;
                l->admitted = 0;
                l->due = 0;
                if (!turn) {
                    for (int i = 0; i < width; i++) {
                        size_t n = strlen(rows[i].path);
                        rows[i].found = !strncmp(rows[i].output[0], rows[i].path, n) &&
                                        !strncmp(rows[i].output[0] + n, "\")", 2);
                    }
                    l->due = stamp[g] + 0.150;
                    // Equal-age parked sessions rotate their eviction order by wave.
                    for (int j = keep; j < width; j++) {
                        int idx = g * width + (j + l->turn / 2) % width;
                        park_row(batch + idx, cold + idx, &m, predict && j == keep);
                    }
                }
            }
        if (selected < 0 && !active[0] && !active[1]) {
            double t = now_sec(), due = t + 1;
            for (int i = 0; i < 2; i++)
                if (lanes[i].turn < 6)
                    due = fmin(due, lanes[i].due);
            if (due > t)
                usleep((useconds_t)((due - t) * 1e6));
            m.idle += now_sec() - t;
        }
    }
    for (int i = 0; i < count; i++)
        if (!batch[i].session || cold[i].file.fp || cold[i].pending)
            fail("unfinished flow");
    if (bench_pending[0] || bench_pending[1])
        fail("undrained worker");
    double wall = now_sec() - start;
    printf("{\"deferred\":%d,", deferred);
    printf("\"waves\":3,\"rounds\":%.1f,\"keep\":%d,\"prefetch\":%d,\"lanes\":[", rounds / 2.0, keep,
           predict);
    for (int g = 0; g < 2; g++) {
        lane *l = lanes + g;
        printf("%s{\"mask\":%d,\"gap\":%.6f,\"return\":%.6f,\"ms\":[", g ? "," : "", l->mask, l->max_gap,
               l->max_return);
        for (int i = 0; i < 6; i++)
            printf("%s%.6f", i ? "," : "", l->round_ms[i]);
        printf("]}");
    }
    printf("],\"reads\":%d,\"ahead\":%d,\"bytes\":%.0f,\"io\":%.6f,\"wait\":%.6f,\"load\":%.6f,\"spill\":%."
           "6f,\"idle\":%.6f,\"hidden\":%.6f,\"packs4\":%d,\"packs8\":%d,\"interleaved\":%d,",
           m.reads, m.ahead, m.bytes, m.io, m.wait, m.load, m.spill, m.idle, m.hidden, m.packs4, m.packs8,
           m.interleaved);
    printf("\"c\":%d,\"context\":%d,\"seconds\":%.6f,\"admission\":%.6f,\"decode\":%.6f,"
           "\"build\":%.6f,\"restore\":%.6f,\"tokens\":%d,\"accepted\":%d,\"proposed\":%d,"
           "\"calls\":%u,\"projection_calls\":0,\"seed_s\":%.6f,\"worker_s\":%.6f,\"overlap_s\":%.6f,"
           "\"outputs\":[",
           count, context, wall, admission, decode, build, restore, tokens, accepted, proposed, bench_calls,
           seed_work, worker_time, overlap);
    for (int i = 0; i < 3 * count; i++) {
        printf("%s[%d,\"", i ? "," : "", cases[i].found);
        job_emit(&cases[i], 0);
        printf("\",\"");
        job_emit(&cases[i], 1);
        printf("\"]");
        if (i < count)
            ds4_session_free(batch[i].session);
    }
    puts("]}");
    ds4_gpu_tensor_free(bench_indices);
    ds4_gpu_tensor_free(bench_scratch);
    ds4_engine_close(e);
    return 0;
}
