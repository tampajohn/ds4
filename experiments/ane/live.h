/* Every request owns its target, turn, deadline and draft-cache slot.
 * A bank is a physical ANE address range, never a scheduling barrier. */
typedef struct {
    double due, admit, first, done, gap;
    int begin, end, steps, emitted, worker;
} request_turn;
typedef struct {
    request_turn turns[6];
    int turn, parent;
    bool active;
    double last;
    cold_row cold;
    int history[DS4_MAX_PLE_NGRAM];
} request_state;

static void live_evict(ds4_decode_item *batch, request_state *req, int count, int keep, bool predict,
                       flow_metrics *metrics) {
    for (;;) {
        int parked = 0, victim = -1, pending = 0;
        for (int i = 0; i < count; i++) {
            request_state *r = req + i;
            pending += r->cold.pending;
            if (r->active || !(r->turn % 2) || !batch[i].session)
                continue;
            parked++;
            if (victim < 0 || r->last < req[victim].last)
                victim = i;
        }
        if (parked <= keep)
            return;
        park_row(batch + victim, &req[victim].cold, metrics, predict && pending < 1);
    }
}

#ifdef DS4_RUST_LIVE
extern int rs_ready(const double *, int, double, int, int *);
extern int rs_decode(uint32_t, unsigned, unsigned, int *);
#endif

#ifdef DS4_PIPE_ZERO
static bool stagger, full_admission;
#endif
// Preserve ready order. Smaller fresh batches spread tool-call completions.
static int live_ready(request_state *req, int count, double now, int cap, int *ids) {
#ifdef DS4_RUST_LIVE
    double due[32];
    for (int i = 0; i < count; i++)
        due[i] = req[i].active ? -1 : req[i].turn == 6 ? -2 : req[i].turns[req[i].turn].due;
    int n = rs_ready(due, count, now, cap, ids);
#ifdef DS4_PIPE_ZERO
    if (stagger && n > count / 4 && req[ids[0]].turn % 2 == 0)
        n = count / 4;
#endif
    return n;
#else
    int n = 0;
    for (int i = 0; i < count; i++) {
        request_state *r = req + i;
        if (r->active || r->turn == 6 || r->turns[r->turn].due > now)
            continue;
        int j = n;
        while (j > 0) {
            request_state *other = req + ids[j - 1];
            if (other->turns[other->turn].due <= r->turns[r->turn].due)
                break;
            if (j < cap)
                ids[j] = ids[j - 1];
            j--;
        }
        if (j < cap)
            ids[j] = i;
        if (n < cap)
            n++;
    }
    return n;
#endif
}
static void live_tokens(ds4_engine *e, repair_case *job, int turn, int *storage) {
    ds4_tokens add = {0}, pad = {0};
    job_prompt(e, job, turn % 2, &add, &pad);
    for (int k = 0; k < 128 - add.len; k++)
        storage[k] = pad.v[0];
    memcpy(storage + 128 - add.len, add.v, add.len * sizeof(int));
    ds4_tokens_free(&add);
    ds4_tokens_free(&pad);
}

#include "ple.h"

static void live_admit(ds4_engine *e, int ctx, request_state *req, ds4_decode_item *batch, repair_case *cases,
                       int count, int *ids, int n, int tick, double start, bool worker, flow_metrics *metrics,
                       double *admission, ple_pack *p) {
    int lengths[32];
    const int *suffix[32];
    ds4_decode_item packed[32];
    for (int j = 0; j < n; j++) {
        int id = ids[j];
        resume_row(e, ctx, batch + id, &req[id].cold, metrics);
        packed[j] = batch[id];
    }
    double begin = now_sec();
    if (!p->n)
        ple_prepare(p, e, req, cases, count, ids, n);
    if (p->n != n || memcmp(ids, p->ids, n * sizeof(int)))
        fail("PLE order");
    for (int j = 0; j < n; j++) {
        suffix[j] = p->tokens[j];
        lengths[j] = 128;
    }
    ple_finish(p, e, start);
    pack_suffix(packed, suffix, lengths, n);
#ifdef DS4_BLOCK_ZERO
    if (p->shared) {
        bench_ple_used += n * 128;
        if (block0.front_rows != bench_ple_used || block0.tail_rows != (block0.full ? bench_ple_used : 0) ||
            block_shared_rows != block0.tail_rows) fail("block coverage");
        block0.planes = NULL;
    }
#endif
    bench_ple_ids = NULL;
    p->n = 0;
    for (int j = 0; j < n; j++) {
        int id = ids[j];
        request_state *r = req + id;
        request_turn *t = r->turns + r->turn;
        if (p->logits)
            memcpy(p->logits + (6 * id + r->turn) * DS4_N_VOCAB, packed[j].session->logits,
                   DS4_N_VOCAB * sizeof(float));
        r->active = true;
        r->parent = ds4_session_argmax(packed[j].session);
        t->begin = tick;
        t->admit = begin - start;
        t->worker = worker;
        if (worker) {
            ds4_tokens tail = {.v = p->tokens[j], .len = 128, .cap = 128};
            if (j >= 2 && !seed_collect(j % 2))
                fail("live seed reuse");
            if (!seed_submit_at(packed[j].session, &tail, id, 128 * j, j % 2))
                fail("live seed");
        }
    }
    if (worker) {
        for (int j = n > 2 ? n - 2 : 0; j < n; j++)
            if (!seed_collect(j % 2))
                fail("live seed drain");
        memset(bench_slots, 0, 2 * SLOT_BYTES);
    }
    *admission += now_sec() - begin;
}

static int live_jobs(ds4_engine *e, int ctx, int context, int width, bool plain, repair_case *cases,
                     ds4_decode_item *batch, double build, double restore) {
    char err[512] = {0};
    int count = width * 2;
    request_state req[32] = {0};
    flow_metrics m = {0};
    int keep = getenv("DS4_KEEP") ? atoi(getenv("DS4_KEEP")) : width;
    bool predict = getenv("DS4_AHEAD") != NULL;
    double threshold = getenv("DS4_ROUTE_MS") ? strtod(getenv("DS4_ROUTE_MS"), NULL) : 0;
    if (keep < 0 || keep > width || threshold < 0 || (threshold && !bench_seed))
        fail("live settings");
    bench_live = true;
    int finished = 0, accepted = 0, proposed = 0, tokens = 0, rows = 0, tick = 0;
    int packs[33] = {0}, sizes[33] = {0}, mixed = 0, holes = 0;
    // Every tick advances at least one request. Each request has at most
    // three 10-step file lookups and three 24-step repair turns.
    double trace[32 * 3 * (10 + 24)][2];
    ple_pack *p = xcalloc(1, sizeof(*p));
#ifdef DS4_RUST_LIVE
    if (!plain || bench_seed || !getenv("DS4_FLOW_BULK") || !getenv("DS4_PLE_EXPERIMENT") ||
        getenv("DS4_GDN_SOCKET") || count > 32)
        fail("Rust live requires plain fixed-cap PLE experiment");
#endif
    bool sequence = false;
    bool merged = false;
#ifdef DS4_PIPE_ZERO
    sequence = getenv("DS4_SEQUENCE") != NULL;
    merged = getenv("DS4_MERGE_DECODE") != NULL;
#endif
    const int decode_width = merged ? count : width;
    ple_open(p);
    if (getenv("DS4_GDN_SOCKET")) {
        if (!plain || p->shared) fail("GDN configuration");
        gate_open();
        gate.mode=2;
    }
    bool reserve = getenv("DS4_PLE_EXPERIMENT") && !getenv("DS4_PLE_SERIAL");
    if (reserve && !getenv("DS4_FLOW_BULK"))
        fail("reservation requires fixed cap");
    if (p->shared)
        for (int i = 0; i < count; i++)
            memcpy(req[i].history, batch[i].session->qwen4_graph.ple_prev, sizeof(req[i].history));
    double admission = 0, decode = 0, load_ms = 0, start = now_sec();
    while (finished < count) {
        int ids[32], hot = 0;
        for (int i = 0; i < count; i++)
            hot += req[i].active;
        double now = now_sec() - start;
        int cap = width < bench_pack_cap ? width : bench_pack_cap;
#ifdef DS4_PIPE_ZERO
        if (full_admission) cap = count;
#endif
        if (hot && load_ms > 85 && !getenv("DS4_FLOW_BULK"))
            cap = 4;
        int n = live_ready(req, count, now, p->n ? p->n : cap, ids);
        if (!hot && !n) {
            double until = now + 1;
            for (int i = 0; i < count; i++)
                if (req[i].turn < 6)
                    until = fmin(until, req[i].turns[req[i].turn].due);
            if (until > now)
                usleep((useconds_t)((until - now) * 1e6));
            m.idle += now_sec() - start - now;
            continue;
        }
        if (tick >= count * 3 * (10 + 24))
            fail("live step bound");
        trace[tick][0] = now;
        trace[tick][1] = load_ms;
        tick++;
        if (n) {
            bool worker = bench_seed && (!threshold || load_ms >= threshold);
            live_admit(e, ctx, req, batch, cases, count, ids, n, tick, start, worker, &m, &admission, p);
            packs[n]++;
            if (hot)
                m.interleaved++;
        }
        if (reserve) {
            int next[32];
            double prep = now_sec();
            int k = live_ready(req, count, prep - start, cap, next);
            if (k)
                ple_prepare(p, e, req, cases, count, next, k);
            admission += now_sec() - prep;
        }
        double begin = now_sec();
        if (p->n)
            p->decode_start = begin;
        int stepped = 0;
        bool worker_tick = false, ordinary_tick = false;
#ifdef DS4_RUST_LIVE
        uint32_t active = 0;
        for (int i = 0; i < count; i++)
            if (req[i].active)
                active |= UINT32_C(1) << i;
#endif
        // Compact active sessions separately for each worker bank. Ordinary
        // rows can run while the worker is drafting for the other sessions.
        for (int pass = 0; pass < 2; pass++)
            for (int bank = 0; bank < count / decode_width; bank++) {
                int map[32], b = 0;
                ds4_decode_item items[32];
                bool spec = pass == 0;
#ifdef DS4_RUST_LIVE
                if (spec)
                    continue;
                b = rs_decode(active, bank, decode_width, map);
                for (int j = 0; j < b; j++) {
                    items[j] = batch[map[j]];
                    items[j].token = req[map[j]].parent;
                }
#else
                for (int j = 0; j < width; j++) {
                    int id = bank * width + j;
                    request_state *r = req + id;
                    if (!r->active)
                        continue;
                    bool wants = !plain && (!bench_seed || r->turns[r->turn].worker);
                    if (wants != spec)
                        continue;
                    map[b] = id;
                    items[b] = batch[id];
                    items[b].token = r->parent;
                    if (spec) {
                        bench_lane[bank][b] = j;
                        if (j != b)
                            holes++;
                        ds4_session *s = items[b].session;
                        if (s->glm_mtp_have && s->glm_mtp_parent == items[b].token)
                            proposed++;
                    }
                    b++;
                }
#endif
                if (!b)
                    continue;
                bench_cohort = bank;
                int result[32][2], num[32];
                if (spec) {
                    if (!qwen4_graph_native_session_batch_check(items, b, e, true))
                        fail("unsupported live batch");
                    if (ds4_sessions_eval_batch_speculative_argmax(items, b, result, num, err, sizeof(err)))
                        fail(err);
                    worker_tick |= bench_seed;
                } else {
                    ordinary_tick = true;
                    if (ds4_sessions_eval_batch(items, b, err, sizeof(err)))
                        fail(err);
                    for (int j = 0; j < b; j++) {
                        num[j] = 1;
                        result[j][0] = items[j].token;
                    }
                }
                double stamp = now_sec() - start;
                stepped += b;
                sizes[b]++;
                for (int j = 0; j < b; j++) {
                    int id = map[j];
                    request_state *r = req + id;
                    request_turn *t = &r->turns[r->turn];
                    repair_case *job = cases + count * (r->turn / 2) + id;
                    char *out = job->output[r->turn % 2];
                    if (t->steps)
                        t->gap = fmax(t->gap, stamp - r->last);
                    else
                        t->first = stamp;
                    r->last = stamp;
                    t->steps++;
                    t->emitted += num[j];
                    for (int k = 0; k < num[j]; k++) {
                        size_t len = 0;
                        char *part = ds4_token_text(e, result[j][k], &len);
                        if (!part || strlen(out) + len >= 1024)
                            fail("live output");
                        memcpy(out + strlen(out), part, len);
                        free(part);
                    }
                    tokens += num[j];
                    accepted += num[j] - 1;
                    r->parent = spec ? bench_parent[bank][j] : ds4_session_argmax(items[j].session);
                    if (strchr(out, '\n') || t->steps >= ((r->turn % 2) ? 24 : 10)) {
                        if (p->shared)
                            memcpy(r->history, items[j].session->qwen4_graph.ple_prev, sizeof(r->history));
                        t->done = stamp;
                        t->end = tick;
                        r->active = false;
                        if (!(r->turn % 2)) {
                            size_t len = strlen(job->path);
                            job->found = !strncmp(out, job->path, len) && !strncmp(out + len, "\")", 2);
                        }
                        r->turn++;
                        if (r->turn == 6)
                            finished++;
                        else
                            r->turns[r->turn].due = stamp + (r->turn % 2 ? 0.150 : 0);
                    }
                }
            }
        if (stepped != hot + n)
            fail("missed or duplicated step");
        rows += stepped;
        mixed += worker_tick && ordinary_tick;
        for (int bank = 0; bank < 2; bank++) {
            bench_cohort = bank;
            if (!bench_collect(batch + bank * width))
                fail("live reply");
        }
        double elapsed = now_sec() - begin;
        if (p->n)
            p->decode_end = begin + elapsed;
        decode += elapsed;
        load_ms = elapsed * 1000;
        for (int bank = 0; bank < 2; bank++)
            live_evict(batch + bank * width, req + bank * width, width, keep, predict, &m);
    }
    double wall = now_sec() - start;
    for (int i = 0; i < count; i++)
        if (req[i].cold.file.fp || !batch[i].session || req[i].turn != 6)
            fail("unfinished request");
    if (p->n || (p->shared && bench_ple_used != count * 6u * 128u))
        fail("PLE coverage");
    printf("{");
    if (gate.mode) {
        if (gate.rows != count * 6u * 128u * (shared_expert ? 40u : 30u))
            fail("GDN coverage");
        printf("\"gdn\":{");
        gate_stats();
        printf("},");
        munmap(gate.shared, 24u << 20);
    }
#ifdef DS4_RUST_LIVE
    printf("\"gather_s\":%.9f,", p->gather);
    if (p->queue) {
        rs_close(p->queue);
        if (!sequence) live_project(0, p->shared);
    }
#endif
#ifdef DS4_BLOCK_ZERO
    printf("\"front_rows\":%u,\"tail_rows\":%u,\"shared_rows\":%u,\"fence_s\":%.9f,"
           "\"tail_s\":%.9f,\"tail_core_s\":%.9f,\"upload_s\":%.9f,", block0.front_rows,
           block0.tail_rows, block_shared_rows, block0.fence, block0.service, block0.core, block0.upload);
#endif
#ifdef DS4_PIPE_ZERO
    if (front_cache.slot)
        printf("\"cache_misses\":%u,\"projected\":%u,\"cache_resets\":%u,",
               front_cache.misses, front_cache.projected, front_cache.resets);
    if (sequence) printf("\"resident\":1,\"fused\":%d,\"stagger\":%d,\"full_admission\":%d,", pipe_fused, stagger, full_admission);
    printf("\"early_rows\":%u,", early_rows);
    pipe_stats(&pipe_totals);
#endif
    ple_print(p);
    if (p->shared)
        munmap(p->shared, STAGE_BYTES);
    if (p->logits) {
        FILE *f = fopen(getenv("DS4_PLE_LOGITS"), "wb");
        size_t rows = 6 * count;
        if (!f || fwrite(p->logits, DS4_N_VOCAB * sizeof(float), rows, f) != rows || fclose(f))
            fail("PLE logits");
        free(p->logits);
    }
    free(p);
    printf("\"waves\":3,\"rounds\":%.8f,\"ticks\":%d,\"mixed\":%d,\"remapped\":%d,\"keep\":%d,\"packs\":[",
           rows / (double)count, tick, mixed, holes, keep);
    for (int k = 1; k <= bench_pack_cap; k++)
        printf("%s%d", k > 1 ? "," : "", packs[k]);
    printf("],\"merged\":%d,\"sizes\":[", merged);
    for (int k = 1; k <= (merged ? 32 : 16); k++)
        printf("%s%d", k > 1 ? "," : "", sizes[k]);
    printf("],\"trace\":[");
    for (int i = 0; i < tick; i++)
        printf("%s[%.9f,%.9f]", i ? "," : "", trace[i][0], trace[i][1]);
    printf("],\"turns\":[");
    for (int i = 0; i < count; i++)
        for (int j = 0; j < 6; j++) {
            request_turn *t = &req[i].turns[j];
            printf("%s[%.9f,%.9f,%.9f,%.9f,%.9f,%d,%d,%d,%d,%d]", i || j ? "," : "", t->due, t->admit,
                   t->first, t->done, t->gap, t->begin, t->end, t->steps, t->emitted, t->worker);
        }
    printf("],\"reads\":%d,\"ahead\":%d,\"bytes\":%.0f,\"io\":%.6f,\"wait\":%.6f,\"load\":%.6f,\"spill\":%."
           "6f,\"idle\":%.6f,\"hidden\":%.6f,\"packs4\":%d,\"packs8\":%d,\"interleaved\":%d,",
           m.reads, m.ahead, m.bytes, m.io, m.wait, m.load, m.spill, m.idle, m.hidden, packs[4], packs[8],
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
        if (i < count && !sequence)
            ds4_session_free(batch[i].session);
    }
    puts("]}");
    if (sequence) return 0;
    ds4_gpu_tensor_free(bench_indices);
    ds4_gpu_tensor_free(bench_scratch);
    ds4_engine_close(e);
    return 0;
}
