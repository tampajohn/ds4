#include "pack.h"
/* Two-turn repair workload. The model can only request one fixture by name.
 * The runner never invokes a shell or executes generated text. */
typedef struct {
    char path[96], query[512], source[768], output[2][1024];
    int found;
} repair_case;

static void job_line(FILE *f, char *s, size_t cap) {
    if (!fgets(s, (int)cap, f) || !strchr(s, '\n'))
        fail("truncated fixture");
    s[strcspn(s, "\n")] = 0;
    for (char *p = s; *p; p++)
        if (*p == '|')
            *p = '\n';
}
static void job_emit(repair_case *j, int turn) {
    for (const unsigned char *p = (const unsigned char *)j->output[turn]; *p; p++)
        printf("%02x", *p);
}
static void job_prompt(ds4_engine *e, const repair_case *j, int turn, ds4_tokens *add, ds4_tokens *pad) {
    char prompt[1600];
    snprintf(prompt, sizeof(prompt), "%s%s", turn ? "\n# tool result\n" : "\n# maintenance ticket\n",
             !turn      ? j->query
             : j->found ? j->source
                        : "# File not found.\n# No repair submitted.\n");

    ds4_tokenize_text(e, prompt, add);
    ds4_tokenize_text(e, "\n", pad);
    if (add->len > 128 || pad->len != 1)
        fail("task prompt size");
}

static void job_step(ds4_engine *e, ds4_decode_item *batch, repair_case *cases_wave, int group, int width,
                     int turn, bool ordinary, int *tokens, int *accepted, int *proposed) {
    char err[512] = {0};
    bench_cohort = group;
    ds4_decode_item *a = batch + group * width;
    if (!bench_collect(a))
        fail("job collect");
    int ids[16][2], n[16];
    for (int i = 0; i < width; i++) {
        ds4_session *s = a[i].session;
        a[i].token = bench_seen[group] ? bench_parent[group][i] : ds4_session_argmax(s);
        if (!ordinary && s->glm_mtp_have && s->glm_mtp_parent == a[i].token)
            (*proposed)++;
    }
    if (ordinary) {
        if (ds4_sessions_eval_batch(a, width, err, sizeof(err)))
            fail(err);
        for (int i = 0; i < width; i++) {
            n[i] = 1;
            ids[i][0] = a[i].token;
        }
    } else if (ds4_sessions_eval_batch_speculative_argmax(a, width, ids, n, err, sizeof(err)))
        fail(err);
    for (int i = 0; i < width; i++) {
        char *out = cases_wave[group * width + i].output[turn];
        for (int k = 0; k < n[i]; k++) {
            size_t len = 0;
            char *part = ds4_token_text(e, ids[i][k], &len);
            if (!part || strlen(out) + len >= 1024)
                fail("output");
            memcpy(out + strlen(out), part, len);
            free(part);
        }
        *tokens += n[i];
        *accepted += n[i] - 1;
    }
}

#include "flow.h"
#include "live.h"
#include "ple_match.h"
#ifdef DS4_PIPE_ZERO
#include "pipe_match.h"
#include "resident.h"
#endif
static int jobs(ds4_engine *e, const ds4_engine_options *opt, const char *src, int count, int width,
                int context, bool plain) {
    char err[512] = {0};
    if (count != 2 * width || (bench_fd >= 0) != bench_seed || (!plain && !bench_reduce))
        fail("job configuration");
    // Three waves consume at most 3 * (2 * 128 + 2 * (10 + 24)) tokens.
    // Each ANE draft window restarts with the latest 128 rows.
    int pack = getenv("DS4_PACK") ? atoi(getenv("DS4_PACK")) : 1;
    if (pack != 1 && pack != 2 && pack != 4 && pack != 8)
        fail("invalid pack");
    const int *suffix[8];
    int lengths[8], storage[8][128];
    const char *limit = getenv("DS4_ROUTE_MS");
    double threshold = limit ? strtod(limit, NULL) : 0, last_ms = 0, latency[6] = {0};
    if (limit && (!bench_seed || threshold <= 0 || pack == 1))
        fail("route requires packed ANE");
    int worker_mask = 0;
    int waves = 3;
    repair_case cases[96] = {0};
    ds4_decode_item batch[32] = {0};
    FILE *f = fopen(getenv("DS4_JOB_FILE"), "r");
    if (!f)
        fail("fixtures");
    for (int i = 0; i < waves * count; i++) {
        job_line(f, cases[i].path, sizeof(cases[i].path));
        job_line(f, cases[i].query, sizeof(cases[i].query));
        job_line(f, cases[i].source, sizeof(cases[i].source));
    }
    fclose(f);
    ds4_tokens base = {0};
    ds4_tokenize_text(e, src, &base);
    if (base.len < context)
        fail("short repository prefix");
    base.len = context;
    ds4_session *shared = NULL;
    ds4_session_snapshot snapshot = {0};
    double t = now_sec();
    if (ds4_session_create(&shared, e, opt->context_size) ||
        ds4_session_sync(shared, &base, err, sizeof(err)) ||
        ds4_session_save_snapshot(shared, &snapshot, err, sizeof(err)))
        fail(err);
    ds4_session_free(shared);
    ds4_tokens_free(&base);
    double build = now_sec() - t;
    t = now_sec();
    for (int i = 0; i < count; i++) {
        if (ds4_session_create(&batch[i].session, e, opt->context_size) ||
            ds4_session_load_snapshot(batch[i].session, &snapshot, err, sizeof(err)))
            fail(err);
    }
#ifdef DS4_PIPE_ZERO
    if (getenv("DS4_SEQUENCE") && plain)
        return resident_trials(e, opt->context_size, context, width, cases, batch, &snapshot, build, now_sec()-t);
    if (getenv("DS4_PIPE_DEPTH")) {
        const char *depth = getenv("DS4_PIPE_DEPTH");
        if (strcmp(depth, "1") && strcmp(depth, "2")) fail("pipeline depth must be 1 or 2");
        pipe_depth = atoi(depth);
    }
    if (getenv("DS4_PLE_MATCH") && plain)
        return pipe_match(e, opt->context_size, &snapshot, batch, cases, count);
    if (!getenv("DS4_PIPE_MODE")) fail("missing pipeline mode");
    pipe_mode = atoi(getenv("DS4_PIPE_MODE"));
    if (pipe_mode < 0 || pipe_mode > 3 || !!pipe_mode != !!getenv("DS4_PLE_KIND"))
        fail("invalid pipeline mode");
#endif
    if (getenv("DS4_PLE_MATCH") && plain)
        return ple_match(e, opt->context_size, &snapshot, batch, cases, count);
    ds4_session_snapshot_free(&snapshot);
    double restore = now_sec() - t;
    if (!plain && !bench_seed)
        setenv("DS4_QWEN4_MTP_PREFILL", "on", 1);
    if (getenv("DS4_LIVE")) return live_jobs(e,opt->context_size,context,width,plain,cases,batch,build,restore);
    if (getenv("DS4_FLOW"))
        return flow(e, opt->context_size, context, width, plain, cases, batch, build, restore);
    int tokens = 0, accepted = 0, proposed = 0;
    double admission = 0, decode = 0, start = now_sec();
    int rounds = 0;
    for (int wave = 0; wave < waves; wave++) {
        for (int turn = 0; turn < 2; turn++) {
            // Change draft placement only at a turn boundary with both slots drained.
            bool worker = bench_seed && (!limit || last_ms >= threshold);
            bool ordinary = plain || (bench_seed && !worker);
            int before = rounds;
            if (worker)
                worker_mask |= 1 << (wave * 2 + turn);
            repair_case *cases_wave = cases + wave * count;
            t = now_sec();
            memset(bench_seen, 0, sizeof(bench_seen));
            memset(bench_next, 0, sizeof(bench_next));
            for (int i = 0; i < count; i++) {
                ds4_session *s = batch[i].session;
                repair_case *j = &cases_wave[i];
                if (pack == 1 && worker && i >= 2 && !seed_collect(i % 2))
                    fail("job drain");
                if (pack == 1 && worker && i)
                    seed_from[(i - 1) % 2] = now_sec();
                ds4_tokens add = {0}, pad = {0}, full = {0};
                job_prompt(e, j, turn, &add, &pad);
                ds4_tokens_copy(&full, &s->checkpoint);
                int old = full.len;
                for (int k = add.len; k < 128; k++)
                    token_vec_push(&full, pad.v[0]);
                for (int k = 0; k < add.len; k++)
                    token_vec_push(&full, add.v[k]);
                ds4_tokens_free(&pad);
                ds4_tokens_free(&add);
                if (pack > 1) {
                    int slot = i % pack;
                    memcpy(storage[slot], full.v + old, sizeof(storage[slot]));
                    suffix[slot] = storage[slot];
                    lengths[slot] = 128;
                    ds4_tokens_free(&full);
                    if (slot + 1 < pack)
                        continue;
                    int base = i - slot;
                    pack_suffix(batch + base, suffix, lengths, pack);
                    for (int k = 0; worker && k < pack; k++) {
                        ds4_tokens tail = {.v = storage[k], .len = 128, .cap = 128};
                        if (base + k >= 2 && !seed_collect(k % 2))
                            fail("packed seed ack");
                        if (!seed_submit(batch[base + k].session, &tail, base + k, 128 * k))
                            fail("packed seed");
                    }
                    continue;
                }
                if (ds4_session_sync(s, &full, err, sizeof(err)) ||
                    s->qwen4_graph.pos != (unsigned)(old + 128))
                    fail(err);
                if (pack == 1 && worker && i)
                    seed_until[(i - 1) % 2] = now_sec();
                ds4_tokens tail = {.v = full.v + old, .len = 128, .cap = 128};
                if (worker && !seed_submit(s, &tail, i, 0))
                    fail("job seed");
                ds4_tokens_free(&full);
            }
            if (worker) {
                seed_from[1] = seed_until[1] = 0;
                for (int k = 0; k < 2; k++)
                    if (!seed_collect(k))
                        fail("job seed ack");
                memset(bench_slots, 0, 2 * SLOT_BYTES);
            }
            admission += now_sec() - t;
            t = now_sec();
            for (int step = 0; step < (turn ? 24 : 10); step++) {
                rounds++;
                for (int group = 0; group < 2; group++) {
                    job_step(e, batch, cases_wave, group, width, turn, ordinary, &tokens, &accepted,
                             &proposed);
                }
                int done = 1;
                for (int i = 0; i < count; i++)
                    if (!strchr(cases_wave[i].output[turn], '\n'))
                        done = 0;
                if (done)
                    break;
            }
            for (int g = 0; g < 2; g++) {
                bench_cohort = g;
                if (!bench_collect(batch + g * width))
                    fail("job drain");
            }
            double duration = now_sec() - t;
            last_ms = 1000 * duration / (rounds - before);
            latency[wave * 2 + turn] = last_ms;
            decode += duration;
            if (!turn)
                for (int i = 0; i < count; i++) {
                    size_t n = strlen(cases_wave[i].path);
                    cases_wave[i].found = !strncmp(cases_wave[i].output[0], cases_wave[i].path, n) &&
                                          !strncmp(cases_wave[i].output[0] + n, "\")", 2);
                }
        }
    }
    double wall = now_sec() - start;
    printf("{\"pack\":%d,", pack);
    printf("\"worker_mask\":%d,\"round_ms\":[", worker_mask);
    for (int i = 0; i < 6; i++)
        printf("%s%.4f", i ? "," : "", latency[i]);
    printf("],");
    printf("\"waves\":%d,\"rounds\":%d,", waves, rounds);
    printf("\"c\":%d,\"context\":%d,\"seconds\":%.6f,\"admission\":%.6f,\"decode\":%.6f,"
           "\"build\":%.6f,\"restore\":%.6f,\"tokens\":%d,\"accepted\":%d,\"proposed\":%d,"
           "\"calls\":%u,\"projection_calls\":0,\"seed_s\":%.6f,\"worker_s\":%.6f,\"overlap_s\":%.6f,"
           "\"outputs\":[",
           count, context, wall, admission, decode, build, restore, tokens, accepted, proposed, bench_calls,
           seed_work, worker_time, overlap);
    for (int i = 0; i < waves * count; i++) {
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
