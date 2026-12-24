/* Text-only, shared workspace. The caller owns the complete suffix until return.
 * No fall-through after failure: a partially encoded session must be discarded. */
static void pack_suffix(ds4_decode_item *items, const int **tokens, const int *lengths, int count) {
    qwen4_batch_member mem[32] = {0};
    ds4_engine *e = items[0].session->engine;
    ds4_qwen4_gpu_graph *g = e->qwen4_shared_workspace;
    uint32_t n = 0;
    if (!g || count < 1 || count > 32)
        fail("pack config");
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        ds4_qwen4_gpu_graph *r = &s->qwen4_graph;
        if (s->engine != e || !s->checkpoint_valid || r->pos != (unsigned)s->checkpoint.len ||
            lengths[i] < 1 || lengths[i] > s->ctx_size - s->checkpoint.len)
            fail("pack state");
        for (int j = 0; j < i; j++)
            if (mem[j].session == s)
                fail("duplicate");
        mem[i] = (qwen4_batch_member){
            .session = s, .tokens = {tokens[i][0]}, .suffix = tokens[i], .n = lengths[i], .row0 = n};
        n += lengths[i];
        r->snap_valid = r->snap2_valid = r->snap0_valid = false;
        r->snap_after_first = r->snap_after_second = false;
        s->glm_mtp_have = 0;
        s->glm_mtp_have2 = false;
    }
    bench_match_split = !getenv("DS4_PACK_RAW");
    if (n > g->cap_tokens || !ds4_gpu_begin_commands() ||
        !qwen4_graph_encode_native_session_batch_ragged(mem, count, n, g, &e->model, &e->weights) ||
        !ds4_gpu_end_commands())
        fail("pack encode");
    bench_match_split = false;
    const uint64_t bytes = DS4_N_VOCAB * sizeof(float);
    for (int i = 0; i < count; i++) {
        ds4_session *s = items[i].session;
        ds4_qwen4_gpu_graph *r = &s->qwen4_graph;
        if (!ds4_gpu_tensor_read(g->batch_logits, i * bytes, s->logits, bytes))
            fail("pack logits");
        for (int j = 0; j < lengths[i]; j++)
            token_vec_push(&s->checkpoint, tokens[i][j]);
        r->pos += lengths[i];
        if (r->mtp_R) {
            // Native MTP consumes the packed trunk at the original row offset.
            // Leave the final row pending until its actual successor is known.
            if (!bench_seed) {
                uint32_t known = lengths[i] - 1;
                for (uint32_t j = 0; j < known;) {
                    uint32_t rows = known - j > 3 ? 3 : known - j;
                    if (!qwen4_graph_mtp_cache_steps(r, &e->model, &e->weights, mem[i].row0 + j,
                                                     tokens[i] + j + 1, rows, r->pos - lengths[i] + j))
                        fail("native packed draft cache");
                    j += rows;
                }
            } else {
                r->mtp_pos = r->pos;
            }
            r->mtp_tail_pos = r->pos - 1;
            r->mtp_tail_valid = true;
            r->mtp_tail_cached = false;
            r->mtp_last_rows = 0;
        }
        s->qwen4_rewound = s->mtp_draft_valid = false;
    }
}
