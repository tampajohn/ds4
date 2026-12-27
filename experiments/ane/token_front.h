/* Only the input embedding and pre-recurrence projections in layer zero
 * depend solely on the token ID. The tail always sees the original order.
 * The single Rust worker owns this table until rs_finish. */
enum { FRONT_LIMIT = 4096, FRONT_FLOATS = 14404 };
static struct {
    unsigned *slot, used, prior, projected, misses, resets;
    float *values;
    unsigned order[4096];
} front_cache;

static void front_reset(bool enable) {
    free(front_cache.slot);
    free(front_cache.values);
    memset(&front_cache, 0, sizeof(front_cache));
    if (enable) {
        front_cache.slot = xcalloc(DS4_N_VOCAB, sizeof(unsigned));
        front_cache.values = xmalloc((size_t)FRONT_LIMIT * FRONT_FLOATS * sizeof(float));
    }
}

static void front_transfer(float *planes, unsigned row, unsigned slot, bool save) {
    const unsigned offsets[] = {0, 2048, 10240, 14336, 14368, 14400};
    const unsigned widths[] = {2048, 8192, 4096, 32, 32, 128};
    float *v = front_cache.values + slot * FRONT_FLOATS;
    for (unsigned j = 0; j < 6; j++) {
        float *p = planes + offsets[j] * block_stride + row * widths[j];
        // Only the first four injection values are produced. Padding stays zero.
        size_t bytes = (j == 5 ? 4 : widths[j]) * sizeof(float);
        if (save) memcpy(v + offsets[j], p, bytes);
        else memcpy(p, v + offsets[j], bytes);
    }
}

static bool front_gather(const ds4_engine *e, const uint32_t *ids, unsigned rows, float *planes) {
    if (!rows || rows > block_stride || rows > FRONT_LIMIT) return false;
    front_cache.prior = front_cache.used;
    for (unsigned i = 0; i < rows; i++) {
        if (ids[i] >= DS4_N_VOCAB) return false;
        unsigned *entry = &front_cache.slot[ids[i]];
        if (!*entry) {
            if (front_cache.used == FRONT_LIMIT) {
                // Restart once. The entire incoming pack fits in an empty table.
                memset(front_cache.slot, 0, DS4_N_VOCAB * sizeof(unsigned));
                front_cache.used = 0;
                front_cache.resets++;
                return front_gather(e, ids, rows, planes);
            }
            unsigned dst = front_cache.used - front_cache.prior;
            qwen4_ref_row(&e->model, e->weights.token_embd, ids[i], planes + dst * 2048);
            *entry = ++front_cache.used;
        }
        front_cache.order[i] = *entry - 1;
    }
    return true;
}

static double front_project(unsigned rows, float *planes) {
    unsigned misses = front_cache.used - front_cache.prior;
    unsigned padded = (misses + 127u) & ~127u;
    front_cache.misses += misses;
    front_cache.projected += padded;
    double core = 0;
    if (misses) {
        memset(planes + misses * 2048, 0, (padded - misses) * 2048 * sizeof(float));
        core = live_project(padded / 128, planes);
        for (unsigned j = 0; j < misses; j++)
            front_transfer(planes, j, front_cache.prior + j, true);
    }
    for (unsigned i = 0; i < rows; i++)
        front_transfer(planes, i, front_cache.order[i], false);
    return core;
}
