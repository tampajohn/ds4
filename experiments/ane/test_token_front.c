/* Standalone cache layout check without a model or Core AI runtime. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define block_stride 2048u
#define DS4_N_VOCAB 8192u
#define xmalloc malloc
#define xcalloc calloc

typedef struct { int model; struct { int token_embd; } weights; } ds4_engine;

static void qwen4_ref_row(const int *m, int w, uint32_t token, float *x) {
    (void)m; (void)w;
    for (int j = 0; j < 2048; j++) x[j] = (float)token;
}
static double live_project(int chunks, float *p) {
    unsigned offsets[] = {2048, 10240, 14336, 14368, 14400};
    unsigned widths[] = {8192, 4096, 32, 32, 128};
    for (int i = 0; i < chunks * 128; i++)
        for (int k = 0; k < 5; k++)
            for (unsigned j = 0; j < (k == 4 ? 4 : widths[k]); j++)
                p[offsets[k]*block_stride + widths[k]*i + j] = p[i*2048] + offsets[k] + j;
    return chunks;
}
#include "token_front.h"

int main(void) {
    ds4_engine e = {0};
    float *p = calloc(14528 * block_stride, sizeof(float));
    uint32_t ids[2048];
    assert(p);
    front_reset(true);
    for (unsigned i = 0; i < 2048; i++) ids[i] = i % 129;
    for (int pass = 0; pass < 2; pass++) {
        assert(front_gather(&e, ids, 2048, p));
        assert(front_project(2048, p) == (pass ? 0 : 2));
        for (unsigned i = 0; i < 2048; i++) {
            assert(p[i*2048] == ids[i]);
            assert(p[2048*block_stride+i*8192+8191] == ids[i]+10239);
            assert(p[10240*block_stride+i*4096] == ids[i]+10240);
            assert(p[14336*block_stride+i*32+31] == ids[i]+14367);
            assert(p[14368*block_stride+i*32] == ids[i]+14368);
            assert(p[14400*block_stride+i*128+3] == ids[i]+14403);
            assert(p[14400*block_stride+i*128+4] == 0);
            ids[i] = 128 - ids[i];
        }
    }
    assert(front_cache.misses == 129 && front_cache.projected == 256);
    for (unsigned i = 0; i < 2048; i++) ids[i] = i+200;
    assert(front_gather(&e, ids, 2048, p) && front_project(2048, p) == 16);
    assert(front_gather(&e, ids, 2048, p) && front_project(2048, p) == 0);
    for (unsigned i = 0; i < 2048; i++) ids[i] = i+3000;
    assert(front_gather(&e, ids, 2048, p) && front_project(2048, p) == 16);
    assert(front_cache.resets == 1);
    ids[0] = DS4_N_VOCAB;
    assert(!front_gather(&e, ids, 128, p));
    front_reset(false);
    free(p);
    return 0;
}
