// 32x32 FP16 product tile in four FP32 ZA tiles, K packed in pairs.
#include <arm_sme.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <sys/sysctl.h>

int supported(void) {
    int value = 0;
    size_t size = sizeof(value);
    if (sysctlbyname("hw.optional.arm.FEAT_SME2", &value, &size, NULL, 0) || !value)
        return 0;
    return svcntsw() == 16;
}

__arm_new("za") __arm_locally_streaming
    __attribute__((noinline)) static void tiles(const float16_t *a, const float16_t *b, float *out, int first,
                                                int stop) {
    const svcount_t all = svptrue_c16();
    const svbool_t half = svptrue_b16(), word = svptrue_b32();
    for (int t = first; t < stop; t++) {
        // Visit the four row tiles together to reuse each weight panel.
        const float16_t *x = a + (t % 4) * 32 * 2048;
        const float16_t *w = b + (t / 4) * 32 * 2048;
        svzero_za();
        for (int k = 0; k < 2048; k += 2) {
            svfloat16x2_t u = svld1_f16_x2(all, x + 32 * k);
            svfloat16x2_t v = svld1_f16_x2(all, w + 32 * k);
            svmopa_za32_f16_m(0, half, half, svget2_f16(u, 0), svget2_f16(v, 0));
            svmopa_za32_f16_m(1, half, half, svget2_f16(u, 0), svget2_f16(v, 1));
            svmopa_za32_f16_m(2, half, half, svget2_f16(u, 1), svget2_f16(v, 0));
            svmopa_za32_f16_m(3, half, half, svget2_f16(u, 1), svget2_f16(v, 1));
        }
        float *p = out + (t % 4) * 32 * 4096 + (t / 4) * 32;
        for (int r = 0; r < 16; r++) {
            svst1_hor_za32(0, r, word, p + r * 4096);
            svst1_hor_za32(1, r, word, p + r * 4096 + 16);
            svst1_hor_za32(2, r, word, p + (r + 16) * 4096);
            svst1_hor_za32(3, r, word, p + (r + 16) * 4096 + 16);
        }
    }
}

void multiply(const float16_t *a, const float16_t *b, float *out, int jobs) {
    dispatch_apply(jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
      tiles(a, b, out, 512 * i / jobs, 512 * (i + 1) / jobs);
    });
}
