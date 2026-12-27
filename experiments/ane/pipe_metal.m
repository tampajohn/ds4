// Only linked into the pipeline experiment. Retain the actual batch until
// completion so its Metal execution window can be compared with Core AI.
#include "../../ds4_metal.m"

int pipe_end(double *interval) {
    id<MTLCommandBuffer> cb = g_batch_cb;
    if (!cb || !ds4_gpu_end_commands()) return 0;
    interval[0] = cb.GPUStartTime;
    interval[1] = cb.GPUEndTime;
    return interval[0] > 0 && interval[1] >= interval[0];
}
