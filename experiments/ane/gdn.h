/* Only packed suffixes participate. One command is outstanding at a time.
 * Each command byte encodes the dense layer ordinal and the suffix count. */
static bool bench_transfer(int fd, void *buf, size_t n, bool send);
typedef struct {
    int mode, fd; /* 0 ordinary, 1 matched Metal boundaries, 2 worker */
    float *shared;
    unsigned calls, rows;
    double submit, wait, write, service, inference;
} gate_state;
static gate_state gate;
static bool gate_trace;
static double gate_intervals[40][2];
static bool shared_expert, shared_pending;
static void gate_open(void) {
    if (!getenv("DS4_GDN_SOCKET") || !getenv("DS4_GDN_MAP") || DS4_N_EMBD != 2048 ||
        DS4_N_LIN_V_HEAD * DS4_N_LIN_HEAD_DIM != 4096)
        abort();
    shared_expert = getenv("DS4_SHARED_EXPERT") != NULL;
    gate.fd = atoi(getenv("DS4_GDN_SOCKET"));
    gate.shared = mmap(NULL, 24u << 20, PROT_READ | PROT_WRITE, MAP_SHARED, atoi(getenv("DS4_GDN_MAP")), 0);
    if (gate.shared == MAP_FAILED)
        abort();
}
static bool gate_begin(ds4_qwen4_gpu_graph *g, unsigned layer, unsigned n) {
    if (n < 128 || n > 1024 || n % 128 || layer >= 40 || (!shared_expert && layer % 4 == 3) ||
        !ds4_gpu_end_commands())
        return false;
    double t = now_sec();
    if (gate.mode == 2) {
        uint8_t command = shared_expert ? layer * 2 + (n > 512) : (layer - layer / 4) * 8 + n / 128 - 1;
        if (shared_expert && n % 512)
            memset(gate.shared + n * 2048, 0, (512 - n % 512) * 2048 * sizeof(float));
        if (!ds4_gpu_tensor_read(g->mixed, 0, gate.shared, (uint64_t)n * 2048 * 4) ||
            !bench_transfer(gate.fd, &command, 1, true))
            return false;
    }
    gate.calls++;
    gate.rows += n;
    gate.submit += now_sec() - t;
    return ds4_gpu_begin_commands();
}
static bool gate_end(ds4_qwen4_gpu_graph *g, unsigned n) {
    if (!ds4_gpu_flush_commands())
        return false;
    if (gate.mode != 2)
        return true;
    double t = now_sec(), stamp[3];
    if (!bench_transfer(gate.fd, stamp, sizeof(stamp), false))
        return false;
    double received = now_sec();
    if (!(stamp[0] <= stamp[1] && stamp[1] <= received && stamp[2] >= 0))
        return false;
    if (gate_trace) {
        // Metal counter timestamps use the uptime timebase on Apple silicon.
        double offset = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9 - now_sec();
        if (!gate.calls || gate.calls > 40)
            return false;
        gate_intervals[gate.calls - 1][0] = stamp[0] + offset;
        gate_intervals[gate.calls - 1][1] = stamp[1] + offset;
    }
    gate.wait += received - t;
    gate.service += stamp[1] - stamp[0];
    gate.inference += stamp[2];
    // Submitted commands only touch the sibling branch. The previous
    // layer finished at gate_begin, so neither destination has a reader.
    if (!ds4_gpu_tensor_write(shared_expert ? g->sh_out : g->z, 0, gate.shared + 2097152,
                              (uint64_t)n * (shared_expert ? 2048 : 4096) * 4))
        return false;
    gate.write += now_sec() - received;
    return true;
}
static void gate_stats(void) {
    printf("\"mode\":%d,\"calls\":%u,\"rows\":%u,\"submit\":%.9f,\"wait\":%.9f,"
           "\"write\":%.9f,\"service\":%.9f,\"inference\":%.9f",
           gate.mode, gate.calls, gate.rows, gate.submit, gate.wait, gate.write, gate.service,
           gate.inference);
}
