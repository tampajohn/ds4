/* Balanced arm order. Each measurement restores identical cache contents
 * outside the timer. Compare every final logit, then greedy continuations. */
static void match_gates(ds4_session_snapshot *ss, ds4_tokens *src, int prefix) {
    const int order[][3] = {{0, 1, 2}, {0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}, {1, 0, 2}, {0, 2, 1}};
    gate_open();
    size_t bytes = DS4_N_VOCAB * sizeof(float);
    float *logits = xmalloc(bytes * 8 * 3);
    int tokens[3][8][8];
    for (int c = 4; c <= 8; c *= 2) {
        for (int rep = 0; rep <= 6; rep++) {
            gate_state stats[3];
            double elapsed[3];
            for (int j = 0; j < 3; j++) {
                int m = order[rep][j];
                gate = (gate_state){.mode = m, .fd = gate.fd, .shared = gate.shared};
                ds4_decode_item b[8] = {0};
                const int *x[8];
                int n[8];
                for (int i = 0; i < c; i++) {
                    b[i].session = create(ss);
                    x[i] = src->v + 211 * i + (rep % 3) * 1800;
                    n[i] = 128;
                }
                double t = now_sec();
                pack_suffix(b, x, n, c);
                elapsed[m] = now_sec() - t;
                stats[m] = gate;
                if (gate.calls != (m ? (shared_expert ? 40u : 30u) : 0u))
                    fail("GDN count");
                for (int i = 0; i < c; i++)
                    memcpy(logits + (8 * m + i) * DS4_N_VOCAB, b[i].session->logits, bytes);
                for (int k = 0; k < 8; k++) {
                    step(b, c);
                    for (int i = 0; i < c; i++)
                        tokens[m][i][k] = b[i].token;
                }
                for (int i = 0; i < c; i++)
                    ds4_session_free(b[i].session);
            }
            for (int j = 0; j < 3; j++) {
                int m = order[rep][j], top = 0, matched = 0;
                double largest = 0;
                for (int i = 0; i < c; i++) {
                    double num = 0, den = 0;
                    for (unsigned k = 0; k < DS4_N_VOCAB; k++) {
                        double a = logits[i * DS4_N_VOCAB + k], b = logits[(8 * m + i) * DS4_N_VOCAB + k];
                        num += (a - b) * (a - b);
                        den += a * a;
                    }
                    if (!isfinite(num) || !(den > 0))
                        fail("GDN logits");
                    largest = fmax(largest, sqrt(num / den));
                    top += tokens[0][i][0] == tokens[m][i][0];
                    for (int k = 0; k < 8; k++)
                        matched += tokens[0][i][k] == tokens[m][i][k];
                }
                printf("{\"context\":%d,\"width\":%d,\"rep\":%d,\"seconds\":%.9f,\"top\":%d,"
                       "\"matched\":%d,\"max_l2\":%.9g,",
                       prefix, c, rep, elapsed[m], top, matched, largest);
                gate = stats[m];
                gate_stats();
                puts("}");
                fflush(stdout);
            }
        }
    }
    free(logits);
    munmap(gate.shared, 24u << 20);
}
