typedef struct {
    FILE *fp;
    size_t size;
} checkpoint;
typedef struct {
    checkpoint *source;
    ds4_session_snapshot buf;
    double elapsed;
} ticket;
static void *fetch(void *ptr) {
    ticket *t = ptr;
    double start = io_clock();
    size_t n = t->source->size;
    if (n > t->buf.cap)
        return t;
    t->buf.len = 0;
    while (t->buf.len < n) {
        size_t left = n - t->buf.len;
        ssize_t r = pread(fileno(t->source->fp), t->buf.ptr + t->buf.len, left > 4194304 ? 4194304 : left,
                          t->buf.len);
        if (r < 0 && errno == EINTR)
            continue;
        if (r <= 0)
            return t;
        t->buf.len += (size_t)r;
    }
    t->elapsed = io_clock() - start;
    return NULL;
}
