/* Included only in experiments/ane/bench.c. No production ABI or server changes. */
static int bench_fd = -1, bench_rows, bench_batch, bench_cohort;
static bool bench_force_drafts, bench_pending[2], bench_profile;
static unsigned bench_calls;
static double bench_body_s, bench_head_s, bench_wait_s, bench_started;

static bool bench_transfer(int fd, void *buf, size_t n, bool send) {
    while (n) {
        ssize_t r = send ? write(fd, buf, n) : read(fd, buf, n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        n -= r;
        buf = (char *)buf + r;
    }
    return true;
}

static unsigned char *bench_slots;
static bool bench_seed;
// Compact Metal rows map back to stable per-request worker KV slots.
static bool bench_live;
static int bench_lane[2][16];
static uint32_t bench_active[2];
static double seed_work,seed_wait,seed_overlap,seed_from[2],seed_until[2];
static double bench_margin=-1;
static int bench_bin[2][16], bench_hist[5], bench_hits[5];
static double verify_start[2],verify_end[2],worker_time,overlap;
static bool bench_collect(ds4_decode_item *items) {
    if (!bench_pending[bench_cohort]) return true;
    const double start = now_sec();
    int32_t token[16];
    if (!bench_transfer(bench_fd, token, bench_batch * sizeof(int32_t), false)) return false;
    if (bench_slots) {
        double times[2];
        if (!bench_transfer(bench_fd,times,sizeof(times),false) || times[1]<times[0]) return false;
        int other=1-bench_cohort;
        worker_time+=times[1]-times[0];
        overlap+=fmax(0.0,fmin(times[1],verify_end[other])-fmax(times[0],verify_start[other]));
    }
    for (int i = 0; i < bench_batch; i++) {
        if (bench_live && !(bench_active[bench_cohort] & (1u << i))) continue;
        ds4_session *s = items[i].session;
        if (bench_margin>=0 && token[i]>=0) {
            uint16_t bits=(uint32_t)token[i]>>16;
            _Float16 gap;
            memcpy(&gap,&bits,sizeof(bits));
            token[i]&=65535;
            if (token[i]>=bench_rows || !s->glm_mtp_have || s->glm_mtp_draft!=-1) return false;
            bench_bin[bench_cohort][i]=(gap>=0.5)+(gap>=1)+(gap>=2)+(gap>=4);
            if (gap<bench_margin) {
                // Only suppress the provisional second row. Still advance
                // the worker's history on the verified first row.
                s->glm_mtp_have=0;
                continue;
            }
        }
        if (token[i] < 0 || token[i] >= bench_rows || !s->glm_mtp_have || s->glm_mtp_draft != -1)
            return false;
        s->glm_mtp_draft = token[i];
    }
    bench_pending[bench_cohort] = false;
    bench_wait_s += now_sec() - start;
    return true;
}

static bool bench_draft_head(ds4_qwen4_gpu_graph *g, const ds4_model *m, const ds4_weights *w,
                             qwen4_batch_member *mem, int count, int *drafts) {
    if ((!bench_live && count != bench_batch) || count > 16 || DS4_N_EMBD != 2048 ||
        bench_rows <= 0 || bench_rows > (int)DS4_N_VOCAB) return false;
    /* Timing boundaries are optional. A forced drain also changes Metal scheduling. */
    if (bench_fd >= 0 || bench_profile) {
        if (!ds4_gpu_end_commands()) return false;
        if (bench_profile) bench_body_s += now_sec() - bench_started;
    }
    double t = now_sec();
    bench_calls++;
    if (bench_fd >= 0) {
        float x[16 * 2048];
        size_t bytes = count * 2048 * sizeof(float);
        if (bench_pending[bench_cohort] ||
            !ds4_gpu_tensor_read(g->batch_head_x, 0, x, bytes) ||
            !bench_transfer(bench_fd, x, bytes, true)) return false;
        /* No placeholder may be consumed. The runner collects in FIFO order
         * before the next visit to this cohort or before destroying it. */
        for (int i = 0; i < count; i++) drafts[i] = -1;
        bench_pending[bench_cohort] = true;
    } else {
        if (bench_profile && !glm_graph_begin_commands_if_needed()) return false;
        bool ok = qwen4_gemv_rows(g->batch_logits, m, w->output, g->batch_head_x, count, bench_rows);
        for (int i = 0; ok && i < count; i++) {
            ds4_qwen4_gpu_graph *sg = &mem[i].session->qwen4_graph;
            const uint64_t bytes = (uint64_t)bench_rows * sizeof(float);
            ds4_gpu_tensor *row = ds4_gpu_tensor_view(g->batch_logits, i * bytes, bytes);
            ok = row && ds4_gpu_qwen4_argmax_tensor(sg->mtp_argmax, sg->mtp_argmax_tmp, row, bench_rows);
            ds4_gpu_tensor_free(row);
        }
        if (!ds4_gpu_end_commands()) ok = false;
        for (int i = 0; ok && i < count; i++) {
            ds4_qwen4_gpu_graph *sg = &mem[i].session->qwen4_graph;
            ok = ds4_gpu_tensor_read(sg->mtp_argmax, 0, &drafts[i], sizeof(int32_t)) &&
                 drafts[i] >= 0 && drafts[i] < bench_rows;
        }
        if (!ok) return false;
    }
    bench_head_s += now_sec() - t;
    return true;
}

static int bench_proj[3];
static unsigned bench_proj_count;
static double bench_proj_s;

/* Each enabled boundary replaces the Metal GEMVs. Pad the first, single-row
 * verification cycle to the same shape as steady-state two-row verification. */
static bool bench_project(ds4_qwen4_gpu_graph *g, int k, uint32_t n,
                          ds4_gpu_tensor *src, ds4_gpu_tensor *dst) {
    static float buf[32 * 5 * 4096];
    const int widths[] = {8192,512,512,512,128};
    ds4_gpu_tensor *targets[] = {dst,g->kp,g->vp,g->iq,g->ik};
    const int rows = 2 * bench_batch, fd = bench_proj[k];
    const size_t pitch = sizeof(float) * (k ? 4096 : 2048) * (k==2 ? 5 : 1);
    if (DS4_N_HC!=4 || !n || n>(uint32_t)rows || rows>32 || !ds4_gpu_end_commands()) return false;
    const double t = now_sec();
    memset((char *)buf+n*pitch,0,(rows-n)*pitch);
    if (!ds4_gpu_tensor_read(src,0,buf,n*pitch) ||
        !bench_transfer(fd,buf,rows*pitch,true)) return false;
    for (int i=0;i<(k ? 1 : 5);i++) {
        size_t bytes = sizeof(float) * (k ? (k==2 ? 10240 : 2048) : widths[i]);
        if (!bench_transfer(fd,buf,rows*bytes,false) ||
            !ds4_gpu_tensor_write(targets[i],0,buf,n*bytes)) return false;
    }
    bench_proj_count++;
    bench_proj_s += now_sec()-t;
    return glm_graph_begin_commands_if_needed();
}

/* Two fixed slots, owned by the producer until notification and by the
 * worker until the entire cohort's response has arrived. The worker owns
 * the MTP KV history after the initial 128-token Metal prefill. */
#define SLOT_BYTES (8u << 20)

static uint32_t bench_origin[2][16];
static uint32_t bench_next[2][16];

static bool bench_submit(int count, qwen4_batch_member *mem, const uint32_t *committed,
                         const uint32_t *pos, ds4_qwen4_gpu_graph *g,
                         int32_t *ids, int *drafts, const int *parents) {
    const double t=now_sec();
    const unsigned char slot=bench_cohort;
    if (bench_pending[slot] || DS4_N_HC!=4 || DS4_N_EMBD!=2048 || DS4_N_LAYER!=41) return false;
    unsigned char *p=bench_slots+slot*SLOT_BYTES;
    int32_t *meta=(int32_t *)p;
    float *src=(float *)(p+4096);
    if (count > bench_batch || (!bench_live && count != bench_batch)) return false;
    if (bench_live) {
        memset(meta, 0, 32 * sizeof(*meta));
        memset(src, 0, 32 * 10304 * sizeof(*src));
        bench_active[slot] = 0;
    }
    for (int i=0;i<count;i++) {
        int lane = bench_live ? bench_lane[slot][i] : i;
        if (bench_live) {
            if (lane<0 || lane>=bench_batch || (bench_active[slot] & (1u << lane))) return false;
            bench_active[slot] |= 1u << lane;
        }
        ds4_qwen4_gpu_graph *r=&mem[i].session->qwen4_graph;
        if (!committed[i] || committed[i]>mem[i].n || pos[i]+committed[i]-bench_origin[slot][lane]>192) return false;
        if (!bench_next[slot][lane] && !bench_seed) {
            unsigned char *kv=p+(2u<<20)+i*262144;
            if (pos[i]!=128 ||
                !ds4_gpu_tensor_read(r->layer_k_cache[40],0,kv,131072) ||
                !ds4_gpu_tensor_read(r->layer_v_cache[40],0,kv+131072,131072)) return false;
        } else if (bench_next[slot][lane]!=pos[i]) return false;
        meta[2*lane]=pos[i]-bench_origin[slot][lane];
        meta[2*lane+1]=committed[i];
        for (uint32_t j=0;j<committed[i];j++) {
            uint32_t row=mem[i].row0+j;
            float *x=src+(lane*2+j)*10304;
            if (ids[row]<0 || ids[row]>=(int)DS4_N_VOCAB) return false;
            memcpy(x,g->host_row+row*2048,2048*sizeof(float));
            if (!ds4_gpu_tensor_read(g->R,row*8192*sizeof(float),x+2048,8192*sizeof(float))) return false;
            for (int k=0;k<32;k++) {
                double theta=(pos[i]+j)*(double)g_qwen4_rope_freq[k];
                x[10240+k]=cos(theta)*g_qwen4_rope_mscale;
                x[10272+k]=sin(theta)*g_qwen4_rope_mscale;
            }
        }
        drafts[i]=-1;
        bench_next[slot][lane]=r->mtp_pos=pos[i]+committed[i];
        r->mtp_last_rows=0;
        r->mtp_tail_cached=true;
        r->mtp_tail_next_token=parents[i];
    }
    if (!bench_transfer(bench_fd,(void *)&slot,1,true)) return false;
    bench_pending[slot]=true;
    bench_calls++;
    bench_head_s+=now_sec()-t;
    return true;
}

/* Greedy-only experiment. No consumer may request full logits after this. */
static int bench_reduce, bench_ids[32], bench_parent[2][16];
static int bench_seen[2];
static double bench_reduce_s;
static ds4_gpu_tensor *bench_indices, *bench_scratch;
static const float *bench_shared;

static void bench_scan(void *unused, size_t i) {
    (void)unused;
    bench_ids[i]=sample_argmax_unrolled8(bench_shared+i*DS4_N_VOCAB,DS4_N_VOCAB);
}

static bool bench_encode_ids(ds4_qwen4_gpu_graph *arena, uint32_t n) {
    const uint64_t bytes=DS4_N_VOCAB*sizeof(float);
    for (uint32_t i=0;i<n;i++) {
        ds4_gpu_tensor *row=ds4_gpu_tensor_view(arena->batch_logits,i*bytes,bytes);
        ds4_gpu_tensor *id=ds4_gpu_tensor_view(bench_indices,i*4,4);
        bool ok=row && id && ds4_gpu_qwen4_argmax_tensor(id,bench_scratch,row,DS4_N_VOCAB);
        ds4_gpu_tensor_free(row);
        ds4_gpu_tensor_free(id);
        if (!ok) return false;
    }
    return true;
}

static bool bench_read_ids(ds4_qwen4_gpu_graph *arena, uint32_t n) {
    if (bench_reduce==2) {
        if (!ds4_gpu_tensor_read(bench_indices,0,bench_ids,n*sizeof(int))) return false;
    } else {
        bench_shared=ds4_gpu_tensor_contents(arena->batch_logits);
        if (!bench_shared) return false;
        dispatch_apply_f(n,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),NULL,bench_scan);
    }
    for (uint32_t i=0;i<n;i++) if ((unsigned)bench_ids[i]>=DS4_N_VOCAB) return false;
    return true;
}

// Slot reuse follows FIFO acknowledgments. At most two prompts are in flight.
static bool seed_collect(int slot) {
    double stamp[2],t=now_sec();
    if (!bench_transfer(bench_fd,stamp,sizeof(stamp),false)) return false;
    seed_work+=stamp[1]-stamp[0];
    seed_wait+=now_sec()-t;
    seed_overlap+=fmax(0.0,fmin(stamp[1],seed_until[slot])-fmax(stamp[0],seed_from[slot]));
    return true;
}
static bool seed_submit_at(ds4_session *s, const ds4_tokens *prefix, int i, int row0, uint8_t slot) {
    ds4_qwen4_gpu_graph *g=&s->qwen4_graph;
    if (prefix->len!=128 || g->pos<128 || !g->mtp_tail_valid || g->mtp_pos!=g->pos) return false;
    uint8_t command=slot+2;
    unsigned char *p=bench_slots+slot*SLOT_BYTES;
    int32_t *meta=(int32_t *)p;
    meta[0]=i/bench_batch;
    meta[1]=i%bench_batch;
    float *x=(float *)(p+4096);
    int parent=ds4_session_argmax(s);
    if (parent<0) return false;
    for (int j=0;j<128;j++,x+=10304) {
        int next=j==127?parent:prefix->v[j+1];
        qwen4_ref_row(&s->engine->model,s->engine->weights.token_embd,next,x);
        if (!ds4_gpu_tensor_read(g->R,(row0+j)*8192*sizeof(float),x+2048,8192*sizeof(float))) return false;
        for (int k=0;k<32;k++) {
            double a=(g->pos-128+j)*(double)g_qwen4_rope_freq[k];
            x[10240+k]=cos(a)*g_qwen4_rope_mscale;
            x[10272+k]=sin(a)*g_qwen4_rope_mscale;
        }
    }
    if (!bench_transfer(bench_fd,&command,1,true)) return false;
    g->mtp_tail_cached=true;
    g->mtp_tail_next_token=parent;
    bench_origin[meta[0]][meta[1]]=g->pos-128;
    bench_next[meta[0]][meta[1]]=g->pos;
    return true;
}

static bool seed_submit(ds4_session *s, const ds4_tokens *prefix, int i, int row0) {
    return seed_submit_at(s,prefix,i,row0,i%2);
}
