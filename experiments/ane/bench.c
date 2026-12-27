/* A single DS4 instance, independent session caches, optional two-cohort schedule. */
#define DS4_ANE_BENCH
#ifdef DS4_PIPE_ZERO
static int pipe_fused;
extern void pipe_reduction(int);
#endif
static int bench_pack_cap = 8;
#include "../../ds4.c"

static void fail(const char *what) {
    fprintf(stderr, "ANE benchmark: %s\n", what);
    exit(1);
}

#include "jobs.h"

int main(int argc, char **argv) {
    if (argc != 13) fail("model prompt mode cohorts width cycles rows socket qkv out eh shared_fd");
    const char *mode = argv[3];
    int groups = atoi(argv[4]), width = atoi(argv[5]), steps = atoi(argv[6]);
    int count = groups * width;
    bool serial=getenv("DS4_BENCH_SERIAL")!=NULL;
    bench_rows = atoi(argv[7]);
    bench_fd = atoi(argv[8]);
    bench_batch = width;
    int shared_fd=atoi(argv[12]);
    if (shared_fd>=0) {
        if (strcmp(mode,"ane") || steps>30 || bench_rows!=32768) fail("pipeline configuration");
        bench_slots=mmap(NULL,2*SLOT_BYTES,PROT_READ|PROT_WRITE,MAP_SHARED,shared_fd,0);
        if (bench_slots==MAP_FAILED) fail("shared slots");
    }
    for (int i=0;i<3;i++) bench_proj[i]=atoi(argv[9+i]);
    if (getenv("DS4_DRAFT_MARGIN")) {
        if (!bench_slots) fail("margin requires independent worker");
        bench_margin=strtod(getenv("DS4_DRAFT_MARGIN"),NULL);
        if (!(bench_margin>=0 && bench_margin<65504)) fail("invalid threshold");
    }
    bench_seed=getenv("DS4_ANE_SEED")!=NULL;
    if (bench_seed && !bench_slots) fail("seed requires pipeline");
    bool plain = strcmp(mode, "plain") == 0;
    bench_profile = strcmp(mode, "profile") == 0;
    bench_force_drafts = !plain && strcmp(mode, "auto") != 0;
    if ((groups != 1 && groups != 2) || (width != 4 && width != 8 && width != 16) ||
        steps < 1 || steps > 256 || (bench_fd >= 0) != !strcmp(mode,"ane") ||
        (bench_rows != 32768 && bench_rows != 98304 && bench_rows != 248320)) fail("bad arguments");
    if (qwen4_spec_force_accept()) fail("verification must be enabled");
    char err[512] = {0};
    FILE *fp = fopen(argv[2],"rb");
    if (!fp) fail("prompt input");
    static char src[524288];
    size_t bytes = fread(src,1,sizeof(src)-1,fp);
    src[bytes] = 0;
    fclose(fp);
    ds4_engine_options opt = {
        .model_path=argv[1], .backend=DS4_BACKEND_METAL, .n_threads=1,
        .glm_mtp=!plain, .context_size=1024, .prefill_chunk=256,
        .placement_session_count_hint=count, .share_session_prefill_workspace=true,
    };
    int context=getenv("DS4_JOB_CONTEXT")?atoi(getenv("DS4_JOB_CONTEXT")):8192;
    if (getenv("DS4_JOB_FILE")) {
        if (getenv("DS4_BENCH_MAP")) fail("mapped n-grams unsupported for jobs");
        if (context<2048 || context>32768) fail("context");
        opt.context_size=context+1024;
#ifdef DS4_PIPE_ZERO
        if (getenv("DS4_WIDE")) {
            if (!plain || count != 32 || !getenv("DS4_LIVE")) fail("wide pipeline configuration");
            bench_pack_cap = 16;
        }
        if (getenv("DS4_SEQUENCE") && (!plain || groups != 2 || !getenv("DS4_LIVE") || getenv("DS4_PLE_MATCH")))
            fail("resident configuration");
        if (getenv("DS4_SEQUENCE") && strpbrk(getenv("DS4_SEQUENCE"), "wx"))
            bench_pack_cap = count;
#endif
        opt.prefill_chunk=128 * bench_pack_cap;
        setenv("DS4_QWEN4_MTP_PREFILL","off",1);
    }
    opt.ngrams_in_ram=getenv("DS4_BENCH_RAM")!=NULL;
    if (opt.ngrams_in_ram && getenv("DS4_BENCH_MAP")) fail("choose one storage mode");
    double opened=now_sec();
    ds4_engine *e = NULL;
    if (ds4_engine_open(&e,&opt)) fail("engine open");
    opened=now_sec()-opened;
    if (DS4_MODEL_VARIANT != DS4_VARIANT_QWEN4_35B || DS4_N_VOCAB!=248320) fail("Qwen4-35B required");
    const char *reduce=getenv("DS4_BENCH_REDUCE");
    if (reduce) {
        if (plain || (!strcmp(mode,"auto"))) fail("requires forced MTP");
        bench_reduce=!strcmp(reduce,"cpu")?1:!strcmp(reduce,"gpu")?2:0;
        if (!bench_reduce) fail("unknown reduction");
        if (bench_reduce==2) {
            bench_indices=ds4_gpu_tensor_alloc(32*4);
            bench_scratch=ds4_gpu_tensor_alloc(((DS4_N_VOCAB+4095)/4096)*8);
            if (!bench_indices || !bench_scratch) fail("argmax buffers");
        }
    }
    void *mapped=NULL;
    if (getenv("DS4_BENCH_MAP")) {
        ds4_model *m=&e->model;
        if (!m->ngram_tensor || m->ngram_memory) fail("n-gram table");
        mapped=mmap(NULL,m->ngram_tensor->bytes,PROT_READ,MAP_PRIVATE,m->ngram_fd,m->ngram_file_offset);
        if (mapped==MAP_FAILED) fail("mmap");
        m->ngram_memory=mapped;
    }
    if (getenv("DS4_JOB_FILE")) return jobs(e,&opt,src,count,width,context,plain);
    ds4_tokens src_ids = {0};
    ds4_tokenize_text(e,src,&src_ids);
    ds4_decode_item items[32] = {0};
    int out[32][520], length[32] = {0};
    int prompt = 128;
    if (src_ids.len < prompt + 41*count) fail("prompt too short");
    double admission=now_sec();
    for (int i=0; i<count; i++) {
        if (bench_seed && i>=2 && !seed_collect(i%2)) fail("seed collect");
        if (bench_seed && i) seed_from[(i-1)%2]=now_sec();
        ds4_tokens prefix = {.v=src_ids.v+i*41,.len=prompt,.cap=prompt};
        if (ds4_session_create(&items[i].session,e,opt.context_size) ||
            ds4_session_sync(items[i].session,&prefix,err,sizeof(err))) fail(err);
        if (bench_seed && i) seed_until[(i-1)%2]=now_sec();
        if (bench_seed && !seed_submit(items[i].session,&prefix,i,0)) fail("seed submit");
    }
    if (bench_seed) {
        seed_from[(count-1)%2]=seed_until[(count-1)%2]=0;
        for (int i=count-2;i<count;i++) if (!seed_collect(i%2)) fail("seed drain");
        memset(bench_slots,0,2*SLOT_BYTES);
    }
    admission=now_sec()-admission;
    ds4_tokens_free(&src_ids);
    int total = 0, proposed = 0, hits = 0;
    double start = 0;
    for (int step=-2; step<steps; step++) {
        if (step==0) {
            bench_reduce_s=bench_ngram_time=0;
            worker_time=overlap=0;
            bench_calls = 0; bench_proj_s = 0; bench_proj_count = 0;
            bench_wait_s = bench_head_s = bench_body_s = 0;
            start = now_sec();
        }
        for (int j=0;j<groups;j++) {
            bench_cohort=j;
            ds4_decode_item *batch=items+j*width;
            if (!bench_collect(batch)) fail("worker result");
            if (!qwen4_graph_native_session_batch_check(batch,width,e,!plain)) fail("not native batch");
            int accepted[16][2], n[16];
            for (int i=0;i<width;i++) {
                ds4_session *s=batch[i].session;
                batch[i].token=bench_seen[j]?bench_parent[j][i]:ds4_session_argmax(s);
                if (step>=0 && !plain && s->glm_mtp_have && s->glm_mtp_parent==batch[i].token) proposed++;
            }
            if (plain) {
                if (ds4_sessions_eval_batch(batch,width,err,sizeof(err))) fail(err);
                for (int i=0;i<width;i++) { n[i]=1; accepted[i][0]=batch[i].token; }
            } else if (ds4_sessions_eval_batch_speculative_argmax(batch,width,accepted,n,err,sizeof(err))) fail(err);
            if (serial && !bench_collect(batch)) fail("serial drain");
            for (int i=0;i<width;i++) {
                int row=j*width+i;
                if (n[i]<1 || n[i]>2 || accepted[i][0]!=batch[i].token) fail("invalid commit");
                for (int k=0;k<n[i];k++) out[row][length[row]++]=accepted[i][k];
                if (step>=0 && bench_margin>=0 && batch[i].session->qwen4_graph.pos>0) {
                    int b=bench_bin[j][i];
                    bench_hist[b]++;
                    bench_hits[b]+=n[i]-1;
                }
                if (step>=0) { total+=n[i]; hits+=n[i]-1; }
            }
        }
        if (step==-1 || step==steps-1) {
            for (int j=0;j<groups;j++) {
                bench_cohort=j;
                if (!bench_collect(items+j*width)) fail("worker drain");
            }
        }
    }
    double wall=now_sec()-start;
    if (hits>proposed || (bench_force_drafts && bench_calls!=(unsigned)(steps*groups))) fail("draft accounting");
    printf("{\"margin\":%g,\"bins\":[",bench_margin);
    for (int b=0;b<5;b++) printf("%s[%d,%d]",b?",":"",bench_hist[b],bench_hits[b]);
    printf("],\"mode\":\"%s\",\"c\":%d,\"width\":%d,\"cycles\":%d,\"rows\":%d,"
           "\"seconds\":%.6f,\"tokens\":%d,\"tps\":%.3f,\"calls\":%u,\"proposed\":%d,\"accepted\":%d,"
           "\"body_s\":%.6f,\"head_s\":%.6f,\"wait_s\":%.6f,\"projection_s\":%.6f,\"projection_calls\":%u,\"worker_s\":%.6f,\"overlap_s\":%.6f,\"serial\":%d,\"reduce\":%d,\"mapped\":%d,\"commit_s\":%.6f,\"ngram_s\":%.6f,\"ram\":%d,\"open_s\":%.6f,\"admission_s\":%.6f,\"seed_work\":%.6f,\"seed_wait\":%.6f,\"seed_overlap\":%.6f,\"outputs\":[",
           mode,count,width,steps,bench_rows,wall,total,total/wall,bench_calls,proposed,hits,
           bench_body_s,bench_head_s,bench_wait_s,bench_proj_s,bench_proj_count,worker_time,overlap,serial,bench_reduce,mapped!=NULL,bench_reduce_s,bench_ngram_time,opt.ngrams_in_ram,opened,admission,seed_work,seed_wait,seed_overlap);
    for (int i=0;i<count;i++) {
        printf("%s[",i?",":"");
        for (int k=0;k<length[i];k++) printf("%s%d",k?",":"",out[i][k]);
        printf("]");
        ds4_session_free(items[i].session);
    }
    puts("]}");
    if (mapped) {
        e->model.ngram_memory=NULL;
        munmap(mapped,e->model.ngram_tensor->bytes);
    }
    ds4_gpu_tensor_free(bench_indices);
    ds4_gpu_tensor_free(bench_scratch);
    ds4_engine_close(e);
    return 0;
}
