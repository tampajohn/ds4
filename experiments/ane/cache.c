/* Direct session API. Check continuation after freeing and rebuilding the graph. */
#include "ds4.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+1e-9*ts.tv_nsec;
}
int main(int argc,char **argv) {
    if (argc!=4) return 2;
    int n=atoi(argv[3]);
    if (n<256 || n>32768) return 2;
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_METAL,
        .context_size=n+256,.prefill_chunk=1024,.n_threads=1};
    ds4_engine *e=NULL;
    ds4_session *s=NULL;
    char err[512]={0};
    FILE *src=fopen(argv[2],"rb"),*fp=tmpfile();
    if (!src || !fp || ds4_engine_open(&e,&opt)) return 1;
    char *text=calloc(524289,1);
    if (!text || !fread(text,1,524288,src)) return 1;
    fclose(src);
    ds4_tokens all={0};
    ds4_tokenize_text(e,text,&all);
    free(text);
    if (all.len<n+128 || ds4_session_create(&s,e,opt.context_size)) return 1;
    all.len=n;
    double t=seconds();
    if (ds4_session_sync(s,&all,err,sizeof(err))) goto fail;
    double pre=seconds()-t;
    uint64_t bytes=ds4_session_payload_bytes(s);
    t=seconds();
    if (ds4_session_save_payload(s,fp,err,sizeof(err)) || fflush(fp) ||
        (uint64_t)ftello(fp)!=bytes || fsync(fileno(fp))) goto fail;
    double save=seconds()-t;
    all.len+=128;
    int ids[32];
    double restore=0,append[2];
    for (int r=0;r<2;r++) {
        if (r) {
            ds4_session_free(s);
            rewind(fp);
            if (ds4_session_create(&s,e,opt.context_size)) return 1;
            t=seconds();
            if (ds4_session_load_payload(s,fp,bytes,err,sizeof(err))) goto fail;
            restore=seconds()-t;
        }
        t=seconds();
        if (ds4_session_sync(s,&all,err,sizeof(err))) goto fail;
        append[r]=seconds()-t;
        for (int j=0;j<32;j++) {
            int tok=ds4_session_argmax(s);
            if (r && tok!=ids[j]) {fprintf(stderr,"mismatch at %d\n",j);return 1;}
            ids[j]=tok;
            if (ds4_session_eval(s,tok,err,sizeof(err))) goto fail;
        }
    }
    printf("{\"n\":%d,\"bytes\":%llu,\"pre\":%.6f,\"save\":%.6f,\"restore\":%.6f,"
           "\"live_append\":%.6f,\"loaded_append\":%.6f,\"exact\":32}\n",
           n,(unsigned long long)bytes,pre,save,restore,append[0],append[1]);
    fclose(fp);
    ds4_tokens_free(&all);
    ds4_session_free(s);
    ds4_engine_close(e);
    return 0;
fail:
    fprintf(stderr,"cache: %s\n",err);
    return 1;
}
