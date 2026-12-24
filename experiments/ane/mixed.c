/* Hold incumbent decode work and arriving prompt length fixed. */
#include "ds4.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+1e-9*ts.tv_nsec;
}
int main(int argc,char **argv) {
    if (argc!=4) return 2;
    int c=atoi(argv[3]);
    if (c<2 || c>32) return 2;
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_METAL,
        .context_size=4096,.prefill_chunk=512,.n_threads=1,
        .placement_session_count_hint=c,.share_session_prefill_workspace=true};
    ds4_engine *e=NULL;
    char err[512]={0},src[65537]={0};
    FILE *f=fopen(argv[2],"rb");
    if (!f || !fread(src,1,sizeof(src)-1,f) || ds4_engine_open(&e,&opt)) return 1;
    fclose(f);
    ds4_tokens all={0};
    ds4_tokenize_text(e,src,&all);
    if (all.len<2304) return 1;
    int ids[32],sizes[]={128,512,0};
    for (int r=0;r<3;r++) {
        ds4_session *s[32]={0};
        ds4_decode_item active[31]={0};
        ds4_tokens tail={.v=all.v,.len=256,.cap=2304};
        for (int i=0;i<c;i++) {
            ds4_tokens p={.v=all.v+41*(i+1),.len=128,.cap=128};
            if (ds4_session_create(&s[i],e,4096) ||
                ds4_session_sync(s[i],i==c-1?&tail:&p,err,sizeof(err))) goto fail;
            if (i<c-1) active[i].session=s[i];
        }
        int chunk=sizes[r]?sizes[r]:256,steps=0;
        double start=now(),last=start,gap=0,first=0;
        for (int tick=0;tick<16;tick++) {
            for (int i=0;i<c-1;i++) active[i].token=ds4_session_argmax(s[i]);
            if (tail.len<2304) {
                tail.len+=chunk;
                if (tail.len>2304) tail.len=2304;
                steps++;
                if (ds4_sessions_eval_batch_with_prefill(active,c-1,s[c-1],&tail,err,sizeof(err))) goto fail;
                if (tail.len==2304) {
                    (void)ds4_session_argmax(s[c-1]);
                    first=now()-start;
                }
            } else if (ds4_sessions_eval_batch(active,c-1,err,sizeof(err))) goto fail;
            double t=now(),dt=t-last;
            last=t;
            if (dt>gap) gap=dt;
            if (!sizes[r]) {
                if (dt>.1 && chunk>128) chunk/=2;
                if (dt<.07 && chunk<512) chunk*=2;
            }
        }
        if (!first) return 1;
        int matched=0;
        for (int j=0;j<32;j++) {
            int tok=ds4_session_argmax(s[c-1]);
            if (!r) ids[j]=tok;
            if (matched==j && tok==ids[j]) matched++;
            if (ds4_session_eval(s[c-1],tok,err,sizeof(err))) goto fail;
        }
        printf("{\"c\":%d,\"chunk\":%d,\"steps\":%d,\"first_s\":%.5f,\"max_gap_s\":%.5f,"
               "\"wall_s\":%.5f,\"matched_prefix\":%d}\n",c,sizes[r],steps,first,gap,last-start,matched);
        fflush(stdout);
        for (int i=0;i<c;i++) ds4_session_free(s[i]);
    }
    ds4_tokens_free(&all);
    ds4_engine_close(e);
    return 0;
fail:
    fprintf(stderr,"%s\n",err);
    return 1;
}
