/* One-slot MRU predictor. The I/O thread never touches a live DS4 session. */
#include "ds4.h"
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
static char error[512];
static void require(int ok,const char *what) {
    if (!ok) {fprintf(stderr,"%s: %s (%s)\n",what,error,strerror(errno));exit(1);}
}
static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}
typedef struct { FILE *fp; size_t size; } checkpoint;
typedef struct { checkpoint *source; ds4_session_snapshot buf; double elapsed; } ticket;
static void *fetch(void *ptr) {
    ticket *t=ptr;
    double start=now();
    size_t n=t->source->size;
    if (n>t->buf.cap) return t;
    t->buf.len=0;
    while (t->buf.len<n) {
        size_t left=n-t->buf.len;
        ssize_t r=pread(fileno(t->source->fp),t->buf.ptr+t->buf.len,left>4194304?4194304:left,t->buf.len);
        if (r<0 && errno==EINTR) continue;
        if (r<=0) return t;
        t->buf.len+=(size_t)r;
    }
    t->elapsed=now()-start;
    return NULL;
}
static void sync_to(ds4_session *s,ds4_tokens *p) {
    require(!ds4_session_sync(s,p,error,sizeof(error)),"sync");
}
static void continuation(ds4_session *s,int *ref,int check) {
    for (int i=0;i<32;i++) {
        int id=ds4_session_argmax(s);
        require(!check || id==ref[i],"continuation mismatch");
        ref[i]=id;
        require(!ds4_session_eval(s,id,error,sizeof(error)),"eval");
    }
}
int main(int argc,char **argv) {
    if (argc!=3) return 2;
    ds4_engine_options opt={.model_path=argv[1],.backend=DS4_BACKEND_METAL,.n_threads=1,
        .context_size=8704,.prefill_chunk=1024,.share_session_prefill_workspace=true,.placement_session_count_hint=32};
    ds4_engine *e=NULL;
    require(!ds4_engine_open(&e,&opt),"open");
    FILE *src=fopen(argv[2],"rb");
    char text[65537]={0};
    require(src && fread(text,1,65536,src),"source");
    fclose(src);
    ds4_tokens tokens={0};
    ds4_tokenize_text(e,text,&tokens);
    require(tokens.len>8320,"source too short");
    ds4_session *s=NULL;
    require(!ds4_session_create(&s,e,8704),"create");
    checkpoint files[2]={0};
    for (int i=0;i<2;i++) {
        tokens.len=4096*(i+1);
        sync_to(s,&tokens);
        FILE *fp=tmpfile();
        require(fp && !fcntl(fileno(fp),F_NOCACHE,1),"uncached temp");
        require(!ds4_session_save_payload(s,fp,error,sizeof(error)) && !fflush(fp) && !fsync(fileno(fp)),"save");
        files[i]=(checkpoint){fp,ds4_session_payload_bytes(s)};
        require(ftello(fp)==(off_t)files[i].size,"length");
    }
    int eager=getenv("DS4_READY")!=NULL;
    int ref[32];
    tokens.len=8320;
    sync_to(s,&tokens);
    continuation(s,ref,0);
    ds4_session_free(s);
    ticket t={.buf={.ptr=malloc(files[1].size),.cap=files[1].size}};
    require(t.buf.ptr!=NULL,"staging");
    memset(t.buf.ptr,0,t.buf.cap);
    ds4_decode_item active[31]={0};
    for (int c=8,created=0;c<=32;c*=2) {
        for (;created<c-1;created++) {
            ds4_tokens p={tokens.v+41*created,128,128};
            require(!ds4_session_create(&active[created].session,e,8704),"active");
            sync_to(active[created].session,&p);
        }
        for (int r=0;r<6;r++) {
            int mode=(int[]){0,1,2,2,1,0}[r];
            checkpoint *wanted=&files[1];
            // A miss models a user returning to a newer checkpoint than the MRU.
            t.source=&files[mode==2?0:1];
            require(!ds4_session_create(&s,e,8704),"return");
            pthread_t io;
            double start=now(),last=start,gap=0;
            if (mode) require(!pthread_create(&io,NULL,fetch,&t),"prefetch");
            for (int step=0;step<6;step++) {
                if (eager && mode && step==3) {
                    void *rc=NULL;
                    require(!pthread_join(io,&rc) && !rc,"early join");
                    require(!ds4_session_load_snapshot(s,&t.buf,error,sizeof(error)),"early load");
                }
                for (int i=0;i<c-1;i++) active[i].token=ds4_session_argmax(active[i].session);
                require(!ds4_sessions_eval_batch(active,c-1,error,sizeof(error)),"batch");
                double end=now();
                if (end-last>gap) gap=end-last;
                last=end;
            }
            double arrival=now(),spec=0;
            if (mode && !eager) {
                void *rc=NULL;
                require(!pthread_join(io,&rc) && !rc,"join");
                spec=t.elapsed;
            }
            if (eager && mode) spec=t.elapsed;
            if (eager && mode && t.source!=wanted) {
                ds4_session_free(s);
                require(!ds4_session_create(&s,e,8704),"correct miss");
            }
            if (!mode || t.source!=wanted) {
                t.source=wanted;
                require(!fetch(&t),"demand read");
            }
            double ready=now();
            if (!eager || mode!=1) require(!ds4_session_load_snapshot(s,&t.buf,error,sizeof(error)),"load");
            double loaded=now();
            sync_to(s,&tokens);
            require(ds4_session_argmax(s)==ref[0],"first");
            double first=now();
            continuation(s,ref,1);
            printf("{\"c\":%d,\"trial\":%d,\"mode\":\"%s\",\"bytes\":%zu,\"wasted\":%zu,"
                "\"decode_s\":%.6f,\"max_gap_s\":%.6f,\"spec_s\":%.6f,\"wait_s\":%.6f,"
                "\"load_s\":%.6f,\"first_s\":%.6f,\"matched\":32}\n",c,r,
                (const char *[]){"demand","hit","miss"}[mode],wanted->size,mode==2?files[0].size:0,
                arrival-start,gap,spec,ready-arrival,loaded-ready,first-arrival);
            fflush(stdout);
            ds4_session_free(s);
        }
    }
    for (int i=0;i<31;i++) ds4_session_free(active[i].session);
    for (int i=0;i<2;i++) fclose(files[i].fp);
    free(t.buf.ptr);
    ds4_tokens_free(&tokens);
    ds4_engine_close(e);
    return 0;
}
