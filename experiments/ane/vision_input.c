/* A fixed-grid fixture for comparing vision towers using DS4's own preprocessing. */
#include "ds4_image.h"
#include <stdio.h>
int main(int argc, char **argv) {
    if (argc!=3) return 2;
    ds4_image img={0};
    ds4_image_patches p={0};
    char error[256]={0};
    if (!ds4_image_decode_file(&img,argv[1],error,sizeof(error)) ||
        !ds4_image_preprocess_qwen4(&p,&img,64,65,error,sizeof(error))) {
        fprintf(stderr,"%s\n",error);
        return 1;
    }
    fprintf(stderr,"%u x %u\n",p.grid_width,p.grid_height);
    if (p.grid_width!=16 || p.grid_height!=16) return 1;
    FILE *f=fopen(argv[2],"wb");
    if (!f || fwrite(p.patches,sizeof(float),256*768,f)!=256*768) return 1;
    return fclose(f)!=0;
}
