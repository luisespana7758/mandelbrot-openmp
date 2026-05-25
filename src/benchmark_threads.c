/*
 * benchmark_threads.c
 * Mide tiempo de Tarea A y Tarea B para 1..N_MAX hilos.
 * Genera datos CSV listos para graficar.
 *
 * Compilar:
 *   gcc -O3 -fopenmp -march=native -o benchmark_threads benchmark_threads.c -lm
 *
 * Ejecutar:
 *   ./benchmark_threads > resultados.csv
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

/* Resolución reducida para benchmark rápido; cambiar a 7680x4320 para final */
#define WIDTH    3840
#define HEIGHT   2160
#define MAX_ITER 1024

#define RE_MIN  -2.5
#define RE_MAX   1.0
#define IM_MIN  -1.25
#define IM_MAX   1.25

#define GAUSS_RADIUS 7
#define KERNEL_SIZE  (2*GAUSS_RADIUS+1)
#define SIGMA        3.0
#define CHUNK        4

typedef struct { unsigned char r, g, b; } Pixel;

static inline void iter_to_color(int iter, double zr, double zi,
                                  unsigned char *r, unsigned char *g, unsigned char *b)
{
    if(iter==MAX_ITER){*r=*g=*b=0;return;}
    double lz=log(zr*zr+zi*zi)*0.5;
    double nu=log(lz/log(2))/log(2);
    double t=(iter+1-nu)/(double)MAX_ITER;
    double h=fmod(360*t*6,360);
    double s=0.85,v=1;
    int hi=(int)(h/60)%6; double f=h/60-floor(h/60);
    double p=v*(1-s),q=v*(1-s*f),tv=v*(1-s*(1-f));
    switch(hi){
        case 0:*r=(unsigned char)(v*255);*g=(unsigned char)(tv*255);*b=(unsigned char)(p*255);break;
        case 1:*r=(unsigned char)(q*255);*g=(unsigned char)(v*255);*b=(unsigned char)(p*255);break;
        case 2:*r=(unsigned char)(p*255);*g=(unsigned char)(v*255);*b=(unsigned char)(tv*255);break;
        case 3:*r=(unsigned char)(p*255);*g=(unsigned char)(q*255);*b=(unsigned char)(v*255);break;
        case 4:*r=(unsigned char)(tv*255);*g=(unsigned char)(p*255);*b=(unsigned char)(v*255);break;
        default:*r=(unsigned char)(v*255);*g=(unsigned char)(p*255);*b=(unsigned char)(q*255);break;
    }
}

double run_task_a(Pixel *img, int nthreads)
{
    omp_set_num_threads(nthreads);
    double t0=omp_get_wtime();
    #pragma omp parallel for schedule(dynamic,CHUNK)
    for(int py=0;py<HEIGHT;py++)
        for(int px=0;px<WIDTH;px++){
            double cr=RE_MIN+(px/(double)WIDTH)*(RE_MAX-RE_MIN);
            double ci=IM_MIN+(py/(double)HEIGHT)*(IM_MAX-IM_MIN);
            double zr=0,zi=0; int it=0;
            while(zr*zr+zi*zi<=4&&it<MAX_ITER){double t=zr*zr-zi*zi+cr;zi=2*zr*zi+ci;zr=t;it++;}
            unsigned char r,g,b; iter_to_color(it,zr,zi,&r,&g,&b);
            img[py*WIDTH+px]=(Pixel){r,g,b};
        }
    return omp_get_wtime()-t0;
}

double run_task_b(const Pixel *src, Pixel *dst, int nthreads)
{
    static double kernel[KERNEL_SIZE][KERNEL_SIZE];
    static int built=0;
    if(!built){
        double sum=0;
        for(int ky=-GAUSS_RADIUS;ky<=GAUSS_RADIUS;ky++)
            for(int kx=-GAUSS_RADIUS;kx<=GAUSS_RADIUS;kx++){
                double v=exp(-(kx*kx+ky*ky)/(2*SIGMA*SIGMA));
                kernel[ky+GAUSS_RADIUS][kx+GAUSS_RADIUS]=v; sum+=v;
            }
        for(int i=0;i<KERNEL_SIZE;i++) for(int j=0;j<KERNEL_SIZE;j++) kernel[i][j]/=sum;
        built=1;
    }

    omp_set_num_threads(nthreads);
    double t0=omp_get_wtime();

    float *sr=malloc(WIDTH*HEIGHT*sizeof(float));
    float *sg=malloc(WIDTH*HEIGHT*sizeof(float));
    float *sb=malloc(WIDTH*HEIGHT*sizeof(float));
    for(int i=0;i<WIDTH*HEIGHT;i++){sr[i]=src[i].r;sg[i]=src[i].g;sb[i]=src[i].b;}

    #pragma omp parallel for schedule(dynamic,CHUNK)
    for(int py=0;py<HEIGHT;py++)
        for(int px=0;px<WIDTH;px++){
            double ar=0,ag=0,ab=0;
            for(int ky=-GAUSS_RADIUS;ky<=GAUSS_RADIUS;ky++)
                for(int kx=-GAUSS_RADIUS;kx<=GAUSS_RADIUS;kx++){
                    int sy=py+ky,sx=px+kx;
                    if(sy<0)sy=0; if(sy>=HEIGHT)sy=HEIGHT-1;
                    if(sx<0)sx=0; if(sx>=WIDTH)sx=WIDTH-1;
                    double w=kernel[ky+GAUSS_RADIUS][kx+GAUSS_RADIUS];
                    int idx=sy*WIDTH+sx;
                    ar+=w*sr[idx]; ag+=w*sg[idx]; ab+=w*sb[idx];
                }
            dst[py*WIDTH+px]=(Pixel){(unsigned char)ar,(unsigned char)ag,(unsigned char)ab};
        }

    free(sr);free(sg);free(sb);
    return omp_get_wtime()-t0;
}

int main(void)
{
    int max_logical = omp_get_max_threads();
    int test_max    = max_logical * 2;   /* hasta el doble de núcleos lógicos */

    Pixel *img = malloc(WIDTH*HEIGHT*sizeof(Pixel));
    Pixel *dst = malloc(WIDTH*HEIGHT*sizeof(Pixel));
    if(!img||!dst){fprintf(stderr,"OOM\n");return 1;}

    /* Calentar caché con 1 hilo */
    run_task_a(img,1);

    /* Tiempo base con 1 hilo (referencia para speedup) */
    double base_a = run_task_a(img,1);
    double base_b = run_task_b(img,dst,1);
    double base_total = base_a+base_b;

    printf("# Benchmark: %dx%d Mandelbrot + Gaussian Blur\n",WIDTH,HEIGHT);
    printf("# Núcleos lógicos detectados: %d\n",max_logical);
    printf("threads,time_a,time_b,time_total,speedup_a,speedup_b,speedup_total,efficiency\n");
    printf("1,%.4f,%.4f,%.4f,1.0000,1.0000,1.0000,100.00\n",
           base_a,base_b,base_total);

    for(int nt=2;nt<=test_max;nt++){
        double ta=run_task_a(img,nt);
        double tb=run_task_b(img,dst,nt);
        double tt=ta+tb;
        double sa=base_a/ta, sb=base_b/tb, st=base_total/tt;
        double eff=st/nt*100.0;
        printf("%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f\n",
               nt,ta,tb,tt,sa,sb,st,eff);
    }

    free(img);free(dst);
    return 0;
}
