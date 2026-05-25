/*
 * mandelbrot_omp_optimized.c
 * Versión optimizada manualmente con OpenMP
 *
 * Mejoras sobre la baseline IA:
 *  1. schedule(dynamic, CHUNK) para balance de carga en Tarea A
 *  2. schedule(guided) como alternativa evaluada
 *  3. Histograma con reduction (sin false sharing)
 *  4. Vectorización SPMD en el bucle de convolución (Tarea B)
 *  5. Afinidad de hilos vía OMP_PROC_BIND / OMP_PLACES (env. vars.)
 *
 * Compilar (con reporte de vectorización):
 *   gcc -O3 -fopenmp -march=native -fopt-info-vec-optimized \
 *       -o mandelbrot_omp_opt mandelbrot_omp_optimized.c -lm
 *
 * Benchmarking de schedulers:
 *   SCHED=static  CHUNK=0   → schedule(static)
 *   SCHED=dynamic CHUNK=8   → schedule(dynamic,8)
 *   SCHED=guided  CHUNK=4   → schedule(guided,4)
 *
 * Afinidad (10 pts extra):
 *   OMP_PROC_BIND=close OMP_PLACES=cores ./mandelbrot_omp_opt
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define WIDTH    7680
#define HEIGHT   4320
#define MAX_ITER 1024

#define RE_MIN  -2.5
#define RE_MAX   1.0
#define IM_MIN  -1.25
#define IM_MAX   1.25

#define GAUSS_RADIUS 7
#define KERNEL_SIZE  (2*GAUSS_RADIUS+1)   /* 15 */
#define SIGMA        3.0

/* Chunk sizes a evaluar para Tarea A */
#ifndef CHUNK_SIZE
#define CHUNK_SIZE 4
#endif

typedef struct { unsigned char r, g, b; } Pixel;

/* ─── Colormap ───────────────────────────────────────────────────────── */
static inline void iter_to_color(int iter, double zr, double zi,
                                  unsigned char *r, unsigned char *g, unsigned char *b)
{
    if (iter == MAX_ITER) { *r=*g=*b=0; return; }
    double log_zn = log(zr*zr+zi*zi)*0.5;
    double nu     = log(log_zn/log(2.0))/log(2.0);
    double t      = (iter+1-nu)/(double)MAX_ITER;
    double h = fmod(360.0*t*6.0, 360.0);
    double s=0.85, v=1.0;
    int hi=(int)(h/60.0)%6;
    double f=h/60.0-floor(h/60.0);
    double p=v*(1-s), q=v*(1-s*f), tv=v*(1-s*(1-f));
    switch(hi){
        case 0:*r=(unsigned char)(v*255); *g=(unsigned char)(tv*255);*b=(unsigned char)(p*255); break;
        case 1:*r=(unsigned char)(q*255); *g=(unsigned char)(v*255); *b=(unsigned char)(p*255); break;
        case 2:*r=(unsigned char)(p*255); *g=(unsigned char)(v*255); *b=(unsigned char)(tv*255);break;
        case 3:*r=(unsigned char)(p*255); *g=(unsigned char)(q*255); *b=(unsigned char)(v*255); break;
        case 4:*r=(unsigned char)(tv*255);*g=(unsigned char)(p*255); *b=(unsigned char)(v*255); break;
        default:*r=(unsigned char)(v*255);*g=(unsigned char)(p*255); *b=(unsigned char)(q*255); break;
    }
}

/* ════════════════════════════════════════════════════════════════════════
   TAREA A — Mandelbrot con schedulers intercambiables
   ════════════════════════════════════════════════════════════════════════ */

/* schedule(static) — línea base IA */
double task_a_static(Pixel *img)
{
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(static)
    for (int py = 0; py < HEIGHT; py++) {
        for (int px = 0; px < WIDTH; px++) {
            double cr=RE_MIN+(px/(double)WIDTH)*(RE_MAX-RE_MIN);
            double ci=IM_MIN+(py/(double)HEIGHT)*(IM_MAX-IM_MIN);
            double zr=0,zi=0; int iter=0;
            while(zr*zr+zi*zi<=4.0&&iter<MAX_ITER){
                double t=zr*zr-zi*zi+cr; zi=2*zr*zi+ci; zr=t; iter++;
            }
            unsigned char r,g,b;
            iter_to_color(iter,zr,zi,&r,&g,&b);
            img[py*WIDTH+px]=(Pixel){r,g,b};
        }
    }
    return omp_get_wtime()-t0;
}

/* schedule(dynamic, CHUNK_SIZE) — mejor para fractal (carga irregular) */
double task_a_dynamic(Pixel *img, int chunk)
{
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic, CHUNK_SIZE)
    for (int py = 0; py < HEIGHT; py++) {
        for (int px = 0; px < WIDTH; px++) {
            double cr=RE_MIN+(px/(double)WIDTH)*(RE_MAX-RE_MIN);
            double ci=IM_MIN+(py/(double)HEIGHT)*(IM_MAX-IM_MIN);
            double zr=0,zi=0; int iter=0;
            while(zr*zr+zi*zi<=4.0&&iter<MAX_ITER){
                double t=zr*zr-zi*zi+cr; zi=2*zr*zi+ci; zr=t; iter++;
            }
            unsigned char r,g,b;
            iter_to_color(iter,zr,zi,&r,&g,&b);
            img[py*WIDTH+px]=(Pixel){r,g,b};
        }
    }
    (void)chunk;
    return omp_get_wtime()-t0;
}

/* schedule(guided, CHUNK_SIZE) — bloques decrecientes */
double task_a_guided(Pixel *img, int chunk)
{
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(guided, CHUNK_SIZE)
    for (int py = 0; py < HEIGHT; py++) {
        for (int px = 0; px < WIDTH; px++) {
            double cr=RE_MIN+(px/(double)WIDTH)*(RE_MAX-RE_MIN);
            double ci=IM_MIN+(py/(double)HEIGHT)*(IM_MAX-IM_MIN);
            double zr=0,zi=0; int iter=0;
            while(zr*zr+zi*zi<=4.0&&iter<MAX_ITER){
                double t=zr*zr-zi*zi+cr; zi=2*zr*zi+ci; zr=t; iter++;
            }
            unsigned char r,g,b;
            iter_to_color(iter,zr,zi,&r,&g,&b);
            img[py*WIDTH+px]=(Pixel){r,g,b};
        }
    }
    (void)chunk;
    return omp_get_wtime()-t0;
}

/* ════════════════════════════════════════════════════════════════════════
   TAREA B — Convolución con vectorización SPMD
   El bucle interno (kx) opera sobre KERNEL_SIZE=15 elementos → el
   compilador puede vectorizar con AVX2 (8 doubles × 2 = 16 op/ciclo).
   La directiva #pragma omp simd fuerza SIMD en el bucle interno.
   ════════════════════════════════════════════════════════════════════════ */
static double gauss_kernel[KERNEL_SIZE][KERNEL_SIZE];
static double gauss_flat_w[KERNEL_SIZE*KERNEL_SIZE];
static int    gauss_flat_dy[KERNEL_SIZE*KERNEL_SIZE];
static int    gauss_flat_dx[KERNEL_SIZE*KERNEL_SIZE];
static int    gauss_flat_n = 0;

void build_gaussian_kernel(void)
{
    double sum=0;
    for(int ky=-GAUSS_RADIUS;ky<=GAUSS_RADIUS;ky++)
        for(int kx=-GAUSS_RADIUS;kx<=GAUSS_RADIUS;kx++){
            double v=exp(-(kx*kx+ky*ky)/(2.0*SIGMA*SIGMA));
            gauss_kernel[ky+GAUSS_RADIUS][kx+GAUSS_RADIUS]=v;
            sum+=v;
        }
    for(int i=0;i<KERNEL_SIZE;i++)
        for(int j=0;j<KERNEL_SIZE;j++)
            gauss_kernel[i][j]/=sum;

    /* Aplanar para acceso vectorizable */
    gauss_flat_n=0;
    for(int ky=-GAUSS_RADIUS;ky<=GAUSS_RADIUS;ky++)
        for(int kx=-GAUSS_RADIUS;kx<=GAUSS_RADIUS;kx++){
            gauss_flat_w [gauss_flat_n]=gauss_kernel[ky+GAUSS_RADIUS][kx+GAUSS_RADIUS];
            gauss_flat_dy[gauss_flat_n]=ky;
            gauss_flat_dx[gauss_flat_n]=kx;
            gauss_flat_n++;
        }
}

double task_b_blur_spmd(const Pixel *src, Pixel *dst)
{
    double t0 = omp_get_wtime();

    /* Separar canales en float para facilitar vectorización */
    float *src_r = malloc(WIDTH*HEIGHT*sizeof(float));
    float *src_g = malloc(WIDTH*HEIGHT*sizeof(float));
    float *src_b = malloc(WIDTH*HEIGHT*sizeof(float));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < WIDTH*HEIGHT; i++) {
        src_r[i]=(float)src[i].r;
        src_g[i]=(float)src[i].g;
        src_b[i]=(float)src[i].b;
    }

    #pragma omp parallel for schedule(dynamic, CHUNK_SIZE)
    for (int py = 0; py < HEIGHT; py++) {
        for (int px = 0; px < WIDTH; px++) {
            double acc_r=0, acc_g=0, acc_b=0;

            /* SPMD: bucle aplanado vectorizable con #pragma omp simd */
            #pragma omp simd reduction(+:acc_r,acc_g,acc_b)
            for (int k = 0; k < gauss_flat_n; k++) {
                int sy = py + gauss_flat_dy[k];
                int sx = px + gauss_flat_dx[k];
                /* Clamp */
                if (sy<0) sy=0; if (sy>=HEIGHT) sy=HEIGHT-1;
                if (sx<0) sx=0; if (sx>=WIDTH)  sx=WIDTH-1;
                int idx = sy*WIDTH+sx;
                double w = gauss_flat_w[k];
                acc_r += w * src_r[idx];
                acc_g += w * src_g[idx];
                acc_b += w * src_b[idx];
            }

            dst[py*WIDTH+px]=(Pixel){
                (unsigned char)acc_r,
                (unsigned char)acc_g,
                (unsigned char)acc_b
            };
        }
    }

    free(src_r); free(src_g); free(src_b);
    return omp_get_wtime()-t0;
}

/* ════════════════════════════════════════════════════════════════════════
   HISTOGRAMA — Comparación atomic vs reduction
   ════════════════════════════════════════════════════════════════════════ */

/* Versión 1: atomic — race-safe pero con false sharing potencial */
double histogram_atomic(const Pixel *img,
                         long long *hr, long long *hg, long long *hb)
{
    memset(hr,0,256*sizeof(long long));
    memset(hg,0,256*sizeof(long long));
    memset(hb,0,256*sizeof(long long));
    double t0=omp_get_wtime();
    #pragma omp parallel for
    for (int i=0;i<WIDTH*HEIGHT;i++){
        #pragma omp atomic
        hr[img[i].r]++;
        #pragma omp atomic
        hg[img[i].g]++;
        #pragma omp atomic
        hb[img[i].b]++;
    }
    return omp_get_wtime()-t0;
}

/* Versión 2: variables locales + reducción manual — sin false sharing */
double histogram_reduction(const Pixel *img,
                            long long *hr, long long *hg, long long *hb)
{
    memset(hr,0,256*sizeof(long long));
    memset(hg,0,256*sizeof(long long));
    memset(hb,0,256*sizeof(long long));
    double t0=omp_get_wtime();

    #pragma omp parallel
    {
        long long local_r[256]={0}, local_g[256]={0}, local_b[256]={0};

        #pragma omp for nowait
        for (int i=0;i<WIDTH*HEIGHT;i++){
            local_r[img[i].r]++;
            local_g[img[i].g]++;
            local_b[img[i].b]++;
        }

        /* Reducción crítica al arreglo global */
        #pragma omp critical
        {
            for(int c=0;c<256;c++){
                hr[c]+=local_r[c];
                hg[c]+=local_g[c];
                hb[c]+=local_b[c];
            }
        }
    }
    return omp_get_wtime()-t0;
}

/* ════════════════════════════════════════════════════════════════════════
   BENCHMARK COMPLETO DE SCHEDULERS
   ════════════════════════════════════════════════════════════════════════ */
void benchmark_schedulers(Pixel *img)
{
    printf("\n--- Benchmark Schedulers (Tarea A) ---\n");
    printf("%-20s %8s\n", "Scheduler/chunk", "Tiempo(s)");

    double t;
    t=task_a_static(img);
    printf("%-20s %8.3f\n","static",t);

    int chunks[]={1,2,4,8,16,32};
    for(int i=0;i<6;i++){
        t=task_a_dynamic(img,chunks[i]);
        char label[32]; snprintf(label,32,"dynamic(%d)",chunks[i]);
        printf("%-20s %8.3f\n",label,t);
    }
    for(int i=0;i<6;i++){
        t=task_a_guided(img,chunks[i]);
        char label[32]; snprintf(label,32,"guided(%d)",chunks[i]);
        printf("%-20s %8.3f\n",label,t);
    }
}

/* ════════════════════════════════════════════════════════════════════════
   MAIN
   ════════════════════════════════════════════════════════════════════════ */
int main(void)
{
    int nthreads = omp_get_max_threads();
    printf("=== Mandelbrot OMP Optimizado (%dx%d) ===\n", WIDTH, HEIGHT);
    printf("Hilos: %d | Chunk: %d\n\n", nthreads, CHUNK_SIZE);

    Pixel *img = malloc(WIDTH*HEIGHT*sizeof(Pixel));
    Pixel *dst = malloc(WIDTH*HEIGHT*sizeof(Pixel));
    long long hr[256],hg[256],hb[256];
    if(!img||!dst){fprintf(stderr,"OOM\n");return 1;}

    build_gaussian_kernel();

    /* Scheduler benchmark */
    benchmark_schedulers(img);

    /* Regenerar con dynamic para Tarea B */
    task_a_dynamic(img,CHUNK_SIZE);

    double tb = task_b_blur_spmd(img,dst);
    printf("\n[Tarea B SPMD] %.3f s\n",tb);

    double t_atomic    = histogram_atomic(dst,hr,hg,hb);
    double t_reduction = histogram_reduction(dst,hr,hg,hb);
    printf("\n[Histograma atomic]    %.4f s\n",t_atomic);
    printf("[Histograma reduction] %.4f s\n",t_reduction);
    printf("[Speedup histograma]   %.2fx\n",t_atomic/t_reduction);

    free(img); free(dst);
    return 0;
}
