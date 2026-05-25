/*
 * mandelbrot_omp_baseline.c
 * "Línea Base Paralela de la IA" — paralelización OpenMP del código secuencial
 * Paralelización directa con #pragma omp parallel for (schedule static por defecto)
 *
 * Compilar: gcc -O2 -fopenmp -o mandelbrot_omp_baseline mandelbrot_omp_baseline.c -lm
 * Uso: OMP_NUM_THREADS=8 ./mandelbrot_omp_baseline
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define WIDTH   7680
#define HEIGHT  4320
#define MAX_ITER 1024

#define RE_MIN  -2.5
#define RE_MAX   1.0
#define IM_MIN  -1.25
#define IM_MAX   1.25

#define GAUSS_RADIUS 7
#define KERNEL_SIZE  (2*GAUSS_RADIUS+1)
#define SIGMA        3.0

typedef struct { unsigned char r, g, b; } Pixel;

/* ─── Colormap (idéntico al secuencial) ─────────────────────────────── */
static void iter_to_color(int iter, double zr, double zi,
                           unsigned char *r, unsigned char *g, unsigned char *b)
{
    if (iter == MAX_ITER) { *r = *g = *b = 0; return; }
    double log_zn = log(zr*zr + zi*zi) / 2.0;
    double nu     = log(log_zn / log(2.0)) / log(2.0);
    double t      = (iter + 1 - nu) / (double)MAX_ITER;
    double h = fmod(360.0 * t * 6.0, 360.0);
    double s = 0.85, v = 1.0;
    int    hi = (int)(h / 60.0) % 6;
    double f  = h/60.0 - floor(h/60.0);
    double p  = v*(1-s), q = v*(1-s*f), tv = v*(1-s*(1-f));
    switch(hi) {
        case 0: *r=(unsigned char)(v*255);  *g=(unsigned char)(tv*255); *b=(unsigned char)(p*255);  break;
        case 1: *r=(unsigned char)(q*255);  *g=(unsigned char)(v*255);  *b=(unsigned char)(p*255);  break;
        case 2: *r=(unsigned char)(p*255);  *g=(unsigned char)(v*255);  *b=(unsigned char)(tv*255); break;
        case 3: *r=(unsigned char)(p*255);  *g=(unsigned char)(q*255);  *b=(unsigned char)(v*255);  break;
        case 4: *r=(unsigned char)(tv*255); *g=(unsigned char)(p*255);  *b=(unsigned char)(v*255);  break;
        default:*r=(unsigned char)(v*255);  *g=(unsigned char)(p*255);  *b=(unsigned char)(q*255);  break;
    }
}

/* ─── TAREA A: Mandelbrot paralelo (baseline IA — schedule static) ─── */
void task_a_mandelbrot_omp(Pixel *img)
{
    printf("[Tarea A-OMP] %d hilos, schedule(static)\n", omp_get_max_threads());
    double t0 = omp_get_wtime();

    /* NOTA IA: paralelización simple del bucle externo.
       Problema: schedule(static) divide filas uniformemente, pero las filas
       del centro del fractal tienen más iteraciones → DESBALANCE DE CARGA. */
    #pragma omp parallel for schedule(static)
    for (int py = 0; py < HEIGHT; py++) {
        for (int px = 0; px < WIDTH; px++) {
            double c_re = RE_MIN + (px/(double)WIDTH)  * (RE_MAX-RE_MIN);
            double c_im = IM_MIN + (py/(double)HEIGHT) * (IM_MAX-IM_MIN);
            double zr = 0.0, zi = 0.0;
            int iter = 0;
            while (zr*zr + zi*zi <= 4.0 && iter < MAX_ITER) {
                double tmp = zr*zr - zi*zi + c_re;
                zi = 2.0*zr*zi + c_im;
                zr = tmp;
                iter++;
            }
            unsigned char r, g, b;
            iter_to_color(iter, zr, zi, &r, &g, &b);
            img[py*WIDTH + px] = (Pixel){r, g, b};
        }
    }

    printf("[Tarea A-OMP] %.3f s\n", omp_get_wtime()-t0);
}

/* ─── Kernel Gaussiano ───────────────────────────────────────────────── */
void build_gaussian_kernel(double kernel[KERNEL_SIZE][KERNEL_SIZE])
{
    double sum = 0.0;
    for (int ky = -GAUSS_RADIUS; ky <= GAUSS_RADIUS; ky++)
        for (int kx = -GAUSS_RADIUS; kx <= GAUSS_RADIUS; kx++) {
            double v = exp(-(kx*kx+ky*ky)/(2.0*SIGMA*SIGMA));
            kernel[ky+GAUSS_RADIUS][kx+GAUSS_RADIUS] = v;
            sum += v;
        }
    for (int i = 0; i < KERNEL_SIZE; i++)
        for (int j = 0; j < KERNEL_SIZE; j++)
            kernel[i][j] /= sum;
}

/* ─── TAREA B: Convolución paralela (baseline IA — schedule static) ── */
void task_b_gaussian_blur_omp(const Pixel *src, Pixel *dst)
{
    printf("[Tarea B-OMP] Gaussian Blur, %d hilos\n", omp_get_max_threads());
    double t0 = omp_get_wtime();

    double kernel[KERNEL_SIZE][KERNEL_SIZE];
    build_gaussian_kernel(kernel);

    /* NOTA IA: el kernel se declara shared implícitamente; accesos de solo lectura,
       sin condiciones de carrera. Cada hilo escribe en filas distintas de dst. */
    #pragma omp parallel for schedule(static)
    for (int py = 0; py < HEIGHT; py++) {
        for (int px = 0; px < WIDTH; px++) {
            double acc_r=0, acc_g=0, acc_b=0;
            for (int ky = -GAUSS_RADIUS; ky <= GAUSS_RADIUS; ky++) {
                for (int kx = -GAUSS_RADIUS; kx <= GAUSS_RADIUS; kx++) {
                    int sy = py+ky, sx = px+kx;
                    if (sy < 0) sy=0; if (sy >= HEIGHT) sy=HEIGHT-1;
                    if (sx < 0) sx=0; if (sx >= WIDTH)  sx=WIDTH-1;
                    double w = kernel[ky+GAUSS_RADIUS][kx+GAUSS_RADIUS];
                    const Pixel *p = &src[sy*WIDTH+sx];
                    acc_r += w*p->r; acc_g += w*p->g; acc_b += w*p->b;
                }
            }
            dst[py*WIDTH+px] = (Pixel){
                (unsigned char)acc_r,
                (unsigned char)acc_g,
                (unsigned char)acc_b
            };
        }
    }

    printf("[Tarea B-OMP] %.3f s\n", omp_get_wtime()-t0);
}

/* ─── Histograma con atomic (versión naive — baseline IA) ────────────
   PROBLEMA DE FALSE SHARING: si hist_r/g/b son arreglos contiguos en
   memoria, diferentes hilos actualizan posiciones adyacentes → múltiples
   hilos comparten la misma línea de caché (64 bytes = 8 long long).
   El atomic evita la race condition pero no el false sharing. ──────── */
void compute_histogram_atomic(const Pixel *img,
                               long long *hist_r,
                               long long *hist_g,
                               long long *hist_b)
{
    memset(hist_r, 0, 256*sizeof(long long));
    memset(hist_g, 0, 256*sizeof(long long));
    memset(hist_b, 0, 256*sizeof(long long));

    #pragma omp parallel for
    for (int i = 0; i < WIDTH*HEIGHT; i++) {
        #pragma omp atomic
        hist_r[img[i].r]++;
        #pragma omp atomic
        hist_g[img[i].g]++;
        #pragma omp atomic
        hist_b[img[i].b]++;
    }
}

int main(void)
{
    printf("=== Mandelbrot OMP Baseline (%dx%d) — %d hilos ===\n",
           WIDTH, HEIGHT, omp_get_max_threads());

    Pixel *img_mandelbrot = malloc(WIDTH*HEIGHT*sizeof(Pixel));
    Pixel *img_blurred    = malloc(WIDTH*HEIGHT*sizeof(Pixel));
    long long hist_r[256], hist_g[256], hist_b[256];

    if (!img_mandelbrot || !img_blurred) {
        fprintf(stderr, "Sin memoria\n"); return 1;
    }

    double total = omp_get_wtime();
    task_a_mandelbrot_omp(img_mandelbrot);
    task_b_gaussian_blur_omp(img_mandelbrot, img_blurred);
    compute_histogram_atomic(img_blurred, hist_r, hist_g, hist_b);
    printf("[Total] %.3f s\n", omp_get_wtime()-total);

    free(img_mandelbrot); free(img_blurred);
    return 0;
}
