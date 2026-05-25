/*
 * mandelbrot_seq.c
 * Código base secuencial - Generado como punto de partida
 * Tarea A: Generación de imagen Mandelbrot 8K (7680x4320)
 * Tarea B: Filtro de convolución 2D (Desenfoque Gaussiano radio 7)
 *
 * Compilar: gcc -O2 -o mandelbrot_seq mandelbrot_seq.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ─── Dimensiones 8K ─────────────────────────────────────────────────── */
#define WIDTH   7680
#define HEIGHT  4320
#define MAX_ITER 1024

/* ─── Parámetros del fractal ─────────────────────────────────────────── */
#define RE_MIN  -2.5
#define RE_MAX   1.0
#define IM_MIN  -1.25
#define IM_MAX   1.25

/* ─── Radio del kernel Gaussiano ─────────────────────────────────────── */
#define GAUSS_RADIUS 7
#define KERNEL_SIZE  (2*GAUSS_RADIUS+1)  /* 15x15 */
#define SIGMA        3.0

/* ─── Estructura de imagen RGB ───────────────────────────────────────── */
typedef struct {
    unsigned char r, g, b;
} Pixel;

/* ─── Mapa de colores (smooth coloring) ─────────────────────────────── */
static void iter_to_color(int iter, double zr, double zi,
                           unsigned char *r, unsigned char *g, unsigned char *b)
{
    if (iter == MAX_ITER) { *r = *g = *b = 0; return; }

    /* Smooth iteration count */
    double log_zn = log(zr*zr + zi*zi) / 2.0;
    double nu     = log(log_zn / log(2.0)) / log(2.0);
    double t      = (iter + 1 - nu) / (double)MAX_ITER;

    /* Paleta HSV simplificada */
    double h = fmod(360.0 * t * 6.0, 360.0);
    double s = 0.85, v = (iter < MAX_ITER) ? 1.0 : 0.0;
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

/* ─── TAREA A: Generar Mandelbrot ────────────────────────────────────── */
void task_a_mandelbrot(Pixel *img)
{
    printf("[Tarea A] Generando Mandelbrot %dx%d...\n", WIDTH, HEIGHT);
    clock_t t0 = clock();

    for (int py = 0; py < HEIGHT; py++) {
        for (int px = 0; px < WIDTH; px++) {
            double c_re = RE_MIN + (px / (double)WIDTH)  * (RE_MAX - RE_MIN);
            double c_im = IM_MIN + (py / (double)HEIGHT) * (IM_MAX - IM_MIN);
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

    double elapsed = (double)(clock()-t0)/CLOCKS_PER_SEC;
    printf("[Tarea A] Completado en %.3f s\n", elapsed);
}

/* ─── Construir kernel Gaussiano ─────────────────────────────────────── */
void build_gaussian_kernel(double kernel[KERNEL_SIZE][KERNEL_SIZE])
{
    double sum = 0.0;
    for (int ky = -GAUSS_RADIUS; ky <= GAUSS_RADIUS; ky++) {
        for (int kx = -GAUSS_RADIUS; kx <= GAUSS_RADIUS; kx++) {
            double v = exp(-(kx*kx + ky*ky)/(2.0*SIGMA*SIGMA));
            kernel[ky+GAUSS_RADIUS][kx+GAUSS_RADIUS] = v;
            sum += v;
        }
    }
    /* Normalizar */
    for (int i = 0; i < KERNEL_SIZE; i++)
        for (int j = 0; j < KERNEL_SIZE; j++)
            kernel[i][j] /= sum;
}

/* ─── TAREA B: Filtro de convolución Gaussiano ───────────────────────── */
void task_b_gaussian_blur(const Pixel *src, Pixel *dst)
{
    printf("[Tarea B] Aplicando Gaussian Blur (radio=%d, sigma=%.1f)...\n",
           GAUSS_RADIUS, SIGMA);
    clock_t t0 = clock();

    double kernel[KERNEL_SIZE][KERNEL_SIZE];
    build_gaussian_kernel(kernel);

    for (int py = 0; py < HEIGHT; py++) {
        for (int px = 0; px < WIDTH; px++) {
            double acc_r = 0, acc_g = 0, acc_b = 0;

            for (int ky = -GAUSS_RADIUS; ky <= GAUSS_RADIUS; ky++) {
                for (int kx = -GAUSS_RADIUS; kx <= GAUSS_RADIUS; kx++) {
                    int sy = py + ky, sx = px + kx;
                    /* Clamp a los bordes */
                    if (sy < 0) sy = 0;
                    if (sy >= HEIGHT) sy = HEIGHT-1;
                    if (sx < 0) sx = 0;
                    if (sx >= WIDTH) sx = WIDTH-1;

                    double w = kernel[ky+GAUSS_RADIUS][kx+GAUSS_RADIUS];
                    const Pixel *p = &src[sy*WIDTH + sx];
                    acc_r += w * p->r;
                    acc_g += w * p->g;
                    acc_b += w * p->b;
                }
            }

            dst[py*WIDTH + px] = (Pixel){
                (unsigned char)acc_r,
                (unsigned char)acc_g,
                (unsigned char)acc_b
            };
        }
    }

    double elapsed = (double)(clock()-t0)/CLOCKS_PER_SEC;
    printf("[Tarea B] Completado en %.3f s\n", elapsed);
}

/* ─── Histograma de colores (secuencial) ─────────────────────────────── */
void compute_histogram(const Pixel *img, long long *hist_r,
                        long long *hist_g, long long *hist_b)
{
    memset(hist_r, 0, 256*sizeof(long long));
    memset(hist_g, 0, 256*sizeof(long long));
    memset(hist_b, 0, 256*sizeof(long long));

    for (int i = 0; i < WIDTH*HEIGHT; i++) {
        hist_r[img[i].r]++;
        hist_g[img[i].g]++;
        hist_b[img[i].b]++;
    }
}

/* ─── Guardar PPM ────────────────────────────────────────────────────── */
void save_ppm(const char *fname, const Pixel *img)
{
    FILE *f = fopen(fname, "wb");
    if (!f) { perror("fopen"); return; }
    fprintf(f, "P6\n%d %d\n255\n", WIDTH, HEIGHT);
    fwrite(img, sizeof(Pixel), WIDTH*HEIGHT, f);
    fclose(f);
    printf("[IO] Imagen guardada: %s\n", fname);
}

/* ─── Main ───────────────────────────────────────────────────────────── */
int main(void)
{
    printf("=== Mandelbrot Secuencial (%dx%d, %d iters max) ===\n",
           WIDTH, HEIGHT, MAX_ITER);

    Pixel *img_mandelbrot = malloc(WIDTH * HEIGHT * sizeof(Pixel));
    Pixel *img_blurred    = malloc(WIDTH * HEIGHT * sizeof(Pixel));
    long long hist_r[256], hist_g[256], hist_b[256];

    if (!img_mandelbrot || !img_blurred) {
        fprintf(stderr, "Error: no hay memoria suficiente\n");
        return 1;
    }

    clock_t total_start = clock();

    task_a_mandelbrot(img_mandelbrot);
    task_b_gaussian_blur(img_mandelbrot, img_blurred);
    compute_histogram(img_blurred, hist_r, hist_g, hist_b);

    double total = (double)(clock()-total_start)/CLOCKS_PER_SEC;
    printf("\n[Total] Tiempo secuencial: %.3f s\n", total);

    /* Guardar imágenes (opcional, comentar para benchmarks puros) */
    /* save_ppm("mandelbrot_8k.ppm",  img_mandelbrot); */
    /* save_ppm("mandelbrot_blur.ppm", img_blurred);   */

    /* Mostrar pico de histograma */
    long long max_r = 0;
    int peak_r = 0;
    for (int i = 0; i < 256; i++)
        if (hist_r[i] > max_r) { max_r = hist_r[i]; peak_r = i; }
    printf("[Histograma] Valor rojo más frecuente: %d (count=%lld)\n",
           peak_r, max_r);

    free(img_mandelbrot);
    free(img_blurred);
    return 0;
}
