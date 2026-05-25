# Makefile — Proyecto Mandelbrot OpenMP
CC      = gcc
CFLAGS  = -O3 -march=native -fopenmp -lm
VECFLAG = -fopt-info-vec-optimized
WFLAGS  = -Wall -Wextra

SRC = src
BIN = .

all: seq baseline optimized benchmark

seq:
	$(CC) $(CFLAGS) $(WFLAGS) -o $(BIN)/mandelbrot_seq    $(SRC)/mandelbrot_seq.c

baseline:
	$(CC) $(CFLAGS) $(WFLAGS) -o $(BIN)/mandelbrot_baseline $(SRC)/mandelbrot_omp_baseline.c

optimized:
	$(CC) $(CFLAGS) $(WFLAGS) $(VECFLAG) -o $(BIN)/mandelbrot_opt $(SRC)/mandelbrot_omp_optimized.c

benchmark:
	$(CC) $(CFLAGS) $(WFLAGS) -o $(BIN)/benchmark_threads  $(SRC)/benchmark_threads.c

# Compilar con diferentes chunk sizes para comparar
bench_chunks:
	for chunk in 1 2 4 8 16 32; do \
		$(CC) $(CFLAGS) -DCHUNK_SIZE=$$chunk \
		    -o $(BIN)/mandelbrot_opt_chunk$$chunk \
		    $(SRC)/mandelbrot_omp_optimized.c; \
	done

# Correr benchmark y guardar CSV
run_benchmark:
	OMP_NUM_THREADS=$(shell nproc) \
	OMP_PROC_BIND=close OMP_PLACES=cores \
	./benchmark_threads > results/benchmark.csv
	@echo "Resultados en results/benchmark.csv"

clean:
	rm -f $(BIN)/mandelbrot_seq $(BIN)/mandelbrot_baseline \
	      $(BIN)/mandelbrot_opt $(BIN)/benchmark_threads \
	      $(BIN)/mandelbrot_opt_chunk*
