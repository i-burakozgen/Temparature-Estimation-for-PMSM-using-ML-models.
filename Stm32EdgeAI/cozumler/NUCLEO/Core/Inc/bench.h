/* bench.h - DWT cycle counter and median timing (Steps 13-14). */
#ifndef BENCH_H
#define BENCH_H

#include <stdint.h>

#define N_RUNS 101

void dwt_init(void);
uint32_t measure_median_cycles(void);
int cmp_u32(const void *a, const void *b);

#endif /* BENCH_H */
