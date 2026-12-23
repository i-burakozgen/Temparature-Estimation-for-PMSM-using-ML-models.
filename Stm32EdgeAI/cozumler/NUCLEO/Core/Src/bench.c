/* bench.c - DWT cycle counter and median timing (Steps 13-14).
 * ARMv7-M Architecture Reference Manual: C1.6 (DEMCR), C1.8 (DWT). */
#include <stdlib.h>
#include "stm32f4xx.h"          /* CMSIS names: CoreDebug, DWT, the _Msk bit masks */
#include "bench.h"
#include "models.h"

void dwt_init(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;   /* TODO 1: main switch. |= keeps the other bits as they are */
    DWT->CYCCNT = 0;                                  /* TODO 2 */
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;              /* TODO 3: start counting */
}

/* qsort compare: -1, 0 or +1. NOT "return x - y": unsigned subtraction can wrap. */
int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a;                /* "this address holds a uint32_t", then read it */
    uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

uint32_t measure_median_cycles(void)
{
    static uint32_t c[N_RUNS];                        /* static: 404 bytes not on the stack */
    for (uint32_t k = 0; k < N_RUNS; k++) {           /* TODO 1 */
        uint32_t row = k % N_GOLDEN_ROWS;                  /* a new input each time */
        uint32_t t0 = DWT->CYCCNT;
        sink = run_inference(row);
        c[k] = DWT->CYCCNT - t0;                      /* right even if the counter wrapped */
    }
    qsort(c, N_RUNS, sizeof c[0], cmp_u32);           /* TODO 2 */
    return c[N_RUNS / 2];                             /* TODO 3: the middle one = median */
}
