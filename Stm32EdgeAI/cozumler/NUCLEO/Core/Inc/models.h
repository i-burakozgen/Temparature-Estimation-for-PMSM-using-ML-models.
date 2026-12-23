/* models.h - which build runs on the NUCLEO, and the inference functions (Steps 14-15 + builds B1-B4, EWMA). */
#ifndef MODELS_H
#define MODELS_H

#include <stdint.h>

/* ===== CHANGE ONLY THIS LINE before each build: BUILD_A, BUILD_B1, BUILD_B2, BUILD_B3 or BUILD_B4 ===== */
#define BUILD BUILD_A

#define BUILD_A   0   /* no model: only picks an input row (baseline for dP_vs_A) */
#define BUILD_B1  1   /* OLS float32 (85 numbers)                                 */
#define BUILD_B2  2   /* OLS manual int8 (Step 4d)                                */
#define BUILD_B3  3   /* MLP-16 float32 (84 -> 16 ReLU -> 1, seed 0)              */
#define BUILD_B4  4   /* MLP-16 int8, same network, weights from the Step 4d TFLite int8 file */

/* ===== and THIS line: 1 = the board computes the 84 features itself (ewma.c), 0 = ready-made rows ===== */
#define WITH_EWMA 1
/* WITH_EWMA 1: one call = one new 2 Hz sample -> ewma_step() -> model. This is the real deployment cost.
 *              BUILD_A + WITH_EWMA 1 times the features alone, so  t(model) = t(B) - t(A).
 * WITH_EWMA 0: one call = model on a ready-made golden row (the builds as before, model cost only). */

#define N_GOLDEN_ROWS 64                 /* must equal N_GOLDEN in model_data.h (checked in models.c) */

extern volatile float sink;              /* Step 14: results go here so -O2 cannot delete the work */

const char *build_name(void);
float run_inference(uint32_t row);       /* one prediction, in degC. WITH_EWMA 0: golden row 'row';
                                            WITH_EWMA 1: raw sample 'row' of the test sequence through ewma_step() */
int32_t selftest_max_err_mdegC(void);    /* model only: all golden rows, max |C - Python| in milli-degC */
void selftest_ewma(int32_t *max_dz_micro, int32_t *max_dy_mdegC, uint32_t *n_points);  /* features: see ewma.h */

#endif /* MODELS_H */
