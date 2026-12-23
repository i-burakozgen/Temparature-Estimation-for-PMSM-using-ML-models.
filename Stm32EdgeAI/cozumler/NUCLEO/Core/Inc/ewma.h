/* ewma.h - on-board feature pipeline (decision N1): 7 raw signals in, 84 z-scored features out.
 * Same features as Python/features.py with spans 330/1920/8700 and the 'rest' initialisation. */
#ifndef EWMA_H
#define EWMA_H

#include <stdint.h>

#define EWMA_N_RAW      7    /* ambient, coolant, u_d, u_q, motor_speed, i_d, i_q (checked in ewma.c) */
#define EWMA_N_FEATURES 84   /* checked against model_data.h in ewma.c */

extern float ewma_z[EWMA_N_FEATURES];   /* the latest 84 features. Global, so -O2 must really compute all 84 */

void ewma_reset(void);                         /* start of a new drive: forget the history */
void ewma_step(const float raw[EWMA_N_RAW]);   /* one new 2 Hz sample -> updates ewma_z */
const float *ewma_seq_sample(uint32_t t);      /* raw sample t of the stored test sequence (t wraps) */

/* Runs the stored 30-minute test sequence from reset and compares with Python at 64 points.
 * max_dz_micro: max |z_C - z_Python| over all 84 features, in millionths.
 * max_dy_mdegC: max |model(z_C) - model(z_Python)| in milli-degC (0 if model is NULL).
 * Then resets again, so the next ewma_step() starts a fresh drive. */
void ewma_selftest(float (*model)(const float *z), int32_t *max_dz_micro,
                   int32_t *max_dy_mdegC, uint32_t *n_points);

#endif /* EWMA_H */
