/* ina219.h - INA219 driver for the F407 meter board (Steps 1-7 of the code guide).
 * Datasheet: TI SBOS448G. Section numbers in the comments point to it. */
#ifndef INA219_H
#define INA219_H

#include "stm32f4xx_hal.h"

/* Step 1, TODO 1: A0 = A1 = GND -> 7-bit address 100 0000 = 0x40 (Table 1).
 * HAL wants the address shifted left by one (bit 0 is the read/write bit): 0x40 << 1 = 0x80. */
#define INA219_ADDR          (0x40 << 1)

/* Step 1, TODO 2: register pointer addresses (Table 2, 8.6.1) */
#define INA219_REG_CONFIG    0x00   /* R/W */
#define INA219_REG_SHUNT     0x01   /* R   */
#define INA219_REG_BUS       0x02   /* R   */
#define INA219_REG_POWER     0x03   /* R   */
#define INA219_REG_CURRENT   0x04   /* R   */
#define INA219_REG_CALIB     0x05   /* R/W */

/* Step 3: Config register fields (Figure 19, 8.6.2.1) */
#define CFG_BRNG_SHIFT  13
#define CFG_PG_SHIFT    11
#define CFG_BADC_SHIFT   7
#define CFG_SADC_SHIFT   3
#define CFG_MODE_SHIFT   0

#define INA219_BRNG  0x0u  /* 0 = 16 V range: the bus is only 3.3 V                                 */
#define INA219_PG    0x0u  /* 00 = +-40 mV (Table 4): 0.1 ohm x 400 mA = 40 mV, the MCU draws < 100 mA */
#define INA219_BADC  0xDu  /* 1101 = 32-sample average, 17.02 ms (Table 5): less noise              */
#define INA219_SADC  0xDu  /* 1101 = 32-sample average, 17.02 ms                                      */
#define INA219_MODE  0x7u  /* 111 = shunt and bus, continuous (Table 6)                              */
/* one full cycle = 17.02 + 17.02 = 34 ms -> about 29 CSV rows per second                            */

#define INA219_CONFIG_VALUE ((INA219_BRNG << CFG_BRNG_SHIFT) | (INA219_PG << CFG_PG_SHIFT) | \
                             (INA219_BADC << CFG_BADC_SHIFT) | (INA219_SADC << CFG_SADC_SHIFT) | \
                             (INA219_MODE << CFG_MODE_SHIFT))          /* = 0x06EF */

/* Step 4: calibration (8.5.1)
 *   R_shunt = 0.1 ohm (R100 marking - CHECK IT, see the 100 ohm test in the Step 5 doc)
 *   I_max   = 200 mA (MCU draws 32-72 mA, keep a margin)
 *   (2) Current_LSB_min = 0.2 A / 32768 = 6.1 uA  -> round up to 10 uA
 *   (1) Cal = trunc(0.04096 / (10e-6 A x 0.1 ohm)) = trunc(40960) = 40960 = 0xA000
 *   (3) Power_LSB = 20 x 10 uA = 200 uW
 *   If your shunt is NOT 0.1 ohm: Cal = 4096 / R_shunt(ohm) for a 10 uA LSB (e.g. 0.05 ohm -> 81920: too big!
 *   then use Current_LSB = 20 uA and Cal = 2048 / R_shunt). */
#define INA219_CURRENT_LSB_uA  10
#define INA219_POWER_LSB_uW    (20 * INA219_CURRENT_LSB_uA)
#define INA219_CAL_VALUE       40960u

/* Step 1, TODO 3: hi2c1 is DEFINED in main.c (by CubeMX); here we only DECLARE it */
extern I2C_HandleTypeDef hi2c1;

/* Step 1, TODO 4: prototypes (the "menu") */
HAL_StatusTypeDef ina219_read(uint8_t reg, uint16_t *val);
HAL_StatusTypeDef ina219_write(uint8_t reg, uint16_t val);
HAL_StatusTypeDef ina219_configure(void);
HAL_StatusTypeDef ina219_read_shunt_uV(int32_t *uV);
HAL_StatusTypeDef ina219_read_bus_mV(uint32_t *mV, uint8_t *cnvr, uint8_t *ovf);
HAL_StatusTypeDef ina219_read_current_uA(int32_t *uA);
HAL_StatusTypeDef ina219_read_power_uW(uint32_t *uW);

#endif /* INA219_H */
