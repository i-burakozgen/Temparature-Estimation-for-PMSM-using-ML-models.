

#ifndef INA219_H
#define INA219_H
#include "stm32f4xx_hal.h"

#define INA219_ADDR   (0x40 << 1)

#define INA219_REG_CONFIG 0x00
#define INA219_REG_SHUNT 0x01
#define INA219_REG_BUS 0x02
#define INA219_REG_POWER 0x03
#define INA219_REG_CURRENT 0x04
#define INA219_REG_CALIBRATION 0x05

#define CFG_BRING_SHIFT 13
#define CFG_PG_SHIFT 11
#define CFG_BADC_SHIFT 7
#define CFG_SADC_SHIFT 3
#define CFG_MODE_SHIFT 0

#define INA219_BRING  0b0u
#define INA219_PG    0b00u
#define INA219_BADC  0b1101u
#define INA219_SADC  0b1101u
#define INA219_MODE  0b111u

#define INA219_CONFIG_VALUE ((INA219_BRING << CFG_BRING_SHIFT) | (INA219_PG << CFG_PG_SHIFT) | \
                             (INA219_BADC << CFG_BADC_SHIFT) | (INA219_SADC << CFG_SADC_SHIFT) | \
                             (INA219_MODE << CFG_MODE_SHIFT))
#define INA219_CURRENT_LSB_uA  10
#define INA219_POWER_LSB_uW    (20 * INA219_CURRENT_LSB_uA)
#define INA219_CAL_VALUE       40960u

extern I2C_HandleTypeDef hi2c1;

HAL_StatusTypeDef ina219_read(uint8_t reg, uint16_t *val);
HAL_StatusTypeDef ina219_write(uint8_t reg, uint16_t val);
HAL_StatusTypeDef ina219_configure(void);
HAL_StatusTypeDef ina219_read_shunt_uV(int32_t *uV);
HAL_StatusTypeDef ina219_read_bus_mV(uint32_t *mV, uint8_t *cnvr, uint8_t *ovf);
HAL_StatusTypeDef ina219_read_current_uA(int32_t *uA);
HAL_StatusTypeDef ina219_read_power_uW(uint32_t *uW);

#endif /* INA219_H */




