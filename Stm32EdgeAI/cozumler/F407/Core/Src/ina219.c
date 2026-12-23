/* ina219.c - INA219 driver for the F407 meter board (Steps 1-7 of the code guide). */
#include "ina219.h"

/* Step 1, TODO 5: your old ina_read(), renamed. Read = Figure 16, MSB first (8.5.5.2). */
HAL_StatusTypeDef ina219_read(uint8_t reg, uint16_t *val)
{
    uint8_t buf[2];
    HAL_StatusTypeDef st = HAL_I2C_Mem_Read(&hi2c1, INA219_ADDR, reg, I2C_MEMADD_SIZE_8BIT, buf, 2, 100);
    if (st == HAL_OK) {
        *val = ((uint16_t)buf[0] << 8) | buf[1];      /* 0x39, 0x9F -> 0x399F */
    }
    return st;
}

/* Step 2: write one 16-bit register. Write = Figure 15, MSB first. */
HAL_StatusTypeDef ina219_write(uint8_t reg, uint16_t val)
{
    uint8_t buf[2];
    buf[0] = (uint8_t)(val >> 8);       /* TODO 1: high byte: 0x1234 >> 8   = 0x12 */
    buf[1] = (uint8_t)(val & 0xFF);     /* TODO 2: low byte:  0x1234 & 0xFF = 0x34 */
    return HAL_I2C_Mem_Write(&hi2c1, INA219_ADDR, reg, I2C_MEMADD_SIZE_8BIT, buf, 2, 100);  /* TODO 3 */
}

/* Steps 3 + 4: write Config and Calibration, read both back and compare. */
HAL_StatusTypeDef ina219_configure(void)
{
    uint16_t back = 0;
    HAL_StatusTypeDef st;

    st = ina219_write(INA219_REG_CONFIG, INA219_CONFIG_VALUE);
    if (st != HAL_OK) return st;
    st = ina219_read(INA219_REG_CONFIG, &back);
    if (st != HAL_OK) return st;
    if (back != INA219_CONFIG_VALUE) return HAL_ERROR;   /* the sensor did not take our value */

    st = ina219_write(INA219_REG_CALIB, INA219_CAL_VALUE);
    if (st != HAL_OK) return st;
    st = ina219_read(INA219_REG_CALIB, &back);
    if (st != HAL_OK) return st;
    if (back != INA219_CAL_VALUE) return HAL_ERROR;      /* bit 0 (FS0) always reads 0: Cal must be even */

    return HAL_OK;
}

/* Step 5: shunt voltage (01h), signed, LSB = 10 uV (8.6.3.1) */
HAL_StatusTypeDef ina219_read_shunt_uV(int32_t *uV)
{
    uint16_t raw;
    HAL_StatusTypeDef st = ina219_read(INA219_REG_SHUNT, &raw);   /* TODO 1 */
    if (st != HAL_OK) return st;
    *uV = (int32_t)(int16_t)raw * 10;   /* TODO 2: (int16_t) gives the signed view: 0xFF8E -> -114 -> -1140 uV */
    return HAL_OK;                      /* TODO 3 */
}

/* Step 6: bus voltage (02h): value in bits 15..3, LSB = 4 mV, CNVR = bit 1, OVF = bit 0 (8.6.3.2) */
HAL_StatusTypeDef ina219_read_bus_mV(uint32_t *mV, uint8_t *cnvr, uint8_t *ovf)
{
    uint16_t raw;
    HAL_StatusTypeDef st = ina219_read(INA219_REG_BUS, &raw);     /* TODO 1 */
    if (st != HAL_OK) return st;
    *mV   = (uint32_t)(raw >> 3) * 4;   /* TODO 2: 0x19CA >> 3 = 825 -> 3300 mV */
    *cnvr = (raw >> 1) & 1u;            /* TODO 3 */
    *ovf  = raw & 1u;
    return HAL_OK;
}

/* Step 7: current (04h), signed, unit = Current_LSB */
HAL_StatusTypeDef ina219_read_current_uA(int32_t *uA)
{
    uint16_t raw;
    HAL_StatusTypeDef st = ina219_read(INA219_REG_CURRENT, &raw);
    if (st != HAL_OK) return st;
    *uA = (int32_t)(int16_t)raw * INA219_CURRENT_LSB_uA;   /* 3700 x 10 uA = 37000 uA */
    return HAL_OK;
}

/* Step 7: power (03h), unsigned, unit = Power_LSB = 20 x Current_LSB. Reading it clears CNVR. */
HAL_StatusTypeDef ina219_read_power_uW(uint32_t *uW)
{
    uint16_t raw;
    HAL_StatusTypeDef st = ina219_read(INA219_REG_POWER, &raw);
    if (st != HAL_OK) return st;
    *uW = (uint32_t)raw * INA219_POWER_LSB_uW;              /* 611 x 200 uW = 122200 uW */
    return HAL_OK;
}
