/*
 * ina_219.c
 *
 *  Created on: 21.12.2026
 *      Author: burakozgen
 */

#include "ina219.h"
#include "stm32f4xx_hal.h"


HAL_StatusTypeDef ina219_read(uint8_t reg, uint16_t *val){
	uint8_t buf[2];
	HAL_StatusTypeDef st = HAL_I2C_Mem_Read(&hi2c1, INA219_ADDR, reg,
	                                          I2C_MEMADD_SIZE_8BIT, buf, 2, 100);
	if (st == HAL_OK) {
	    *val = ((uint16_t)buf[0] << 8) | buf[1];
	  }
	  return st;



}
HAL_StatusTypeDef ina219_write(uint8_t reg, uint16_t val){
	uint8_t buf[2];
	buf[0] = (uint8_t)(val >> 8);
	buf[1] = (uint8_t)(val & 0xFF);
	return HAL_I2C_Mem_Write(&hi2c1, INA219_ADDR, reg, I2C_MEMADD_SIZE_8BIT, buf, 2, 100);


}

HAL_StatusTypeDef ina219_configure(void){
	uint16_t back = 0;
	HAL_StatusTypeDef st;
	st = ina219_write(INA219_REG_CONFIG, INA219_CONFIG_VALUE);
	if (st != HAL_OK){
		return st;
	}
	st =ina219_read(INA219_REG_CONFIG, &back);
	if (st != HAL_OK){
		return st;
	}
	if (back != INA219_CONFIG_VALUE){
		return HAL_ERROR;
	}
	st = ina219_write(INA219_REG_CALIBRATION, INA219_CAL_VALUE);
	if (st != HAL_OK){
		return st;
	}
	st = ina219_read(INA219_REG_CALIBRATION, &back);
	if (st != HAL_OK){
		return st;
	}
	if (back != INA219_REG_CALIBRATION){
		return HAL_ERROR;
	}     /* bit 0 (FS0) always reads 0 */
	return HAL_OK;




}
HAL_StatusTypeDef ina219_read_shunt_uV(int32_t *uV)
{
    uint16_t raw;
    HAL_StatusTypeDef st = ina219_read(INA219_REG_SHUNT, &raw);
    if (st != HAL_OK) return st;
    *uV = (int32_t)(int16_t)raw * 10;   /* (int16_t): 0xFF8E -> -114 -> -1140 uV */
    return HAL_OK;
}

HAL_StatusTypeDef ina219_read_bus_mV(uint32_t *mV, uint8_t *cnvr, uint8_t *ovf)
{
    uint16_t raw;
    HAL_StatusTypeDef st = ina219_read(INA219_REG_BUS, &raw);
    if (st != HAL_OK) return st;
    *mV   = (uint32_t)(raw >> 3) * 4;   /* 0x19CA >> 3 = 825 -> 3300 mV */
    *cnvr = (raw >> 1) & 1u;
    *ovf  = raw & 1u;
    return HAL_OK;
}

