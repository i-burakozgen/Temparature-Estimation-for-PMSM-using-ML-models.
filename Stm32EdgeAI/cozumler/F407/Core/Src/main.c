/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : Main program body
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <stdio.h>
#include "ina219.h"          /* Step 1: address, registers and prototypes now live here */
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
I2C_HandleTypeDef hi2c1;

UART_HandleTypeDef huart1;

/* USER CODE BEGIN PV */
static uint32_t i2c_errors = 0;   /* Step 9: consecutive I2C errors */
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART1_UART_Init(void);
static void MX_I2C1_Init(void);
/* USER CODE BEGIN PFP */
static void i2c_scan(void);
static void sync_in_init(void);
void send_csv_line(uint32_t t_ms, uint8_t phase, uint32_t bus_mV, int32_t shunt_uV,
                   int32_t current_uA, uint32_t power_uW);
uint8_t read_phase(void);
void ina219_recover(void);
static void i2c_failed(void);
static void measure_once(void);
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
/* printf -> USART1 -> CP2102 -> Mac (your code, unchanged) */
int _write(int fd, char *ptr, int len) {
  if (fd == 1 || fd == 2) {
    HAL_UART_Transmit(&huart1, (uint8_t *)ptr, len, HAL_MAX_DELAY);
    return len;
  }
  return -1;
}

/* Step 0: scan all 7-bit addresses and count the devices that answer */
static void i2c_scan(void)
{
  uint32_t count = 0;                                   /* TODO 1: a counter that starts at 0 */
  printf("# I2C scan:");
  for (uint8_t a = 1; a < 128; a++) {
    if (HAL_I2C_IsDeviceReady(&hi2c1, a << 1, 2, 10) == HAL_OK) {
      printf(" 0x%02X", a);
      count++;                                          /* TODO 2 */
    }
  }
  printf("  (%lu devices)\r\n", count);                /* TODO 3: uint32_t -> %lu */
}

/* Step 8: one CSV row, exactly 6 numbers. uint32_t -> %lu, int32_t -> %ld */
void send_csv_line(uint32_t t_ms, uint8_t phase, uint32_t bus_mV, int32_t shunt_uV,
                   int32_t current_uA, uint32_t power_uW)
{
  printf("%lu,%u,%lu,%ld,%ld,%lu\r\n", t_ms, (unsigned)phase, bus_mV, shunt_uV, current_uA, power_uW);
}

/* Step 10: sync pin (NUCLEO D7 = PA8 -> F407 PB0). PB0 is set up here in code (input, pull-down),
 * so no CubeMX change is needed. If you later label PB0 SYNC_IN in CubeMX, its names are used. */
#ifndef SYNC_IN_Pin
#define SYNC_IN_Pin       GPIO_PIN_0
#define SYNC_IN_GPIO_Port GPIOB
#endif

static void sync_in_init(void)
{
  GPIO_InitTypeDef g = {0};                             /* GPIOB clock is already on (MX_GPIO_Init) */
  g.Pin = SYNC_IN_Pin;
  g.Mode = GPIO_MODE_INPUT;
  g.Pull = GPIO_PULLDOWN;                               /* no wire -> reads 0, not random */
  HAL_GPIO_Init(SYNC_IN_GPIO_Port, &g);
}

uint8_t read_phase(void)
{
  return (HAL_GPIO_ReadPin(SYNC_IN_GPIO_Port, SYNC_IN_Pin) == GPIO_PIN_SET) ? 1 : 0;
}
/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_USART1_UART_Init();
  MX_I2C1_Init();
  /* USER CODE BEGIN 2 */
  sync_in_init();
  printf("\r\n# F407 INA219 meter, CSV: t_ms,phase,bus_mV,shunt_uV,current_uA,power_uW\r\n");
  i2c_scan();                                           /* Step 8, TODO 1: one scan at start-up */
  if (ina219_configure() == HAL_OK) {
    printf("# Config = 0x%04X, Cal = %u, Current_LSB = %d uA\r\n",
           (unsigned)INA219_CONFIG_VALUE, (unsigned)INA219_CAL_VALUE, INA219_CURRENT_LSB_uA);
  } else {
    printf("# ina219_configure FAILED - check the wiring\r\n");
  }
  uint32_t last_blink = 0;
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    measure_once();                                     /* Steps 8-10 */
    if (HAL_GetTick() - last_blink >= 500) {            /* heartbeat: LED1 blinks once per second */
      last_blink = HAL_GetTick();
      HAL_GPIO_TogglePin(LED1_GPIO_Port, LED1_Pin);
    }
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLM = 8;
  RCC_OscInitStruct.PLL.PLLN = 336;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV2;
  RCC_OscInitStruct.PLL.PLLQ = 7;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV4;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV2;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_5) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief I2C1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_I2C1_Init(void)
{

  /* USER CODE BEGIN I2C1_Init 0 */

  /* USER CODE END I2C1_Init 0 */

  /* USER CODE BEGIN I2C1_Init 1 */

  /* USER CODE END I2C1_Init 1 */
  hi2c1.Instance = I2C1;
  hi2c1.Init.ClockSpeed = 100000;
  hi2c1.Init.DutyCycle = I2C_DUTYCYCLE_2;
  hi2c1.Init.OwnAddress1 = 0;
  hi2c1.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
  hi2c1.Init.DualAddressMode = I2C_DUALADDRESS_DISABLE;
  hi2c1.Init.OwnAddress2 = 0;
  hi2c1.Init.GeneralCallMode = I2C_GENERALCALL_DISABLE;
  hi2c1.Init.NoStretchMode = I2C_NOSTRETCH_DISABLE;
  if (HAL_I2C_Init(&hi2c1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN I2C1_Init 2 */

  /* USER CODE END I2C1_Init 2 */

}

/**
  * @brief USART1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART1_UART_Init(void)
{

  /* USER CODE BEGIN USART1_Init 0 */

  /* USER CODE END USART1_Init 0 */

  /* USER CODE BEGIN USART1_Init 1 */

  /* USER CODE END USART1_Init 1 */
  huart1.Instance = USART1;
  huart1.Init.BaudRate = 115200;
  huart1.Init.WordLength = UART_WORDLENGTH_8B;
  huart1.Init.StopBits = UART_STOPBITS_1;
  huart1.Init.Parity = UART_PARITY_NONE;
  huart1.Init.Mode = UART_MODE_TX_RX;
  huart1.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart1.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART1_Init 2 */

  /* USER CODE END USART1_Init 2 */

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(LED1_GPIO_Port, LED1_Pin, GPIO_PIN_SET);

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(LED2_GPIO_Port, LED2_Pin, GPIO_PIN_RESET);

  /*Configure GPIO pins : LED1_Pin LED2_Pin */
  GPIO_InitStruct.Pin = LED1_Pin|LED2_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_OD;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);

  /* USER CODE BEGIN MX_GPIO_Init_2 */

  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */
/* Step 8: read one new measurement and send it as a CSV row */
static void measure_once(void)
{
  uint32_t bus_mV, power_uW;
  int32_t shunt_uV, current_uA;
  uint8_t cnvr, ovf;

  if (ina219_read_bus_mV(&bus_mV, &cnvr, &ovf) != HAL_OK) { i2c_failed(); return; }
  if (!cnvr) return;                                    /* TODO 2: nothing new yet */

  if (ina219_read_shunt_uV(&shunt_uV) != HAL_OK)     { i2c_failed(); return; }   /* TODO 3 */
  if (ina219_read_current_uA(&current_uA) != HAL_OK) { i2c_failed(); return; }
  if (ina219_read_power_uW(&power_uW) != HAL_OK)     { i2c_failed(); return; }   /* clears CNVR */
  i2c_errors = 0;                                       /* Step 9: a good read resets the counter */

  if (ovf) {                                            /* overflow: this sample is not valid */
    printf("# OVF\r\n");
    return;
  }
  send_csv_line(HAL_GetTick(), read_phase(), bus_mV, shunt_uV, current_uA, power_uW);   /* TODO 4 + 5 */
}

/* Step 9: after 3 errors in a row, restart the I2C block and the sensor */
static void i2c_failed(void)
{
  if (++i2c_errors >= 3) {
    ina219_recover();
    i2c_errors = 0;
  }
  HAL_Delay(5);
}

/* Step 9: lives in main.c because MX_I2C1_Init() is static (only visible inside main.c) */
void ina219_recover(void)
{
  HAL_I2C_DeInit(&hi2c1);                               /* TODO 1: I2C block off */
  MX_I2C1_Init();                                       /* TODO 2: on again with the CubeMX settings */
  HAL_StatusTypeDef st = ina219_configure();            /* TODO 3: the sensor may have reset */
  printf("# I2C recovered, configure %s\r\n", st == HAL_OK ? "OK" : "FAILED");   /* TODO 4 */
}
/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}
#ifdef USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
