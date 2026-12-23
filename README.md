# Accuracy–efficiency trade-offs of quantised ML models for real-time PMSM temperature estimation on microcontrollers

Code for an MSc dissertation . Permanent-magnet temperature of a PMSM is estimated from
EWMA features of 7 measured signals with OLS, MLP and CNN models (following Kirchgässner, Wallscheid &
Böcker, IEEE Trans. Energy Conversion 36(3), 2021), and the deployed models are run on an
STM32 NUCLEO-F446RE (Cortex-M4F, 180 MHz) in float32 and int8 while an STM32F407 + INA219 board
measures the power.

## Repository layout

```
.
├── data/                 dataset goes here (not committed, see data/README.md)
├── Python/
│   ├── features.py       EWMA / EWMS feature engineering ('rest' initialisation)
│   ├── span_search.py    exhaustive span search for OLS (grouped 5-fold CV)
│   ├── span_bayes.py     Bayesian check of the span search
│   ├── mlp_train.py      MLP training jobs
│   ├── cnn_train.py      CNN / MLP-64 training jobs
│   ├── cnn_select.py     CV-based model selection
│   ├── run_step4*.sh     drivers that run the training jobs in parallel
│   ├── step1_data.py ... step4d_dropout_int8.py   analysis pipeline, run in order
│   └── hw/
│       ├── export_c_model.py   model weights + golden rows -> model_data.h
│       ├── export_c_ewma.py    EWMA constants + self-test data -> ewma_data.h
│       ├── logger.py           records the INA219 CSV stream from the meter board
│       └── analyze_power.py    power / energy per build
└── firmware/             STM32CubeIDE projects (NUCLEO-F446RE device under test, F407 meter)
```

## Running

```
pip install -r requirements.txt
cd Python
python step1_data.py
python step2_features.py
python step3_ols.py
python mlp_train.py 0 1 2 3 4 5 6 7 8 9      # Step 4 training (long)
python step4_mlp.py
python step4b_spans.py
./run_step4c.sh && python step4c_cnn.py      # long: several hours on a laptop CPU
./run_step4d.sh && python step4d_dropout_int8.py
cd ..
python Python/hw/export_c_model.py
python Python/hw/export_c_ewma.py
```

Data split: validation = profile 58, test = profiles 65 and 72, training = the other 66 profiles.
The test profiles were not used for any model or span decision.

## Firmware builds (NUCLEO-F446RE)

`models.h` selects one build: `BUILD_A` (no model), `BUILD_B1` (OLS float32), `BUILD_B2` (OLS int8),
`BUILD_B3` (MLP-16 float32), `BUILD_B4` (MLP-16 int8); `WITH_EWMA 1` computes the 84 features on the
board from raw samples. At start-up the firmware compares its outputs with Python on golden rows,
then times 101 inferences with the DWT cycle counter (median) and runs the model in a loop while the
sync pin is high for the power measurement.
