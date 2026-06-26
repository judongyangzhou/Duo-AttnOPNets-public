# Duo-AttnOPNets

This repository provides the core implementation of **Duo-AttnOPNets** used in the Journal of Advances in Modeling Earth Systems manuscript:

> "Duo-AttnOPNets: Advancing Global Operational Forecasting for Atmospheric Carbon Monoxide with AI-empowered 4D-Var"  (https://doi.org/10.1029/2025MS005319)

The code is intended to support transparency and reproducibility of the methods presented in the paper.

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Experiments](#experiments)
- [License](#license)

## Features

- **Forecasting**: Predict atmospheric variables for up to 5 days using the Duo-AttnForeNet model.
- **Data Assimilation**: Improve forecast accuracy with variational data assimilation using Duo-AttnVarNet.
- **Operational Forecasting**: Perform operational forecasting with different assimilation types.
- **Metrics Evaluation**: Evaluate forecast performance using metrics like RMSE and correlation coefficient.
- **Computational Cost Analysis**: Measure the computational cost of forecasting and data assimilation.

## Project Structure
```
├── configs # Configuration
│   └── config.py
├── data
│   ├── covariance # Error covariance matrices
│   ├── downloads # API request for downloading data
│   ├── emission # Resampled emission datasets
│   ├── forecast # Resampled C-IFS forecasts
│   ├── reanalysis # EAC4 reanalysis
│   ├── satellite # Resampled satellite datasets
│   └── scaler # Min-Max scalers for better training
├── datasets # Data loading and preprocessing
│   └── dataloader.py 
├── model # DL model structure and training strategy
│   ├── checkpoints 
│   ├── buildmodel.py
│   └── DuoAttnForeNet.py
├── forecast # Forecasting logic for Duo-AttnForeNet
│   └── forecast.py
├── assimilation # Data assimilation logic for Duo-AttnVarNet
│   └── variationalDA.py
├── evaluation # Evaluation scripts
│   └── evaluation.py
├── experiments # Experiment scripts 
│   ├── compcost.py
│   ├── dataassimilation.py
│   ├── forecast.py
│   └── operational_forecast.py
├── figures
├── logs # Logging setup and log files
├── notebook # files for plotting Figures
├── results # file to store all experiment results
├── utils # Utility functions
└── main.py # Entry point for the project
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-repo/Duo-AttnOPNets.git
2. Install dependencies:
    ```bash
    pip install -r requirements.txt
3. Ensure you have the required data files in the data/ directory.

## Usage
To train the Duo-AttnForeNet model:
>python [main.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/main.py) --train

To run forecasting experiments:
>python [main.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/main.py) --forecast

To perform data assimilation experiments:
>python [main.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/main.py) --assimilation

To perform operational forecasting experiment:
>python [main.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/main.py) --op-forecast

To analyze computational costs:
>python [main.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/main.py) --computational-cost

## Configuration
All configurations are managed in [configs/config.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/configs/config.py). Key parameters include:

`TRAIN_PERIOD` and `TEST_PERIOD`: Define the training and testing periods.

`METRICS`: Metrics used for evaluation (e.g., RMSE, correlation coefficient).

`LEARNING_RATE`, `BATCH_SIZE`: Training hyperparameters.

`DA_LR`: Data Assimilation parameters.
## Experiments
### Forecasting
The forecasting experiments are implemented in 
[experiments/forecast.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/experiments/forecast.py). The Duo-AttnForeNet model is used to predict atmospheric variables for up to 5 days.

### Data Assimilation
Data assimilation experiments are implemented in [experiments/dataassimilation.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/experiments/dataassimilation.py). The Duo-AttnVarNet model is used to improve forecast accuracy by integrating satellite observations to adjust the current state.

### Operational Forecasting
The operational forecasting are implemented in 
[experiments/operational_forecast.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/experiments/operational_forecast.py). The Duo-AttnOPNets model is used to iteratively run Duo-AttnForeNet and Duo-AttnVarNets once a day and produce the 5-day forecasts initialized at 0:00UTC each day for the test period.

### Computational Cost
Computational cost experiments are implemented in [experiments/compcost.py](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/experiments/compcost.py). These experiments measure the time and resources required for forecasting and data assimilation.

## License
This project is licensed under the MIT License. See the [LICENSE](https://github.com/judongyangzhou/Duo-AttnOPNets/blob/main/LICENSE) file for details.
