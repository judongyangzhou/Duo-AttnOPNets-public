import torch
import os
from model.buildmodel import BuildModel
from configs import config
from logs.log import setup_logger
from datasets.dataloader import load_train_data
# from utils.forecast import Forecast
from utils.utils import get_scalers
from utils.resample import data_proprocessing


if __name__ == "__main__":

    # set up logger
    main_logger = setup_logger('main_logger', 'main.log')
    train_logger = setup_logger('train_logger', 'training.log')
    forecast_logger = setup_logger('forecast_logger', 'forecast.log')
    dataassim_logger = setup_logger('dataassim_logger', 'dataassim.log')
    opt_fcst_logger = setup_logger('opt_fcst_logger', 'opt_fcst.log')
    computational_cost_logger = setup_logger('computational_cost_logger', 'computational_cost.log')

    # log system information
    main_logger.info("n_cpu: {}".format(os.cpu_count()))
    main_logger.info("CUDA available: {}".format(torch.cuda.is_available()))
    main_logger.info("n_gpu: {}".format(torch.cuda.device_count()))

    # resample and unify all raw data from different sources
    if config.PREPROCESSING:
        main_logger.info("Resampling raw donwload data")
        data_proprocessing()
    
    # set ramdom seed
    config.set_seed(config.RANDOM_SEED)
    torch.set_default_dtype(torch.float32)

    # get scalers -- scaler_emission, scaler_meteo, scaler_concentration
    scalers = get_scalers(main_logger, load=True, emis=True, meteo=True, cc=True, save=True, period=config.TRAIN_PERIOD)

    model = BuildModel(config,train_logger)
    if config.TRAIN:
        train_logger.info("Training model start")
        trainloader, valloader = load_train_data(config, scalers, train_logger)
        model.train(trainloader, valloader)
        train_logger.info("Training is done")

    # run Duo-AttnForeNet model for 5 days forecasting from 2018-01-01 to 2018-12-31
    if config.FORECAST:
        from experiments.forecast import forecast_experiment, compute_cifs_metrics
        # run forecast experiment by Duo-AttnForeNet
        forecast_experiment(forecast_logger, scalers, compute_metrics=True)
        # comptute metrics for C-IFS as reference
        compute_cifs_metrics(forecast_logger)
        

    if config.ASSIMILATION:
        from experiments.dataassimilation import data_assimilation_experiment
        # # experiment 1:
        # # run half-day assimilation from UTC+9 -> UTC+21 to match with C-IFS
        data_assimilation_experiment(dataassim_logger, scalers, 'half_day', compute_metrics=True)

        # # experiment 2:
        # # run whole-day assimilation from UTC+0 -> UTC+21 to test the effectiveness of the model
        data_assimilation_experiment(dataassim_logger, scalers, 'day', compute_metrics=True)


    if config.OPFORECAST:
        from experiments.operational_forecast import operational_forecasting_experiment
        # run operational forecasting with different assimilation types
        operational_forecasting_experiment(opt_fcst_logger, scalers, assi_type='day', compute_metrics=True)

    if config.COMPUTATIONAL_COST:
        from experiments.compcost import computational_cost_forecast_experiment, computational_cost_assimilation_experiment
        # run computational cost experiment
        computational_cost_forecast_experiment(computational_cost_logger, scalers)
        
        computational_cost_assimilation_experiment(computational_cost_logger, scalers, max_iter=config.MAX_ITERATION, 
                                                   lst_tlr=[1000, 100, 10, 1], 
                                                   lst_lr=[1e-3, 2.5e-3, 5e-3, 6.5e-3], 
                                                   assi_type='day')
        
        # additional experiments for computational cost under SGD optimizer
        if config.COMPUTATIONAL_COST_SGD:
            computational_cost_assimilation_experiment(computational_cost_logger, scalers, max_iter=config.MAX_ITERATION,
                                                            lst_tlr=[1000, 100, 10, 1], 
                                                            lst_lr=[1.5e-7], 
                                                            assi_type='day', optim='SGD')
