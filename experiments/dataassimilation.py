from model.buildmodel import BuildModel, load_checkpoint_model
from configs import config
import numpy as np
from evaluation.evaluation import Evaluate
from assimilation.variationalDA import DataAssimilation

def data_assimilation_experiment(logger, scalers, assi_type, compute_metrics=True):
    # run Data Assimilation
    logger.info("Data Assimilation start")
    model = BuildModel(config,logger)

    # load forecast model
    forward_model = load_checkpoint_model(model.model,config.TRAINED_MODEL_PATH)
    logger.info("Forecasting Model Duo-AttnForeNet is loaded")
    # date range
    date_list = np.arange(config.TEST_PERIOD.start,config.TEST_PERIOD.stop,dtype='datetime64[D]')

    # run assimilation with different time window: half-day or whole-day
    if assi_type == 'half_day':
        logger.info(f"Run Experiment 1: {assi_type} assimilation from UTC+9 -> UTC+21")
    elif assi_type == 'day':
        logger.info(f"Run Experiment 2: {assi_type} assimilation from UTC+0 -> UTC+21")
    # create data assimilation
    assimilation = DataAssimilation(config, forward_model, scalers, logger=logger, assi_type=assi_type)
    for date in date_list:
        assimilation.run(str(date),max_iter=config.MAX_ITERATION,tolerance=config.TOLERANCE,
                            lr=config.DA_LEARNING_RATE,)
    logger.info(f"Data Assimilation Experiment with {assi_type} is done")

    # compute the metrics for Duo-AttnVarNet
    if compute_metrics:
        # date range
        date_list = np.arange(config.TEST_PERIOD.start,config.TEST_PERIOD.stop,dtype='datetime64[D]')
        # compute the metrics for Duo-AttnVarNet
        evaluater = Evaluate(config)
        logger.info(f"Computing Metrics for Duo-AttnVarNet with {assi_type} assimilation")
        for region in config.region_dict.keys():
            evaluater.run(fcst_type='Duo-AttnVarNet',forecast_reference_time=date_list,region=region,assi_type=assi_type)
            logger.info(f"Metrics for Duo-AttnVarNet with {assi_type} assimilation on {region} scale is done")
