from configs import config
from model.buildmodel import BuildModel, load_checkpoint_model
from forecast.forecast import Forecast
import numpy as np
from evaluation.evaluation import Evaluate

def forecast_experiment(logger, scalers, compute_metrics=True):
    # run Forecast by Duo-AttnForeNet
    logger.info("Forecasting start")
    model = BuildModel(config,logger)

    # load forecast model
    forward_model = load_checkpoint_model(model.model,config.TRAINED_MODEL_PATH)
    logger.info("Forecasting Model Duo-AttnForeNet is loaded")

    # create forecaster
    forecaster = Forecast(config=config, forward_model=forward_model, scalers=scalers, logger=logger)
    # predict for all dates in the test period
    date_list = np.arange(config.TEST_PERIOD.start,config.TEST_PERIOD.stop,dtype='datetime64[D]')
    for date in date_list:
        forecaster.run(str(date))
    logger.info("Forecasting by Duo-AttnForeNet is done")

    if compute_metrics:
        # compute metrics for Duo-AttnForeNet
        logger.info("Computing Metrics for Forecast by Duo-AttnForeNet")
        evaluater = Evaluate(config)
        for region in config.region_dict.keys():
            evaluater.run(fcst_type='Duo-AttnForeNet',forecast_reference_time=date_list,region=region)
            logger.info(f"Metrics for Forecast by Duo-AttnForeNet on {region} is done")

def compute_cifs_metrics(logger):
    # predict for all dates in the test period
    date_list = np.arange(config.TEST_PERIOD.start,config.TEST_PERIOD.stop,dtype='datetime64[D]')
    evaluater = Evaluate(config)
    # compute the metrics for C-IFS as reference
    logger.info("Computing Metrics for Forecast by C-IFS")
    evaluater.run(fcst_type='C-IFS',forecast_reference_time=date_list,region='global')
    logger.info("Metrics for Forecast by C-IFS on global scale is done")

