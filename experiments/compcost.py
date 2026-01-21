from model.buildmodel import BuildModel, load_checkpoint_model
from forecast.forecast import Forecast
from configs import config
import os
import time
import numpy as np
import pandas as pd
from assimilation.variationalDA import DataAssimilation
from utils.metrics import error_metrics

def computational_cost_forecast_experiment(logger, scalers,):
    # run Data Assimilation
    logger.info("Computational Cost Experiment for Duo-AttnForeNet starts")
    model = BuildModel(config,logger)

    # load forecast model
    forward_model = load_checkpoint_model(model.model,config.TRAINED_MODEL_PATH)
    logger.info("Forecasting Model Duo-AttnForeNet is loaded")

    # create forecaster
    forecaster = Forecast(config=config, forward_model=forward_model, scalers=scalers, logger=logger)
    
    # date range
    date_list = np.arange(config.TEST_PERIOD.start,config.TEST_PERIOD.stop,dtype='datetime64[D]')

    # warm up gpu
    logger.info("Warm up GPU")
    date = '2018-04-05' # ramdom select a date just for warm up
    forecaster.set_date(date)
    forecaster.load_data()
    forecaster._predict(forecaster.dataset)
    
    # create a list to save all time use
    time_use = []
    for date in date_list:
        forecaster.set_date(str(date))
        forecaster.load_data()
        timestart = time.time()
        forecaster._predict(forecaster.dataset)
        timeend = time.time()
        time_use.append(timeend - timestart)
        logger.info(f"Five days prediction for {date} takes {format(timeend - timestart, ".2f")} seconds")
        
    logger.info("Computational Cost Experiment for Duo-AttnForeNet is done")
    averaged_time = np.mean(time_use)
    logger.info(f'average time: {format(averaged_time, ".2f")} seconds')
    # save the time use
    save_path = os.path.join(config.COMPUTATIONAL_COST_PATH, 'Duo-AttnForeNet')
    os.makedirs(save_path, exist_ok=True)
    np.savez(os.path.join(save_path, 'time_use.npz'), time_use=np.array(time_use))
    logger.info(f"Saved computational cost data for Duo-AttnForeNet to {save_path}")


def compute_accuracy_analysis(prediction, reanaysis, idx=4):
    # scale back by 10**
    reanaysis = 10**reanaysis
    prediction = 10**prediction
    # compute metrics
    rmse, r = error_metrics(prediction[idx,:,:], reanaysis[idx,:,:], metrics=config.METRICS)
    return rmse, r


def computational_cost_assimilation_experiment(logger, scalers, max_iter, lst_tlr, lst_lr, assi_type, optim='Adam'):
    # run Data Assimilation
    logger.info("Computational Cost Experiment for Duo-AttnVarNet starts")
    model = BuildModel(config,logger)

    # load forecast model
    forward_model = load_checkpoint_model(model.model,config.TRAINED_MODEL_PATH)
    logger.info("Forecasting Model Duo-AttnForeNet is loaded")

    # create data assimilation
    assimilation = DataAssimilation(config, forward_model, scalers, logger=logger, assi_type=assi_type)
    
    # date range
    # date_list = np.arange(config.TEST_PERIOD.start,config.TEST_PERIOD.stop,dtype='datetime64[D]')
    date_list = np.arange('2018-02-01','2018-04-01',dtype='datetime64[D]')

    # warm up gpu
    logger.info("Warm up GPU")
    date = '2018-04-05' # ramdom select a date just for warm up
    assimilation.set_date(date)
    assimilation.load_data()
    assimilation.forecaster._predict(assimilation.dataset)
    
    # create a dictionary to save all time use, metrics
    res = {"Time Use(s)": [], "Number of Iterations":[], "date":[], "lr":[], "tolerance":[], 
           "RMSE": [], "R": []}
    for date in date_list:
        assimilation.set_date(str(date))
        assimilation.load_data()
        for lr in lst_lr:
            for tlr in lst_tlr:
                state_var, meteo, sat = assimilation.slice_da_data()
                # run data assimilation
                list_state, list_obj, num_iter, t_use = assimilation.data_assimilation(state_var, meteo, sat, max_iter=max_iter,tolerance=tlr,lr=lr, optim=optim)
                # compute forecast after data assimilation
                prediction_after_da = assimilation.forecaster._predict(assimilation.dataset, list_state[-1][0,:,:,:])
                prediction_after_da = assimilation.forecaster._rescale(prediction_after_da)
                # compute metrics
                rmse, r = compute_accuracy_analysis(prediction_after_da, assimilation.dataset.reanalysis)

                logger.info(f"Data Assimilation for {date} with assi_type={assi_type}, tolerance={tlr}, lr={lr} takes {format(t_use, '.2f')} seconds, {num_iter} iterations, RMSE={rmse}, R={r}")

                # append the results
                res["Time Use(s)"].append(t_use)
                res["Number of Iterations"].append(num_iter)
                res["date"].append(date)
                res["lr"].append(lr)
                res["tolerance"].append(tlr)
                res['RMSE'].append(rmse)
                res['R'].append(r)


        logger.info(f"Data Assimilation for {date} with {assi_type} assimilation is done")
    
    # save the time use
    save_path = os.path.join(config.COMPUTATIONAL_COST_PATH, 'Duo-AttnVarNet',optim)
    os.makedirs(save_path, exist_ok=True)
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(save_path, 'computational_cost.csv'), index=False)
    logger.info(f"Saved computational cost data for Duo-AttnVarNet to {save_path}")