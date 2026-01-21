from assimilation.variationalDA import DataAssimilation
from configs import config
from model.buildmodel import BuildModel, load_checkpoint_model
import os
import numpy as np
import torch
from evaluation.evaluation import Evaluate

class OperationalForecasting(DataAssimilation):

    def __init__(self, config, forward_model, scalers, logger, assi_type):
        super(OperationalForecasting, self).__init__(config, forward_model, scalers, logger, assi_type)

    def set_date_list(self, date_list):
        self.date_list = date_list

    def run(self, max_iter=10000, tolerance=0, lr=5e-3, save_prediction=True,):
        # get the initial state
        self.set_date(str(self.date_list[0]))
        self.load_data()
        state_var, _, _ = self.slice_da_data()

        for date in self.date_list:
            self.set_date(str(date))
            self.load_data()
            _, meteo, sat = self.slice_da_data()
            list_state, list_obj, n, t_use = self.data_assimilation(state_var, meteo, sat, max_iter=max_iter,tolerance=tolerance,lr=lr)
            prediction_after_da = self.forecaster._predict(self.dataset, list_state[-1][0,:,:,:])
            state_var = torch.tensor(prediction_after_da[8:9,:,:], dtype=torch.float32).unsqueeze(0)
            if save_prediction:
                prediction_after_da_scaled = self.forecaster._rescale(prediction_after_da)
                prediction_after_da_scaled = self.forecaster._exp10(prediction_after_da_scaled)
                path = os.path.join(self.config.OPT_FCST_PATH, 'Duo-AttnOPNets', 
                                    self.assi_type,
                                'lr_'+ str(lr),
                                'max_iter_'+str(max_iter),
                                  'tlr_' + str(tolerance))
                self.forecaster._save_netcdf(self.date, prediction_after_da_scaled, path=path)


def operational_forecasting_experiment(logger, scalers, assi_type, compute_metrics=True):
    # run Data Assimilation
    logger.info("Operational Forecasting start")
    model = BuildModel(config,logger)

    # load forecast model
    forward_model = load_checkpoint_model(model.model,config.TRAINED_MODEL_PATH)
    logger.info("Forecasting Model Duo-AttnForeNet is loaded")

    # create operational forecaster
    opr_forecaster = OperationalForecasting(config, forward_model, scalers, logger, assi_type=assi_type)

    # set period for running operational forecasting
    date_list = np.arange(config.TEST_PERIOD.start,config.TEST_PERIOD.stop,dtype='datetime64[D]')
    opr_forecaster.set_date_list(date_list)

    # run operational forecasting
    opr_forecaster.run(max_iter=config.MAX_ITERATION, tolerance=config.TOLERANCE,
                        lr=config.DA_LEARNING_RATE, save_prediction=True, save_objective=True)

    if compute_metrics:
        # compute the metrics for Duo-AttnOPNets
        evaluater = Evaluate(config)
        logger.info(f"Computing Metrics for Duo-AttnOPNets with {assi_type} assimilation")
        evaluater.run(fcst_type='Duo-AttnOPNets',forecast_reference_time=date_list,region='global',assi_type=assi_type)
        logger.info(f"Metrics for Duo-AttnOPNets with {assi_type} assimilation on global scale is done")
