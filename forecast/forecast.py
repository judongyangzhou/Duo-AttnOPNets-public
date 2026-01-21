import xarray as xr
import numpy as np
from utils.utils import load_cc_data
from utils.metrics import error_metrics
from tqdm import tqdm
from configs import config
import torch
from datasets.dataloader import load_assimilation_data
from datetime import datetime, timedelta
import os
from torch.cuda.amp import autocast
import time


class Forecast:
    def __init__(self, config, forward_model, scalers, logger) -> None:
        self.config = config
        self.forward_model = forward_model.to(config.DEVICE)
        self.scalers = scalers
        self.fcst_days = 5
        self.logger = logger
    
    def set_date(self, date):
        self.date = date

    def load_data(self):
        assmilationloader = load_assimilation_data(self.config, self.scalers, date= self.date, logger=self.logger)
        self.dataset = assmilationloader.dataset
        for state_var, meteo, sat in assmilationloader:
            break
        self.state_var, self.meteo, self.sat  = state_var, meteo, sat
    
    def _predict(self, dataset, init_state=None,):
        self.forward_model.eval()
        # data shape
        T,C,H,W = dataset[0][1].shape
        # Initialize np.array to document prediction result
        predictions = np.zeros((self.fcst_days*T + 1, H, W))
        
        if init_state is None:
            predictions[0,:,:] = dataset[0][0][0,:,:]
            input_state = torch.tensor(dataset[0][0]).to(config.DEVICE)
        else:
            predictions[0,:,:] = init_state[0,:,:]
            input_state = torch.tensor(init_state).to(config.DEVICE)
        
        for i in range(self.fcst_days):
            _, meteo, _ = dataset[i]
            meteo = torch.tensor(meteo).to(config.DEVICE)#T,C,H,W

            with torch.no_grad():
                with autocast():
                    pred = self.forward_model(input_state.unsqueeze(0), meteo.unsqueeze(0)).squeeze() # T, H, W
                predictions[i*T+1:(i+1)*T+1,:,:] = pred.float().cpu().numpy()
                input_state = pred[-1:,:,:]
        return predictions
    
    def _rescale(self, prediction):
        if len(prediction.shape) != 3: # self.fcst_days * T +1, H, W
            raise ValueError("Input array should have 3 dimensions.")
        # scaler = self.dataset.scalers['concen']
        pred_shape = prediction.shape
        prediction = self.scalers[-1].inverse_transform(prediction.reshape(-1, 1))
        prediction = prediction.reshape(pred_shape)
        return prediction
    
    def _exp10(self, prediction):
        prediction = 10**prediction
        return prediction
    
    def _save_netcdf(self, date, prediction, path=None):
        # time coordinates
        time_coor = [(datetime.strptime(date, "%Y-%m-%d") + timedelta(hours = 3*i)).isoformat() for i in range(prediction.shape[0])]
        # latitud and longitude coordiante
        lat_size, lon_size = self.config.TARGET_SHAPE
        lon_coor = np.linspace(-179.25,180,lon_size)
        lat_coor = np.linspace(-90,90,lat_size)
        # save prediction result in netcdf form
        prediction_nc = xr.DataArray(
            prediction,
            coords=[time_coor, lat_coor, lon_coor],
            dims=["time", "latitude", "longitude"],
            name='co',
            attrs={
                "units": "kg CO / kg Air",
                "long_name": f"5 days predicted carbon monoxide concentrations based on model Duo-AttnForeNet",
            },
        )
        if path is None:
            output_path = os.path.join(self.config.FCST_RES_PATH, 'Duo-AttnForeNet')
        else:
            output_path = path
        self.logger.info(f'Saving netcdf at path {output_path} for {date}')
        os.makedirs(output_path, exist_ok=True)
        output_path = os.path.join(output_path, f"{date}.nc")
        prediction_nc.to_netcdf(output_path)
        
    def run(self, date, save=True):
        # load datasets
        self.set_date(date)
        self.load_data()
        
        time_start = time.time()
        # make prediction by forward model
        prediction = self._predict(self.dataset)
        time_end = time.time()
        self.logger.info(f"Five days prediction for {date} takes {format(time_end - time_start, ".2f")} seconds")
        # rescale predition
        prediction = self._rescale(prediction)
        # take 10^x
        prediction = self._exp10(prediction)
        if save:
            # save to netcdf
            self._save_netcdf(date, prediction)

