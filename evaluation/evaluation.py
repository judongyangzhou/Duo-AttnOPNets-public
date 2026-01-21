import numpy as np
from utils.utils import load_cc_data
import xarray as xr
from utils.metrics import error_metrics
from tqdm import tqdm
from datetime import timedelta
import os

class Evaluate():

    def __init__(self, config):
        self.config = config
        self.reference = self._load_full_reference()
        self.num_days = np.timedelta64(5,'D')
        self.timesteps = 41

    def _load_full_reference(self,):
        '''
        load reanalysis data as the reference in as xarray.dataset
        '''
        reference = load_cc_data(self.config, 
                                 self.config.REANA_DATA_PATH, 
                                 filename=self.config.FILENAMES[2]+'.nc', 
                                 period=None, 
                                 dtype='nc',
                                 log10=False)
        return reference
    
    def _set_datetime_date(self, date):
        '''
        return datetime
        '''
        if type(date) is str:
            date = np.datetime64(date)
        self.date = date

    def _set_region(self, region):
        self.region = region

    def _get_cifs_fcst(self,):
        da = xr.open_dataset(self.config.FCST_INIT_CONCEN_DATA_PATH + np.datetime_as_string(self.date, unit='D') + '.nc')
        return da['co']
    
    def _get_fcstnet_res(self,):
        da_fcst = xr.open_dataarray(self.config.FCST_RES_PATH + 'Duo-AttnForeNet' +'/'+ str(self.date) + '.nc')
        return da_fcst

    def _get_varnet_res(self, assi_type):
        path = os.path.join(self.config.DA_RES_PATH, "Duo-AttnVarNet", 
                                assi_type,
                                'lr_'+ str(self.config.DA_LEARNING_RATE),
                                'max_iter_'+ str(self.config.MAX_ITERATION),
                                 'tlr_' + str(self.config.TOLERANCE))
        # da_fcst = xr.open_dataarray(self.config.DA_RES_PATH + self.config.MODEL +'/'+ str(self.date) + '.nc')
        da_fcst = xr.open_dataarray(f'{path}/{str(self.date)}.nc')

        return da_fcst
    
    def _get_opnets_fcst(self,assi_type):
        path = os.path.join(self.config.OPT_FCST_PATH, "Duo-AttnOPNets", 
                                assi_type,
                                'lr_'+ str(self.config.DA_LEARNING_RATE),
                                'max_iter_'+ str(self.config.MAX_ITERATION),
                                 'tlr_' + str(self.config.TOLERANCE))
        
        da_fcst = xr.open_dataarray(f'{path}/{str(self.date)}.nc')

        return da_fcst
    
    def _get_reference(self,):
        da_ref = self.reference['co'].sel(time=slice(self.date, 
                                                      self.date + self.num_days))
        return da_ref

    def compute_metrics(self, date, fcst_type, assi_type):
        # set date
        self._set_datetime_date(date)
        # find fcst
        if fcst_type == 'C-IFS':
            da_fcst = self._get_cifs_fcst()
        elif fcst_type == 'Duo-AttnForeNet':
            da_fcst = self._get_fcstnet_res()
        elif fcst_type == 'Duo-AttnVarNet':
            da_fcst = self._get_varnet_res(assi_type)
        elif fcst_type == 'Duo-AttnOPNets':
            da_fcst = self._get_opnets_fcst(assi_type)
        else:
            raise ValueError("fcst_type must be in ['C-IFS', 'Duo-AttnForeNet', 'Duo-AttnVarNet', 'Duo-AttnOPNets']")
        # find reference
        da_ref = self._get_reference()

        # 1. slice latitude and longitude
        if self.region == 'n.pac':
            slice_lon_1 = slice(self.config.region_dict[self.region]['lon'][0], 180)
            slice_lon_2 = slice(-179.25, self.config.region_dict[self.region]['lon'][1])
            slice_lat = slice(self.config.region_dict[self.region]['lat'][0], self.config.region_dict[self.region]['lat'][1])
            da_fcst = xr.concat([da_fcst.sel(longitude =slice_lon_1), da_fcst.sel(longitude =slice_lon_2)],
                                 dim='longitude').sel(latitude=slice_lat)
            da_ref = xr.concat([da_ref.sel(longitude =slice_lon_1), da_ref.sel(longitude =slice_lon_2)],
                                 dim='longitude').sel(latitude=slice_lat)
        else:
            slice_lat = slice(self.config.region_dict[self.region]['lat'][0], self.config.region_dict[self.region]['lat'][1])
            slice_lon = slice(self.config.region_dict[self.region]['lon'][0], self.config.region_dict[self.region]['lon'][1])
            da_fcst = da_fcst.sel(latitude=slice_lat).sel(longitude=slice_lon)
            da_ref = da_ref.sel(latitude=slice_lat).sel(longitude=slice_lon)

        # compute metrics
        metrics = []
        for t in range(self.timesteps):
            metrics.append(error_metrics(da_fcst.data[t,:,:],
                                         da_ref.data[t,:,:], 
                                         metrics=self.config.METRICS))

        return np.array(metrics) # shape = (self.timesteps, metrics)
    
    def run(self, fcst_type, forecast_reference_time, region='global', save=True, assi_type=None):
        # set region
        self._set_region(region)
        # set coordinates
        forecast_period = np.array([timedelta(hours=3*i) for i in range(self.timesteps)])
    
        # compute metrics
        metrics = np.empty(shape=(len(forecast_period), len(forecast_reference_time), len(self.config.METRICS)))
        for idx, date in enumerate(tqdm(forecast_reference_time)):
            metrics[:,idx,:] = self.compute_metrics(date, fcst_type, assi_type)
        # create coresponding datasets to store metrics
        ds_metrics =  xr.Dataset(
            data_vars=dict(
                rmse=(["forecast_period", "forecast_reference_time"], metrics[:,:,0]),
                cc=(["forecast_period", "forecast_reference_time"], metrics[:,:,1]),
            ),
            coords=dict(
                forecast_period=("forecast_period", forecast_period),
                forecast_reference_time=("forecast_reference_time", forecast_reference_time),
            ),
            attrs=dict(description=f"Metrics by {fcst_type} forecasts"),
        )
        # save results
        if save:
            if fcst_type == 'Duo-AttnVarNet':
                output_path = os.path.join(self.config.METRICS_PATH, fcst_type, assi_type,
                                'lr_'+ str(self.config.DA_LEARNING_RATE),
                                'max_iter_'+ str(self.config.MAX_ITERATION),
                                 'tlr_' + str(self.config.TOLERANCE))
            else:
                output_path = os.path.join(self.config.METRICS_PATH,fcst_type)
                print('Saving netcdf at path', output_path)
            os.makedirs(output_path, exist_ok=True)
            ds_metrics.to_netcdf(output_path + f'/{self.region}.nc')
        
        return ds_metrics
    

