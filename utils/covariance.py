import xarray as xr
from configs import config
from utils.utils import load_cc_data, load_satellite_data
import numpy as np
from logs.log import setup_logger

# set up logger
covariance_logger = setup_logger('covariance_logger', 'covariance.log')

reanalysis = load_cc_data(config, config.REANA_DATA_PATH, config.FILENAMES[2]+'.nc', period=config.TRAIN_PERIOD,dtype='nc')
satellite = load_satellite_data(config, config.SATELLITE_DATA_PATH, config.FILENAMES[3]+'.nc', period=config.TRAIN_PERIOD,dtype='nc')

# R = xr.cov(satellite[config.LIST_SAT_VAR[0]], reanalysis[config.LIST_CC_VAR[0]],dim='time')
R = xr.cov(satellite[config.LIST_SAT_VAR[0]]-reanalysis[config.LIST_CC_VAR[0]], 
           satellite[config.LIST_SAT_VAR[0]]-reanalysis[config.LIST_CC_VAR[0]],dim='time')

# # min_max scaler
from utils.utils import get_scalers
# get scalers
scalers = get_scalers(logger=covariance_logger,load=True, emis=True, meteo=True, cc=True, save=False, period=config.TRAIN_PERIOD)
# # min_max scal
R = R / (scalers[2].data_range_**2)

# save netcdf
R.to_netcdf(config.COV_MATRIX_PATH + 'obs_err_cov_after_minmax_two_satellite.nc')

# R-1: theinverse matrix of R
r_max = np.nanmax(R)
R = np.nan_to_num(R,nan=r_max)
R = np.where(R<0,r_max,R)
R = 1/R
np.save(config.COV_MATRIX_PATH + 'inv_obs_err_cov.npy',R)