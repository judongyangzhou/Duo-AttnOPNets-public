import joblib
from configs import config
import os
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from utils.metrics import error_metrics
from math import sqrt
# import pytz
# import datetime
import xarray as xr

def spt(data, period=None,time='time'):
    '''
    sort, select period and transpose
    '''
    # sort by time, lon and lat
    data = data.sortby(time).sortby('latitude').sortby('longitude')
    # select period
    if period is not None:
        data = data.sel({time:period})
    # transpose by time, lat, lon
    data = data.transpose(time,'latitude','longitude')
    return data

def load_emis_data(config, data_path, filename, period=None, dtype='np',):
    # open nc data
    emis_data = xr.open_dataset(os.path.join(data_path, filename))
    # sort, select period and transpose
    emis_data = spt(emis_data, period)
    if dtype == 'np':
        emis_data = np.stack([emis_data[var].values for var in config.LIST_EMIS_VAR], axis=1)
        # filter nan
        emis_data = np.where(emis_data>0, emis_data, 0)
    return emis_data

def load_meteo_data(config, data_path, filename, period=None, dtype='np'):
    # open nc data
    meteo_data = xr.open_dataset(os.path.join(data_path, filename))
    # sort, select period and transpose
    meteo_data = spt(meteo_data, period)
    if dtype == 'np':
        meteo_data = np.stack([meteo_data[var].values for var in config.LIST_METEO_VAR], axis=1)
    return meteo_data

def load_cc_data(config, data_path, filename, period=None, dtype='np', log10=True):
    # open nc data
    cc_data = xr.open_dataset(os.path.join(data_path, filename))
    # sort, select period and transpose
    cc_data = spt(cc_data, period)
    if dtype == 'np':
        cc_data = cc_data[config.LIST_CC_VAR[0]].values
    if log10 is True:
        cc_data = np.log10(cc_data)
    return cc_data

def load_satellite_data(config, data_path, filename, period=None, dtype='np', log10=True, lat_mask=True):
    # open nc data
    sat_data = xr.open_dataset(os.path.join(data_path, filename))
    # sort, select period and transpose
    sat_data = spt(sat_data, period)
    if dtype == 'np':
        sat_data = sat_data[config.LIST_SAT_VAR[0]].values
        if lat_mask:
            T,H,W = sat_data.shape
            sat_data[:,:34,:] = np.full((T,34,W), np.nan)
            sat_data[:,-34:,:] = np.full((T,34,W), np.nan)
    if log10:
        sat_data = np.log10(sat_data)
    # if lat_mask:
    #     T,H,W = sat_data.shape
    #     sat_data[:,:34,:] = np.full((T,34,W), np.nan)
    #     sat_data[:,-34:,:] = np.full((T,34,W), np.nan)
    return sat_data

# def load_init_cc_data(config, data_path, filename, period=None, dtype='np'):
#     # open nc data
#     cc_data = xr.open_dataset(os.path.join(data_path, filename))
#     # select forecast_period and model level
#     cc_data = cc_data.isel(forecast_period=0,model_level=0,)
#     # wrap180
#     cc_data = wrap180(cc_data)
#     # sort and transpose
#     cc_data = spt(cc_data,period=period,time='forecast_reference_time')# t,H,W
#     # resample
#     cc_data = resampling(cc_data[config.LIST_CC_VAR[0]], config.TARGET_RESOLUTION, config.TARGET_SHAPE, target_crs = "EPSG:4326", resampler=Resampling.bilinear)
#     if dtype == 'np':
#         cc_data = cc_data[config.LIST_CC_VAR[0]].values
#         cc_data = cc_data.reshape(cc_data.shape[0]*cc_data.shape[1], *cc_data.shape[2:])
#     return cc_data

# def load_data(config, data_path, filenames, period=None):
#     # emission
#     emis_data = load_emis_data(config, data_path, filenames[0], period)

#     # meteorology
#     meteo = load_meteo_data(config, data_path, filenames[1], period)

#     # concentration
#     concentration = load_cc_data(config, data_path, filenames[2], period)
    
#     return emis_data, meteo, concentration


def save_scaler(scaler, path, name):
    joblib.dump(scaler, os.path.join(path, name,))

def load_scalers(path, emis=True, meteo=True, cc=True, ):
    scaler_emission, scaler_meteo, scaler_concentration = None, None, None
    if emis:
        scaler_emission = joblib.load(os.path.join(path, 'emission.save'))
    if meteo:
        scaler_meteo = joblib.load(os.path.join(path, 'meteorology.save'))
    if cc:
        scaler_concentration = joblib.load(os.path.join(path, 'concentration.save'))
    return scaler_emission, scaler_meteo, scaler_concentration

def compute_scalers(logger, config, emis=True, meteo=True, cc=True, save=True, period=None):

    scaler_emission, scaler_meteo, scaler_concentration = None, None, None

    # emission
    if emis:
        emis_data = load_emis_data(config, config.EMISSION_DATA_PATH, config.FILENAMES[0]+'.nc', period)
        # fit scaler
        scaler_emission = MinMaxScaler() # initialize scaler
        scaler_emission.fit(emis_data.reshape(-1,1))
        logger.info('Computation for Scaler for emission is done')
        if save:
            save_scaler(scaler_emission, config.SCALER_PATH, 'emission.save')
    # meteo
    if meteo:
        meteo_data = load_meteo_data(config, config.REANA_DATA_PATH, config.FILENAMES[1]+'.nc', period)
        # fit scaler
        scaler_meteo = MinMaxScaler()
        T, C, H, W = meteo_data.shape
        scaler_meteo.fit(meteo_data.transpose(0, 3, 2, 1).reshape(-1,C))
        logger.info('Computation for Scaler for meteorology is done')
        if save:
            save_scaler(scaler_meteo, config.SCALER_PATH, 'meteorology.save')
    # CH4
    if cc:
        cc_data = load_cc_data(config, config.REANA_DATA_PATH, config.FILENAMES[2]+'.nc', period)
        # fit scaler
        scaler_concentration = MinMaxScaler(feature_range=(0,3))
        scaler_concentration.fit(cc_data.reshape(-1,1))
        logger.info('Computation for Scaler for CO concentration is done')
        if save:
            save_scaler(scaler_concentration, config.SCALER_PATH, 'concentration.save')
    
    return scaler_emission, scaler_meteo, scaler_concentration

def get_scalers(logger, load=True, emis=True, meteo=True, cc=True, save=False, period=None):
    if load:
        logger.info(f'Loading scalers from {config.SCALER_PATH}')
        return load_scalers(config.SCALER_PATH,emis=emis, meteo=meteo, cc=cc,)
    else:
        logger.info(f'Computing scalers using data from {config.REANA_DATA_PATH}')
        return compute_scalers(logger, config, emis=emis, meteo=meteo, cc=cc, save=save,period=period)
    
# def compute_mask(cc_data, percentile):
#     # averaged CH4 concentration
#     ave_concentration = cc_data.mean(axis=0)
#     # compute threshold
#     threshold = np.percentile(a = ave_concentration.reshape(-1), q=percentile)
#     logger.info(f'threshold of concentration data at percentile {percentile} is {threshold}')
#     # compute mask
#     mask = ave_concentration > threshold # True if > threshold
#     return mask

def load_inv_obs_error_covariance(config,):
    # inverse matrix of observation error covariance
    R = np.load(config.COV_MATRIX_PATH + 'inv_obs_err_cov.npy')
    return R

def load_inv_background_err_covariance(config,):
    # background covariance
    B = np.load(config.COV_MATRIX_PATH + 'inv_background_err_cov.npy')
    return B

def compute_confidence_interval(values, z=1.96):
    mean = np.mean(values,axis=1)
    stdev = np.std(values,axis=1, ddof=1) # divisor=N-1
    confidence_interval = z * stdev / sqrt(values.shape[1])

    return mean, confidence_interval

def compute_cifs_12utc_metrics(config,save=True):
    nc_path = '../results/metrics/C-IFS/12utc_global.nc'

    if os.path.exists(nc_path):
        print(f"netCDF file found: {nc_path}. Reading the file...")
        cifs_12_metrics = xr.open_dataset(nc_path)
    else:
        print(f"netCDF file not found: {nc_path}. Generating table for comparing Data Assimilation Peformance..")
        # read reanalysis data
        reanalysis = load_cc_data(config, 
                                '../' + config.REANA_DATA_PATH, 
                                    filename=config.FILENAMES[2]+'.nc', 
                                        period=slice('2018-01-01', '2019-01-06'), 
                                        dtype='nc',
                                        log10=False)['co']
        
        # read cifs data
        cifs_12 = xr.open_dataarray('../' + config.FCST_DATA_PATH + 'concentration/12utc/resampled_cifs.nc')

        forecast_period_coor = cifs_12['forecast_period'].data
        forecast_reference_time_coor = cifs_12['forecast_reference_time'].data[:-1]

        cifs_12_metrics = np.empty((len(forecast_period_coor), len(forecast_reference_time_coor), len(config.METRICS)))
        for idx_t, timedelta in enumerate(forecast_period_coor):
            reanalysis_tmp = reanalysis.sel(time=timedelta+forecast_reference_time_coor).data
            cifs_12_tmp = cifs_12.isel(forecast_period=idx_t).data
            for idx_d, datetime in enumerate(forecast_reference_time_coor):
                cifs_12_metrics[idx_t, idx_d,:] = error_metrics(reanalysis_tmp[idx_d,:,:], cifs_12_tmp[idx_d,:,:],metrics=config.METRICS)

                # # time point for the forecast
                # fcst_tp = datetime + timedelta
                # cifs_12_metrics[idx_t, idx_d, :] = error_metrics(reanalysis.sel(time=fcst_tp).data, 
                #                                                 cifs_12.isel(forecast_period=idx_t).isel(forecast_reference_time=idx_d).data, metrics=config.METRICS)
        cifs_12_metrics =  xr.Dataset(
            data_vars=dict(
                rmse=(["forecast_period", "forecast_reference_time"], cifs_12_metrics[:,:,0]),
                cc=(["forecast_period", "forecast_reference_time"], cifs_12_metrics[:,:,1]),
            ),
            coords=dict(
                forecast_period=("forecast_period", forecast_period_coor),
                forecast_reference_time=("forecast_reference_time", forecast_reference_time_coor),
            ),
            attrs=dict(description=f"Metrics by C-IFS initiliazed at 12 UTC forecasts"),
        )
        if save:
            cifs_12_metrics.to_netcdf(nc_path)
    return cifs_12_metrics