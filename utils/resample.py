from rasterio.warp import Resampling
import numpy as np
import xarray as xr
from configs import config
from tqdm import tqdm
from utils.utils import spt
import pandas as pd

def resampling(
    data_array,
    target_resolution,
    new_shape=None,
    target_crs="EPSG:4326",
    resampler=Resampling.cubic,
):
    """
    data_array: DataArray for downsampling or upsampling
    target_resolution: float for target resolution
    target_crs: common codes are "EPSG:4326" and "EPSG:3857"
    resampler: Available warp resampling algorithms, including nearest, bilinear, cubic,
                cubic_spline, lanczos, average, mode, gauss, max, min, med, sum, etc.
                see https://rasterio.readthedocs.io/en/stable/api/rasterio.enums.html#rasterio.enums.Resampling
    """

    # Assign a CRS to the DataArray
    data_array = data_array.rio.write_crs(target_crs)

    # Calculate the new shape
    if new_shape is None:
        scale_factor = (
            data_array.rio.resolution()[0] / target_resolution,
            data_array.rio.resolution()[1] / target_resolution,
        )
        new_shape = (
            int(data_array.shape[1] * scale_factor[0]),
            int(data_array.shape[2] * scale_factor[1]),
        )

    # Reproject the DataArray
    reprojected_data_array = data_array.rio.reproject(
        data_array.rio.crs,
        shape=new_shape,
        resampling=resampler,
    )

    reprojected_data_array = reprojected_data_array.rename(
        {"x": "longitude", "y": "latitude"}
    )
    for coord in set(reprojected_data_array.coords) - set(
        ["longitude", "latitude", "time"]
    ):
        reprojected_data_array = reprojected_data_array.drop_vars(coord)

    return reprojected_data_array


def yearly_resample(
    data_array,
    target_resolution,
    new_shape=None,
    target_crs="EPSG:4326",
    resampler=Resampling.cubic,
):
    years = np.unique(data_array.valid_time.dt.year.values)
    time_coor = data_array.valid_time
    resampled_datasets = []
    for year in years:
        yearly_data = data_array.sel(valid_time=str(year))
        resampled_yearly_data = resampling(
            yearly_data,
            target_resolution,
            new_shape,
            target_crs,
            resampler,
        )
        resampled_datasets.append(resampled_yearly_data)
        print(f'Resampling Done for year {year}.')
    resampled_datasets = xr.concat(resampled_datasets, dim="valid_time")
    resampled_datasets = xr.Dataset({data_array.name: resampled_datasets})
    for coord in set(resampled_datasets.coords) - set(
        ["longitude", "latitude", "valid_time"]
    ):
        resampled_datasets = resampled_datasets.drop_vars(coord)
    resampled_datasets['valid_time'] = time_coor
    return resampled_datasets


def wrap360(ds, lon='longitude'):
    """
    wrap longitude coordinates to 0..360

    Parameters
    ----------
    ds : Dataset
        object with longitude coordinates
    lon : string
        name of the longitude ('lon', 'longitude', ...)

    Returns
    -------
    wrapped : Dataset
        Another dataset array wrapped around.
    """

    # wrap -180..179 to 0..359    
    ds = ds.assign_coords(**{lon: np.mod(ds[lon], 360)})

    # sort the data
    return ds.reindex({ lon : np.sort(ds[lon])})

def wrap180(ds, lon='longitude'):
    """
    wrap longitude coordinates to -180..180

    Parameters
    ----------
    ds : Dataset
        object with longitude coordinates
    lon : string
        name of the longitude ('lon', 'longitude', ...)

    Returns
    -------
    wrapped : Dataset
        Another dataset array wrapped around.
    """
    # wrap 0..359 to -180..179    
    ds = ds.assign_coords(**{lon: np.where(ds[lon] > 180, ds[lon]-360, ds[lon])})

    # sort the data
    return ds.reindex({ lon : np.sort(ds[lon])})

def resample_fcst_meteo(config, path):
    # read data
    ds = xr.open_dataset(path)
    # change longitude from 0..359 to -180..179
    ds = wrap180(ds)
    # sort latitude
    ds = ds.sortby('latitude').sortby('longitude')

    for date in tqdm(ds['forecast_reference_time']):
        ds_tmp = ds.sel(forecast_reference_time = date)
        # create dictionaries of variables and coordinates
        data_vars = dict()
        # coords = dict()
        for vars in ds.data_vars:
            da = resampling(ds_tmp[vars], config.TARGET_RESOLUTION, config.TARGET_SHAPE, target_crs = "EPSG:4326", resampler=Resampling.bilinear)
            data_vars[vars] = (["time","latitude","longitude"], da.data)
        
        # create dictionaries of variables and coordinates
        lat_size, lon_size = config.TARGET_SHAPE
        lon_coor = np.linspace(-179.25 , 180, lon_size)
        lat_coor = np.linspace(-90,90, lat_size)
        # if "longitude" not in coords.keys:
        coords = dict(longitude = ("longitude", lon_coor),
                        latitude = ("latitude", lat_coor),
                        time = ("time", da['forecast_period'].data)
                        )
        
        resampled_ds = xr.Dataset(data_vars=data_vars, coords=coords)
        
        # save path
        save_path = config.FCST_METEO_DATA_PATH + np.datetime_as_string(date.values, unit='D') + '.nc'
        resampled_ds.to_netcdf(save_path)

def resample_fcst_co(config,path):
    # read data
    ds = xr.open_dataset(path)
    # change longitude from 0..359 to -180..179
    ds = wrap180(ds)
    # sort latitude
    ds = ds.sortby('latitude').sortby('longitude')

    for date in tqdm(ds['forecast_reference_time']):
        ds_tmp = ds.sel(forecast_reference_time = date, model_level=60)
        # create dictionaries of variables and coordinates
        data_vars = dict()
        # coords = dict()
        for vars in ds.data_vars:
            da = resampling(ds_tmp[vars], config.TARGET_RESOLUTION, config.TARGET_SHAPE, target_crs = "EPSG:4326", resampler=Resampling.bilinear)
            data_vars[vars] = (["time","latitude","longitude"], da.data)
        
        # create dictionaries of variables and coordinates
        lat_size, lon_size = config.TARGET_SHAPE
        lon_coor = np.linspace(-179.25 , 180, lon_size)
        lat_coor = np.linspace(-90,90, lat_size)
        coords = dict(longitude = ("longitude", lon_coor),
                        latitude = ("latitude", lat_coor),
                        time = ("time", da['forecast_period'].data)
                        )
        # create a new dataset with the resampled data
        resampled_ds = xr.Dataset(data_vars=data_vars, coords=coords)
        
        # save path
        save_path = config.FCST_INIT_CONCEN_DATA_PATH + np.datetime_as_string(date.values, unit='D') + '.nc'
        resampled_ds.to_netcdf(save_path)

def resample_forecast_co_in_one_file(path, save=True):
    ifs_12_raw = xr.open_mfdataset(path + '*.nc')

    forecast_period_coor = ifs_12_raw['forecast_period']
    forecast_reference_time_coor = ifs_12_raw['forecast_reference_time']

    resampled_data = np.empty((len(ifs_12_raw['forecast_period']),len(ifs_12_raw['forecast_reference_time']),config.TARGET_SHAPE[0],config.TARGET_SHAPE[1]),)

    for idx in tqdm(range(len(ifs_12_raw['forecast_period']))):
        # ------process data-----
        ifs_12 = ifs_12_raw.isel(forecast_period=idx).sel(model_level=60)
        # change longitude from 0~360 to -180~180
        ifs_12 = wrap180(ifs_12)
        # rename
        ifs_12 = ifs_12.rename({'forecast_reference_time':'time'})
        # resampling
        ifs_12 = resampling(ifs_12['co'], config.TARGET_RESOLUTION, config.TARGET_SHAPE, target_crs = "EPSG:4326", resampler=Resampling.bilinear)
        # sort by
        ifs_12 = ifs_12.sortby('time').sortby('latitude').sortby('longitude')
        # ds = unify_coordinate(config.TARGET_SHAPE, ds, 'longitude','latitude')
        ifs_12 = ifs_12.transpose('time', 'latitude' ,'longitude',)
        # store results
        resampled_data[idx,:,:,:] = ifs_12.data

    # re assigon coord
    lat_size, lon_size = config.TARGET_SHAPE
    lon_coor = np.linspace(-179.25 , 180, lon_size)
    lat_coor = np.linspace(-90,90, lat_size)

    resampled_ifs_12 = xr.DataArray(
        resampled_data,
        coords=[forecast_period_coor, forecast_reference_time_coor , lat_coor, lon_coor],
        dims=["forecast_period", "forecast_reference_time" , "latitude", "longitude"],
        name='co',
        attrs={
            "units": "kg CO / kg Air",
            "long_name": f"5 days predicted carbon monoxide concentrations based on model C-IFS",
        },
    )
    if save:
        resampled_ifs_12.to_netcdf(config.FCST_DATA_PATH + 'concentration/12utc/resampled_cifs.nc')


def resample_ant_emission(path):
    # Read Anthropogenic Emission
    ant_emission = xr.open_dataset(path)
    # rename variable
    ant_emission = ant_emission.rename({'sum':'ant'})
    # Select data in target period
    ant_emission = ant_emission['ant'].sel( time = config.TARGET_PERIOD)

    print(f'Total Anthropogenic emission from {config.TARGET_PERIOD.start} to {config.TARGET_PERIOD.stop} before resampling is' , ant_emission.values.sum())
    # resampling to target resolution
    ant_emission = resampling(ant_emission, config.TARGET_RESOLUTION, config.TARGET_SHAPE, target_crs = "EPSG:4326", resampler=Resampling.bilinear)
    print(f'Total Anthropogenic emission from {config.TARGET_PERIOD.start} to {config.TARGET_PERIOD.stop} after resampling is' ,ant_emission.values.sum()*(config.TARGET_RESOLUTION/0.1)**2)
    
    return ant_emission

def resample_fire_emission(path):
    # Fire Emission
    fire_emission = xr.open_dataset(path)
    # Select data in target period
    fire_emission = fire_emission.sel(valid_time = config.TARGET_PERIOD)
    # time_coor = fire_emission['valid_time']

    print(f'Total wildfire emission from {config.TARGET_PERIOD.start} to {config.TARGET_PERIOD.stop} before resampling is' , fire_emission['cofire'].values.sum() / 30)
    fire_emission = yearly_resample(fire_emission['cofire'], config.TARGET_RESOLUTION, config.TARGET_SHAPE, target_crs = "EPSG:4326", resampler=Resampling.bilinear)
    print(f'Total wildfire emission from {config.TARGET_PERIOD.start} to {config.TARGET_PERIOD.stop} after resampling is' , fire_emission['cofire'].values.sum()*(config.TARGET_RESOLUTION/0.1)**2 /30)

    return fire_emission

def resample_biogenic_emission(path):
    # biogenic Emission
    bio_emission = xr.open_dataset(path)# chunks={'valid_time':1})
    # Select data in target period
    bio_emission = bio_emission.sel(time = config.TARGET_PERIOD)

    print(f'Total biogenic emission from {config.TARGET_PERIOD.start} to {config.TARGET_PERIOD.stop} before resampling is' , bio_emission['emiss_bio'].values.sum())
    bio_emission = resampling(bio_emission, config.TARGET_RESOLUTION, config.TARGET_SHAPE, target_crs = "EPSG:4326", resampler=Resampling.bilinear)
    print(f'Total biogenic emission from {config.TARGET_PERIOD.start} to {config.TARGET_PERIOD.stop} after resampling is' , bio_emission['emiss_bio'].values.sum()*(config.TARGET_RESOLUTION/0.25)**2)

    return bio_emission

def resample_all_emissions(config, paths):
    # read data
    ant_emission = resample_ant_emission(paths[0])
    fire_emission = resample_fire_emission(paths[1])
    bio_emission = resample_biogenic_emission(paths[2])
    
    # change longitude from 0~360 to -180~180
    fire_emission = wrap180(fire_emission)
    # change coordinate name:
    fire_emission = fire_emission.rename({'valid_time':'time'})
    # sort index
    fire_emission = spt(fire_emission)
    ant_emission = spt(ant_emission)
    bio_emission = spt(bio_emission)

    # change the latitude and longitude coordinates
    lat_size, lon_size = config.TARGET_SHAPE
    lon_coor = np.linspace(-179.25 , 180, lon_size)
    lat_coor = np.linspace(-90,90, lat_size)
    
    ant_emission['latitude'] = lat_coor
    ant_emission['longitude'] = lon_coor
    fire_emission['latitude'] = lat_coor
    fire_emission['longitude'] = lon_coor
    bio_emission['latitude'] = lat_coor
    bio_emission['longitude'] = lon_coor

    # reindex the time coordinates for biogenic and anthro emission
    daily_time = pd.date_range(start= config.TARGET_PERIOD.start, end= config.TARGET_PERIOD.stop, freq='D')
    bio_emission = bio_emission.reindex(time=daily_time, method = 'ffill')
    ant_emission = ant_emission.reindex(time=daily_time, method = 'ffill')

    # combine to one nc file
    total_emission = xr.combine_by_coords([ant_emission.sel(time=config.TARGET_PERIOD),
                                       fire_emission.sel(time=config.TARGET_PERIOD),
                                       bio_emission.sel(time=config.TARGET_PERIOD)
                                       ],join='exact')
    
    # sum up all emissions
    total_emission[config.LIST_EMIS_VAR[0]] = total_emission['ant'] + total_emission['cofire'] + total_emission['emiss_bio']
    # transfer daily emission to 3-hourly emission
    total_emission = total_emission.resample(time='3H').pad()
    # save emission data
    save_path = config.EMISSION_DATA_PATH + config.FILENAMES[0] + '.nc'
    total_emission.to_netcdf(save_path)

def reassign_eac4_co_coords(path):
    # read data
    ds = xr.open_dataset(path)
    # change longitude from 0..359 to -180..179
    ds = wrap180(ds)
    # select model level
    ds = ds.sel(model_level=60).rename({"valid_time": "time"})
    # sort, select period and transpose
    ds = spt(ds)
    # save path
    save_path = config.REANA_DATA_PATH + config.FILENAMES[2] + '.nc'
    ds.to_netcdf(save_path)


def reassign_eac4_meteo_coords(path):
    # read data
    ds = xr.open_dataset(path)
    # change longitude from 0..359 to -180..179
    ds = wrap180(ds)
    # select model level
    ds = ds.sel(model_level=60).rename({"valid_time": "time"})
    # sort, select period and transpose
    ds = spt(ds)
    # save path
    save_path = config.REANA_DATA_PATH + config.FILENAMES[1] + '.nc'
    ds.to_netcdf(save_path)

def satellite_data_preprocessing(config, path):
    pass
    # TODO

def data_proprocessing():
    # resample meteorology data
    resample_fcst_meteo(config,path=config.RAW_FORECAST_METEO_DATA_PATH)
    # resample concentration data
    resample_fcst_co(config,path=config.RAW_FORECAST_DATA_PATH)
    # reassign EAC4 coordinates
    reassign_eac4_co_coords(config.RAW_CONCEN_DATA_PATH)
    reassign_eac4_meteo_coords(config.RAW_METEO_DATA_PATH)
    # resample emissions
    paths = [config.RAW_EMISSION_ANT_PATH, config.RAW_EMISSION_FIRE_PATH, config.RAW_EMISSION_BIO_PATH]
    resample_all_emissions(config, paths)

if __name__=='__main__':
    data_proprocessing()
