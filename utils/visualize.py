import numpy as np
import pandas as pd
import dask.array as da
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LogNorm
from mpl_toolkits.basemap import Basemap
from matplotlib.patches import Rectangle
from utils.utils import load_cc_data
import os
from utils.utils import compute_confidence_interval

def load_satellite_for_snapshot(config, date):
    satellite=xr.open_dataset('../' + config.SATELLITE_DATA_PATH + 'two_satellite.nc')
    s = satellite.sel(time=date).isel(time=[3,4,5,6,7])['two_satellite'].data
    st = s[0]
    for i in range(4):
        st = np.where(np.isnan(st),s[i+1],st)
    st = xr.DataArray(data=st, 
                    dims=["latitude","longitude"],
                      coords=dict(
                            latitude=satellite.latitude,
                            longitude=satellite.longitude
                      ))
    return st

def load_data_for_snapshot(config, date, model='Duo-AttnForeNet',assi_type='half_day'):
    if type(date) is str:
        # print('here')
        # date=np.datetime_as_string(date, unit='D')
        date = np.datetime64(date)
    # load ifs prediction
    # if model == 'Duo-AttnOPNets':
    #     ifs = xr.open_dataarray('../' + config.FCST_DATA_PATH + 'concentration/12utc/resampled_cifs.nc').sel(forecast_reference_time=str(date))
    # else:
    ifs = xr.open_dataarray('../' + config.FCST_INIT_CONCEN_DATA_PATH + np.datetime_as_string(date, unit='D') + '.nc')


    # load ai prediction
    if model == 'Duo-AttnForeNet':
        path = os.path.join('../', config.FCST_RES_PATH, model)
    elif model == 'Duo-AttnVarNet':
        path = os.path.join('../',config.DA_RES_PATH,model,assi_type,
                                'lr_'+ str(config.DA_LEARNING_RATE),
                                'max_iter_'+str(config.MAX_ITERATION),
                                  'tlr_' + str(config.TOLERANCE))
    elif model == 'Duo-AttnOPNets':
        path = os.path.join('../', config.OPT_FCST_PATH, model, assi_type, 
                            'lr_'+ str(config.DA_LEARNING_RATE),
                                'max_iter_'+str(config.MAX_ITERATION),
                                  'tlr_' + str(config.TOLERANCE))
    ai = xr.open_dataarray(path + '/' + str(date) + '.nc')
    
    # ground truth
    reanalysis = load_cc_data(config, 
                            '../'+ config.REANA_DATA_PATH, 
                            filename=config.FILENAMES[2]+'.nc', 
                                 period=None, 
                                 dtype='nc',
                                 log10=False)
    gt = reanalysis['co'].sel(time=slice(date, date + np.timedelta64(5,'D')))

    return ifs, ai, gt


def draw_snapshot(dataset, ax, lut, x_label=None, y_label=None , cmap="Reds", 
                  title=None, norm=None, lon=None,lat=None, square_block=False, fontsize=16):
    if lon is not None:
        lon=lon
        lat=lat
    else:
        if ("longitude" in dataset.coords) & ("latitude" in dataset.coords):
            lon = dataset["longitude"].data
            lat = dataset["latitude"].data
        elif ("lon" in dataset.coords) and ("lat" in dataset.coords):
            lon = dataset["lon"].data
            lat = dataset["lat"].data
        else:
            raise ValueError("Missing longitude or latitude in dataset")
    # set global maps
    ax.set_global()
    # color of the map: lut: int or None, if int, colormap will be resampled to n instance, otherwise smooth
    cmap = plt.get_cmap(cmap, lut=lut)
    # draw cs
    cs = ax.pcolormesh(
        lon, lat, dataset.data, transform=ccrs.PlateCarree(), cmap=cmap, norm=norm
    )
    # draw coastlines
    ax.add_feature(cfeature.COASTLINE, linewidth = 0.2)
    # draw countries lines
    ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.2)
    # set title
    if title is not None:
        ax.set_title(title, pad=10, fontdict={'fontsize': fontsize})
    if x_label is not None:
        ax.text(0.5, -0.1, x_label, ha='center', va='center', rotation='horizontal', transform=ax.transAxes, fontsize=fontsize)
    if y_label is not None:
        ax.text(-0.08, 0.5, y_label , ha='center', va='center', rotation='vertical', transform=ax.transAxes, fontsize=fontsize)
    if square_block:
        # Example box coordinates
        lon_min, lon_max = -104, -74  # degrees East
        lat_min, lat_max = -15, 15    # degrees North
        # Add the box
        rect = Rectangle((lon_min, lat_min), 
                        lon_max - lon_min,   # width (in degrees)
                        lat_max - lat_min,   # height (in degrees)
                        linewidth=1.5, edgecolor='black', facecolor='none', ls='--',
                        transform=ccrs.PlateCarree())
        ax.add_patch(rect)
    return cs

def evaluate_forecast_performance(save=True):

    data = {'model':[], 'leadtime(hours)':[],
        'mean_rmse':[], 'ci_rmse':[], 'mean_cc':[], 'ci_cc':[]}

    list_models = ['Duo-AttnForeNet', 'C-IFS']
    # compute
    for modelname in list_models:
        if modelname == 'Duo-AttnForeNet':
            metrics = xr.open_dataset(f'../results/metrics/Duo-AttnForeNet/global.nc')
        else:
            metrics = xr.open_dataset(f'../results/metrics/C-IFS/global.nc')
        # compute mean and ci of rmse and correlation
        mean_rmse, ci_rmse = compute_confidence_interval(metrics['rmse'].data,)
        mean_cc, ci_cc = compute_confidence_interval(metrics['cc'].data,)
        # extend to column lists
        data['model'].extend([modelname]*len(mean_rmse))
        data['leadtime(hours)'].extend([i*3 for i in range(len(mean_rmse))])
        data['mean_rmse'].extend(mean_rmse.tolist())
        data['ci_rmse'].extend(ci_rmse.tolist())
        data['mean_cc'].extend(mean_cc.tolist())
        data['ci_cc'].extend(ci_cc.tolist())

    df = pd.DataFrame(data)
    if save:
        df.to_csv('../results/tables/Table_of_Forecast_Performance_in_Different_Lead_Time.csv')
    return df

def draw_forecast_line_plots(axs):
    csv_path = '../results/tables/Table_of_Forecast_Performance_in_Different_Lead_Time.csv'
    if os.path.exists(csv_path):
        print(f"CSV file found: {csv_path}. Reading the file...")
        df = pd.read_csv(csv_path,index_col=0)
    else:
        print(f"CSV file not found: {csv_path}. Generating table for comparing Forecast Peformance..")
        df = evaluate_forecast_performance(save=True)
    
    # sort leadtime to ensure ascending
    df = df.sort_values('leadtime(hours)')
    # leadtime as x-axis
    time_steps = df['leadtime(hours)'].unique()

    # ticks to space grid
    day_tickers = np.arange(time_steps.min(), time_steps.max()+1, 24)

    # draw RMSE
    # find mean and confidence interval of RMSE among all forecases by C-IFS
    mean_rmse, ci_rmse = df[df['model'] =='C-IFS']['mean_rmse'].values, df[df['model'] =='C-IFS']['ci_rmse'].values
    axs[0].plot(time_steps ,mean_rmse, marker='.', label='C-IFS', color='#066190')
    axs[0].fill_between(time_steps, (mean_rmse-ci_rmse), (mean_rmse+ci_rmse), color='#77AECD', alpha=.1)
    # find mean and confidence interval of RMSE among all forecases by Duo-AttnForeNet
    mean_rmse, ci_rmse = df[df['model'] =='Duo-AttnForeNet']['mean_rmse'].values, df[df['model'] =='Duo-AttnForeNet']['ci_rmse'].values
    axs[0].plot(time_steps ,mean_rmse, marker='.', label='Duo-AttnForeNet', color='#C42238')
    axs[0].fill_between(time_steps, (mean_rmse-ci_rmse), (mean_rmse+ci_rmse), color='#D98380', alpha=.1)
    axs[0].set_ylabel('RMSE')
    axs[0].set_ylim(5e-8,4e-7)
    axs[0].grid(True,ls = '--')

    # draw Correlation Coeffient R
    # find mean and confidence interval of Correlation Coeffient among all forecases by C-IFS
    mean_cc, ci_cc = df[df['model'] =='C-IFS']['mean_cc'].values, df[df['model'] =='C-IFS']['ci_cc'].values
    axs[1].plot(time_steps ,mean_cc,marker='.', label='C-IFS', color='#066190' )
    axs[1].fill_between(time_steps, (mean_cc-ci_cc), (mean_cc+ci_cc), color='#77AECD', alpha=.1)
    # draw ai
    mean_cc, ci_cc = df[df['model'] =='Duo-AttnForeNet']['mean_cc'].values, df[df['model'] =='Duo-AttnForeNet']['ci_cc'].values
    axs[1].plot(time_steps ,mean_cc,marker='.', color='#C42238')
    axs[1].fill_between(time_steps, (mean_cc-ci_cc), (mean_cc+ci_cc), color='#D98380', alpha=.1)

    axs[1].set_ylabel('R')
    axs[1].set_xticks(day_tickers)
    axs[1].grid(which='both',ls = '--')

    # set labels
    axs[1].set_xlabel('Lead Time (hours)')

    # set legend
    axs[0].legend()#bbox_to_anchor=(0.5, -0.4) ,loc = 'lower center', ncols=4, borderaxespad=-0.8,fontsize=13)


def draw_zoom(dataset, ax, lut, x_label=None, y_label=None , cmap="viridis", title=None, norm=None,):
    if ("longitude" in dataset.coords) & ("latitude" in dataset.coords):
        lon = dataset["longitude"].data
        lat = dataset["latitude"].data
    elif ("lon" in dataset.coords) and ("lat" in dataset.coords):
        lon = dataset["lon"].data
        lat = dataset["lat"].data
    else:
        raise ValueError("Missing longitude or latitude in dataset")
    
    lon_min, lon_max = -105, -75  # degrees East
    lat_min, lat_max = -15, 15    # degrees North
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    cmap = plt.get_cmap(cmap, lut=lut)

    # Plot the data
    cs = ax.pcolormesh(lon, lat, dataset.data, 
                        cmap=cmap, transform=ccrs.PlateCarree(),norm=norm)

    # Add coastlines and borders
    ax.coastlines(resolution='50m')
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)

    # Optional: Add gridlines
    # gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0, linestyle='--')
    # gl.top_labels = False
    # gl.right_labels = False
    xticks = range(lon_min, lon_max + 1, 10)
    yticks = range(lat_min, lat_max + 1, 10)
    ax.set_xticks(xticks, crs=ccrs.PlateCarree(),)
    ax.set_yticks(yticks, crs=ccrs.PlateCarree())
    ax.set_xticklabels(["105°W", "95°W", "85°W", "75°W" ])
    ax.set_yticklabels(["15°S", "5°S", "5°N", "15°N"])
    # Ticks styling
    ax.tick_params(labelsize=10)

    # set title
    if title is not None:
        ax.set_title(title, pad=10, fontdict={'fontsize': 14,})
    if x_label is not None:
        ax.set_xlabel(x_label, labelpad=4)
    if y_label is not None:
        ax.set_ylabel(y_label,rotation=90, labelpad=14,fontdict={'fontsize': 14,})
    return cs

def load_regional_metrics(save=True):
    csv_path = '../results/tables/Table_Effectiveness_of_Duo-AttnVarNet.csv'
    if os.path.exists(csv_path):
        print(f"CSV file found: {csv_path}. Reading the file...")
        df = pd.read_csv(csv_path,index_col=0)
    else:
        print(f"CSV file not found: {csv_path}. Generating table for evaluate the Effectiveness of Duo-AttnVarNet ..")

        #
        data = {'model':[], 'region':[], 'leadtime(hours)':[],
                'mean_rmse':[], 'ci_rmse':[], 'mean_cc':[], 'ci_cc':[]}

        list_region = ['global','e.asia','n.amer','austnz','n.atl',
                    'n.pac','europe','tropics','s.hem','n.hem']
        list_models = ['Duo-AttnForeNet', 'Duo-AttnVarNet']

        for idx, region in enumerate(list_region):
            for idx_model, modelname in enumerate(list_models):
                if modelname == 'Duo-AttnForeNet':
                    metrics = xr.open_dataset(os.path.join('../', config.METRICS_PATH, modelname, region+'.nc'))
                else:
                    metrics = xr.open_dataset(os.path.join('../', config.METRICS_PATH, modelname,
                                                            'half_day', 
                                                            'lr_'+ str(config.DA_LEARNING_RATE),
                                                            'max_iter_'+str(config.MAX_ITERATION),
                                                            'tlr_' + str(config.TOLERANCE),
                                                            region+'.nc'
                                                            )
                                            )
                # compute mean and ci of rmse and correlation
                mean_rmse, ci_rmse = compute_confidence_interval(metrics['rmse'].data,)
                mean_cc, ci_cc = compute_confidence_interval(metrics['cc'].data,)
                # extend to column lists
                data['model'].extend([modelname]*len(mean_rmse))
                data['region'].extend([region]*len(mean_rmse))
                data['leadtime(hours)'].extend([i*3 for i in range(len(mean_rmse))])
                data['mean_rmse'].extend(mean_rmse.tolist())
                data['ci_rmse'].extend(ci_rmse.tolist())
                data['mean_cc'].extend(mean_cc.tolist())
                data['ci_cc'].extend(ci_cc.tolist())

        df = pd.DataFrame(data)
        if save:
            df.to_csv('../results/tables/Table_Effectiveness_of_Duo-AttnVarNet.csv')
    return df


def snapshot_anima(dataset, time_points, title, cmap="viridis", norm=None):
    if ("longitude" in dataset.coords) & ("latitude" in dataset.coords):
        lon = dataset["longitude"]
        lat = dataset["latitude"]
    elif ("lon" in dataset.coords) and ("lat" in dataset.coords):
        lon = dataset["lon"]
        lat = dataset["lat"]
    else:
        raise ValueError("Missing longitude or latitude in dataset")

    # apply projection
    fig = plt.figure(figsize=(12, 6))
    ax = plt.axes(projection=ccrs.PlateCarree())
    # draw heatmap
    heatmap = ax.pcolormesh(
        lon,
        lat,
        dataset.isel(time=0),
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        vmin=0.0085, vmax=0.0105
    )
    # add coastlines and borders
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=":")
    # add colorbar and title
    cbar = plt.colorbar(heatmap, orientation="horizontal", pad=0.05, aspect=50)
    cbar.set_label(f"{dataset.units}")

    def update(frame):
        time_str = time_points[frame].strftime("%Y-%m-%d %H:00")
        ax.clear()
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.BORDERS, linestyle=":")
        heatmap = ax.pcolormesh(
            lon,
            lat,
            dataset.isel(time=frame),
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            vmin=0.0085, vmax=0.0105
        )
        ax.set_title(f"{title} on {time_str}")
        return heatmap

    ani = FuncAnimation(fig, update, frames=len(time_points), blit=False)
    plt.ioff()
    plt.close(fig)
    return ani

def snapshot_anima_np(config, data, title, cmap="viridis", norm=None, vmin=None, vmax=None):
    lon = np.linspace(-180,180,config.TARGET_SHAPE[1]), 
    lat = np.linspace(-90,90,config.TARGET_SHAPE[0])
    time_points = [str(int(i*3)) + ':00 UTC Time' for i in range(8)]

    # apply projection
    fig = plt.figure(figsize=(12, 6))
    ax = plt.axes(projection=ccrs.PlateCarree())
    # draw heatmap
    heatmap = ax.pcolormesh(
        lon,
        lat,
        data[0,:,:],
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        vmin=vmin, vmax=vmax
    )
    # add coastlines and borders
    ax.add_feature(cfeature.COASTLINE)
    ax.add_feature(cfeature.BORDERS, linestyle=":")
    # add colorbar and title
    cbar = plt.colorbar(heatmap, orientation="horizontal", pad=0.05, aspect=50)
    cbar.set_label("CO at Surface [kg CO/kg Air]")

    def update(frame):
        time_str = time_points[frame]
        ax.clear()
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.BORDERS, linestyle=":")
        heatmap = ax.pcolormesh(
            lon,
            lat,
            data[frame,:,:],
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            vmin=vmin, vmax=vmax
        )
        ax.set_title(f"{title} at {time_str}")
        return heatmap

    ani = FuncAnimation(fig, update, frames=len(time_points), interval=100, blit=False)
    plt.ioff()
    plt.close(fig)
    return ani

def draw_snapshot_basemap(dataset, ax, units, lut, cmap="viridis", title=None, norm=None, vmin=None,vmax=None):
    if ("longitude" in dataset.coords) & ("latitude" in dataset.coords):
        lon = dataset["longitude"]
        lat = dataset["latitude"]
    elif ("lon" in dataset.coords) and ("lat" in dataset.coords):
        lon = dataset["lon"]
        lat = dataset["lat"]
    else:
        raise ValueError("Missing longitude or latitude in dataset")
    
    # set title
    if title is not None:
        ax.set_title(title)
    # projection mode: cyl(cylindrical equidistant projection); merc(mercator)
    # llcrnlat: start latitude, urcnrlat: end latitude
    m = Basemap(projection='cyl', resolution='c')
    # draw longitude and latitude line, for every 20 degree
    m.drawparallels(np.arange(-90,91,30), labels=[1,0,0,0], fontsize=12)
    m.drawmeridians(np.arange(-180,181,60), labels=[0,0,0,1], fontsize=12)
    # draw coastlines
    m.drawcoastlines(linewidth=0.15)
    # draw countries lines
    m.drawcountries(linewidth=0.15)

    # transform lat and lon by meshgrid
    lon, lat = np.meshgrid(lon,lat)
    lon, lat = m(lon, lat)

    # coloar of the map: jet, RdBu, viridis, coolwarm
    # lut: int or None, if int, colormap will be resampled to n instance, otherwise smooth
    cmap = plt.get_cmap(cmap, lut=lut)
    
    # create plot 
    cs = m.pcolormesh(lon, lat, dataset.data, cmap=cmap, latlon=True, norm=norm, vmin=vmin, vmax=vmax)
    # color bar
    cbar = m.colorbar(cs, location='bottom' ,
                      label=units, pad="10%", aspect=50,)