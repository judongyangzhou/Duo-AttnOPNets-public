import torch
import os
from configs import config
import matplotlib.pyplot as plt
import xarray as xr
import datetime
import numpy as np

def plot_loss(start_epoch, end_epoch, epoch_inv=5, xlim=None, ylim=None, save=True,title=None):
    train_loss = []
    val_loss = []
    epochs = [i for i in range(start_epoch,end_epoch,epoch_inv)]
    for epoch in epochs:
        checkpoint = torch.load(os.path.join(config.MODEL_SAVE_PATH,config.MODEL,f'{config.MODEL}_{epoch}.pth'))
        train_loss.append(checkpoint['train_loss'])
        val_loss.append(checkpoint['val_loss'])

    fig = plt.figure()
    plt.plot(epochs, train_loss,label = 'Training Loss')
    plt.plot(epochs, val_loss, label = 'Validation Loss')

    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)

    if title is not None:
        plt.title(title)

    plt.grid()
    plt.legend()
    if save:
        plt.savefig(fname= os.path.join(config.MODEL_SAVE_PATH,config.MODEL,'Loss.png'))

    return fig

# def draw_plot(ax, x_axis, ifs_mean, ifs_std, ai_mean, ai_std, metric, fig_idx):

#     ax.plot(x_axis, ifs_mean, lw = 1.5, label = 'IFS', linestyle='dashed', color='green',) #color='#ff4500',
#     # ax.fill_between(x_axis, list_lower, list_upper, alpha=0.2) #color='#ffa500'
#     ax.errorbar(range(len(ifs_mean)), ifs_mean, yerr=ifs_std, fmt='o', capsize=5, color='green',)


#     ax.plot(x_axis, ai_mean, label = 'AI',  lw = 1.5, ls = 'dashed',color='orange') #color='#5f97d2'
#     ax.errorbar(range(len(ai_mean)), ai_mean, yerr=ai_std, fmt='o', capsize=5, color='orange')
#     # ax.fill_between(x_axis, psi_lower, psi_upper, alpha=0.2) #color='#9dc3e7'

#     # set title
#     ax.set_title(fig_idx,loc = 'left')
#     # set legend
#     ax.legend(loc = 'lower center')
#     # add gridlines
#     ax.grid(ls = '--', lw = 0.3, color = '#4E616C')
#     # set xlabel
#     ax.set_ylabel(metric)
#     ax.set_xlabel('Lead Time (MTU)')

def draw_plot(ax, x_axis, np_means, np_stds, metric, fig_idx):

    list_color = ['green', 'orange', 'blue']
    list_labels = ['IFS','AI_without_DA','AI_with_DA']
    
    num_lines, num_timesteps = np_means.shape
    for i in range(num_lines):
        ax.plot(x_axis, np_means[i,:], lw = 1.5, label = list_labels[i], linestyle='dashed', color=list_color[i],) #color='#ff4500',
        # ax.fill_between(x_axis, list_lower, list_upper, alpha=0.2) #color='#ffa500'
        ax.errorbar(x_axis, np_means[i,:], yerr=np_stds[i,:], fmt='o', capsize=5, color=list_color[i],)


    # ax.plot(x_axis, ai_mean, label = 'AI',  lw = 1.5, ls = 'dashed',color='orange') #color='#5f97d2'
    # ax.errorbar(range(len(ai_mean)), ai_mean, yerr=ai_std, fmt='o', capsize=5, color='orange')
    # # ax.fill_between(x_axis, psi_lower, psi_upper, alpha=0.2) #color='#9dc3e7'

    # set title
    ax.set_title(fig_idx,loc = 'left')
    # set legend
    ax.legend(loc = 'lower center')
    # add gridlines
    ax.grid(ls = '--', lw = 0.3, color = '#4E616C')
    # set xlabel
    ax.set_ylabel(metric)
    ax.set_xlabel('Lead Time (MTU)')

def plot_metrics(save=True):
    ds_ifs = xr.open_dataset(f'{config.FCST_RES_METRIC_PATH}{config.MODEL}/ifs_metrics.nc')
    ds_ai = xr.open_dataset(f'{config.FCST_RES_METRIC_PATH}{config.MODEL}/ai_metrics.nc')
    ds_da = xr.open_dataset(f'{config.FCST_RES_METRIC_PATH}{config.MODEL}/da_metrics.nc')
    # ds_da = xr.open_dataset(f'{config.FCST_RES_METRIC_PATH}{config.MODEL}/ai_metrics.nc')

    # select time period
    ds_ifs = ds_ifs.sel(forecast_reference_time=slice(datetime.datetime(2018,1,1,0,0,0), datetime.datetime(2018,1,31,0,0,0)))
    ds_ai = ds_ai.sel(forecast_reference_time=slice(datetime.datetime(2018,1,1,0,0,0), datetime.datetime(2018,1,31,0,0,0)))

    np_means = np.empty((3, len(config.METRICS), 41))
    np_stds = np.empty((3, len(config.METRICS), 41))

    for i, metric in enumerate(config.METRICS):
        np_means[0,i,:] = ds_ifs[metric].mean(dim='forecast_reference_time').data
        np_means[1,i,:] = ds_ai[metric].mean(dim='forecast_reference_time').data
        np_means[2,i,:] = ds_da[metric].mean(dim='forecast_reference_time').data

        np_stds[0,i,:] = ds_ifs[metric].std(dim='forecast_reference_time').data
        np_stds[1,i,:] = ds_ai[metric].std(dim='forecast_reference_time').data
        np_stds[2,i,:] = ds_da[metric].std(dim='forecast_reference_time').data

    #     list_ifs_mean.append(ds_ifs[metric].mean(dim='forecast_reference_time').data)
    #     list_ifs_std.append(ds_ifs[metric].std(dim='forecast_reference_time').data)
    #     list_ai_mean.append(ds_ai[metric].mean(dim='forecast_reference_time').data)
    #     list_ai_std.append(ds_ai[metric].std(dim='forecast_reference_time').data) 
    #     list_da_mean.append(ds_da[metric].mean(dim='forecast_reference_time').data) 
    #     list_da_std.append(ds_da[metric].std(dim='forecast_reference_time').data) 

    # list_means = [list_ifs_mean, list_ai_mean, list_da_mean]
    # list_stds = [list_ifs_std, list_ai_std, list_da_std]
    # plot
    fig, axs = plt.subplots(nrows=2, ncols = 2,sharex=False, figsize = (16,10))
    fig_idx = ['(a)','(b)','(c)','(d)']
    # plot R score
    for i,metric in enumerate(config.METRICS):
        draw_plot(axs[i//2,i%2], [str(i) for i in range(1, 41+1)], np_means[:,i,:], np_stds[:,i,:] ,metric=metric,fig_idx=fig_idx[i])

    if save:
        fig.savefig(f'figures/errors_{config.MODEL}_{id}.png')

if __name__ == "__main__":

    id = '20250217_epoch_597'

    if False:
        plot_loss(start_epoch=5, end_epoch=405, ylim=(0,0.005),save=True)

    if True:
        plot_metrics(save=True)


    
    # import argparse

    # parser = argparse.ArgumentParser(description="Plotting Loss Function")

    # parser.add_argument("start_epoch", type=int, help="Starting Epoch Number")
    # parser.add_argument("end_epoch", type=int, help="End Epoch Number")
    # parser.add_argument("--epoch_inv", type=int, help="Intervals for Saving Epochs", default=5,required=False)
    # # TODO: how to add list to parser?
    # parser.add_argument("--xlim", help="xlim of plotting", default=None, required=False)
    # parser.add_argument("--ylim", help="ylim of plotting", default=None, required=False)
    # parser.add_argument("--save", type=bool, help="Second number", default=True, required=False)

    # args = parser.parse_args()


    # fig = plot_loss(args.start_epoch, args.end_epoch,args.epoch_inv,
    #                 args.xlim, args.ylim, args.save)