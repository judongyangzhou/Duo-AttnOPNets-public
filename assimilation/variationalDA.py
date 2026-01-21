import torch
import torch.nn as nn
import numpy as np
from torch.masked import masked_tensor, as_masked_tensor
from configs import config
import os
import time
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from utils.metrics import error_metrics
from forecast.forecast import Forecast
from datasets.dataloader import load_assimilation_data
from utils.utils import load_inv_obs_error_covariance, load_inv_background_err_covariance


class ObjectiveFunc(nn.Module):

    def __init__(self, forward_model, device, R, B, assi_type):
                #  nx, ny, H, R_inv, fm_small, fm_large, gaps, device):
        super(ObjectiveFunc, self).__init__()

        self.forward_model = forward_model.to(device)
        self.forward_model.eval()

        self.device = device
        self.assi_type = assi_type # half_day: 9:00-21:00 UTC, whole_day: 0:00-21:00 UTC

        self.R = self.R_expansion(R)
        self.B = self.B_expansion(B)

    def reset_meteo_var(self, meteo_var):
        '''
        meteo_var: tensor of size B, t, C, H, W
        '''
        # size of meteo_var: B, t, C, H, W
        self.meteo_var = meteo_var.to(self.device)
    
    def reset_observation(self, obs, mask=None):
        '''
        obs: tensor of size B, t, C=1, H, W
        '''
        # convert the obs to tensor
        self.obs = obs.to(self.device)
        # mask is None, then mask is set to points where obs is not nan
        if mask is None:
            self.mask = ~self.obs.isnan() # True for valid points
        else:
            self.mask = torch.from_numpy(mask).to(self.device)

        # set mask = False if time is not in assimilation window
        if self.assi_type == 'half_day':
            self.mask[:,:2,:,:,:] = False # set False if before 9:00 UTC
            self.mask[:,7:,:,:,:] = False # set False if after 21:00 UTC
            # print('mask sum is', self.mask.sum())

        # self.obs = torch.full_like(self.obs, 0)
        self.obs = torch.nan_to_num(self.obs, 0)
        #self.masked_obs = self.mask_observation(obs, mask)

    def reset_background(self, xb):
        '''
        xb: tensor of size B, C=1, H, W
        '''
        self.xb = xb.clone().detach()
        self.xb = self.xb.to(self.device)


    def R_expansion(self, R):
        '''
        R: numpy array of size H, W
        '''
        # convert it to tensor
        R = torch.from_numpy(R).to(self.device)
        # expand the R to the same shape as the masked_obs
        if R.ndim == 2:
            R = R.unsqueeze(0).repeat(8, 1, 1)# t, H, w
            R = R.unsqueeze(1) # t, C=1, H, W
        return R
    
    def B_expansion(self, B):
        '''
        B: numpy array of size H, W
        '''
        # convert it to tensor
        B = torch.from_numpy(B).to(self.device)
        # expand the R to the same shape as the masked_obs
        if B.ndim == 2:
            # R = R.unsqueeze(0).repeat(8, 1, 1)# t, H, w
            B = B.unsqueeze(0) # C=1, H, W
        return B
            
    
    def forward(self, x):
        # run forward model 4 times
        pred_x = self.forward_model(x, self.meteo_var) # B, t, C=1, H, W

        residual = self.obs - pred_x # masked_tensor with shape B, t, C=1, H, W

        # observation err = sum(residual^2 * R)
        obs_err = torch.sum(torch.where(self.mask,
            torch.mul(torch.square(residual), self.R),
            0)
            ) 
        # print('obs_err is ', obs_err)

        # background_err = (x-xb)^2 * B
        bg_err = torch.sum(
            torch.mul(torch.square(self.xb - x), self.B)
        )

        # total cost function J
        return obs_err + bg_err
    
    

class DataAssimilation():
    def __init__(self, config, forward_model, scalers, logger, assi_type='half_day'):
        # load inverse matrix of observation and background error covariance
        self.R = load_inv_obs_error_covariance(config)
        self.B = load_inv_background_err_covariance(config)

        self.config = config
        # load forward model Duo-AttnForeNet
        self.forward_model = forward_model
        self.forward_model.eval()
        self.scalers = scalers
        self.objective = ObjectiveFunc(forward_model=forward_model, device=config.DEVICE, R=self.R, B=self.B, assi_type=assi_type)
        self.forecaster = Forecast(config=config, forward_model=forward_model, scalers=scalers, logger=logger)
        self.logger = logger
        self.assi_type=assi_type


    def load_data(self):
        assmilationloader = load_assimilation_data(self.config, self.scalers, date= self.date, logger=self.logger)
        self.dataset = assmilationloader.dataset
        for state_var, meteo, sat in assmilationloader:
            break
        self.state_var, self.meteo, self.sat  = state_var, meteo, sat

    def slice_da_data(self):
        # UTC+0 --> UTC+21
        meteo = self.meteo[:, 0:8, :, :, :]
        sat = self.sat[:, 0:8, :, :, :]
        # select UTC+0 to be the initial state
        state_var = self.state_var[:, 0:1, :, :]

        return state_var, meteo, sat
    

    def data_assimilation(self, state_var, meteo, sat, max_iter,tolerance,lr,optim='Adam'):

        self.objective.reset_meteo_var(meteo)
        self.objective.reset_observation(sat)
        self.objective.reset_background(state_var)
        
        state_var = state_var.to(self.config.DEVICE)

        # set state_var to be requires_grad
        state_var.requires_grad=True

        # set optimizer
        if optim == 'Adam':
            optimizer =  torch.optim.Adam([state_var],lr=lr)
        else:
            optimizer =  torch.optim.SGD([state_var],lr=lr,momentum=0.9,weight_decay=1e-4)

        # set initial objective to be infinity
        previous_obj = torch.inf
        # list to store results
        list_state, list_obj = [], []

        # data assimilation
        t_start = time.time()
        for n in tqdm(range(max_iter)):
            # backward propogation
            optimizer.zero_grad()
            J = self.objective(state_var)
            J.backward()
            optimizer.step()
            
            # store current objective value
            list_obj.append(J.item())

            # early stop is objective function achieve minimum
            if previous_obj - J.item()<=tolerance:
                break
            else:
                previous_obj = J.item()
        # store current state
        list_state.append(optimizer.param_groups[0]['params'][0].cpu().detach().numpy())
        t_end = time.time()
        # compute time use
        t_use = t_end - t_start
        self.logger.info(f"Data assimilation for {self.date} takes {format(t_use,".2f")} seconds and {n} iterations")
        # empty cache
        torch.cuda.empty_cache()

        return list_state, list_obj, n, t_use

    def compute_metrics(self, prediction):

        da_ref = self.dataset.reanalysis[0:41,:,:] # 41/48,241,480
        # scale back by 10**
        da_ref = 10**da_ref
        prediction = 10**prediction
        # self.reana[0,0:41,:,:].detach().cpu().numpy()
        # compute metrics
        metrics = []
        for t in range(prediction.shape[0]):
            metrics.append(error_metrics(prediction[t,:,:], da_ref[t,:,:], metrics=self.config.METRICS))

        return np.array(metrics) # shape = (self.timesteps, metrics)
    
    def set_date(self, date):
        self.date = date

    def run(self, date, max_iter=10000, tolerance=0, lr=5e-3 ,save=True,):
        self.set_date(date)
        self.load_data()
        state_var, meteo, sat = self.slice_da_data()
        # run data assimilation
        list_state, list_obj, n, t_use = self.data_assimilation(state_var, meteo, sat, max_iter=max_iter,tolerance=tolerance,lr=lr)
        # compute forecast after data assimilation
        prediction_after_da = self.forecaster._predict(self.dataset, list_state[-1][0,:,:,:])
        prediction_after_da = self.forecaster._rescale(prediction_after_da)
        # take 10^x
        prediction_after_da = self.forecaster._exp10(prediction_after_da)
        # save prediction after data assimilation
        if save:
            path = os.path.join(self.config.DA_RES_PATH, "Duo-AttnVarNet", 
                                self.assi_type,
                                'lr_'+ str(lr),
                                'max_iter_'+str(max_iter),
                                  'tlr_' + str(tolerance))
            os.makedirs(path, exist_ok=True)
            self.forecaster._save_netcdf(self.date, prediction_after_da,path=path)
