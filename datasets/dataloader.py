
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from utils.utils import *
from datetime import datetime, timedelta
import time

class ReanalysisDataset(Dataset):
    def __init__(self, config, scalers, logger, seqlen=8) -> None:
        self.config = config
        self.seqlen = seqlen
        self.scalers = scalers
        self.logger = logger

        self.emis_data, self.meteo, self.concentration = self._loaddata()
        self.emis_data, self.meteo, self.concentration = self._min_max_scale()

    def _loaddata(self,):
        emission = load_emis_data(self.config, self.config.EMISSION_DATA_PATH, self.config.FILENAMES[0]+'.nc', period=self.config.TRAIN_PERIOD)
        meteo = load_meteo_data(self.config, self.config.REANA_DATA_PATH, self.config.FILENAMES[1]+'.nc', period=self.config.TRAIN_PERIOD)
        concentration = load_cc_data(self.config, self.config.REANA_DATA_PATH, self.config.FILENAMES[2]+'.nc', period=self.config.TRAIN_PERIOD)
        return emission, meteo, concentration
    
    
    def _min_max_scale(self):
        # emission
        self.logger.info('Max value for emission before transform is {}'.format(self.emis_data.max()))
        emission = self.scalers[0].transform(self.emis_data.reshape(-1,1)).reshape(self.emis_data.shape)
        self.logger.info('Max value for emission after transform is {}'.format(emission.max()))
        # meteo
        T, C, H, W = self.meteo.shape
        self.logger.info('Max value for meteorology before transform is {}'.format(self.meteo.max()))
        meteo = self.scalers[1].transform(self.meteo.transpose(0, 3, 2, 1).reshape(-1,C)).reshape(T,W,H,C).transpose(0,3,2,1)
        self.logger.info('Max value for meteorology before transform is {}'.format(meteo.max()))
        # concentration
        self.logger.info('Max value for concentration before transform is {}'.format(self.concentration.max()))
        concentration = self.scalers[2].transform(self.concentration.reshape(-1,1)).reshape(self.concentration.shape)
        self.logger.info('Max value for concentration after transform is {}'.format(concentration.max()))
        return emission.astype(self.config.NP_FLOAT_TYPE), meteo.astype(self.config.NP_FLOAT_TYPE), concentration.astype(self.config.NP_FLOAT_TYPE)
    
    def __len__(self):
        return int(len(self.concentration) / self.seqlen - 2)
    
    def __getitem__(self, idx):
        state_var = self.concentration[idx* self.seqlen: idx* self.seqlen+1,:,:]# C=1,H,W

        meteo = np.concatenate((self.meteo[idx * self.seqlen : (idx+1) * self.seqlen,:,:,:],
                                self.emis_data[idx * self.seqlen : (idx+1) * self.seqlen,:,:,:]
                                ), axis=1) # t,C,H,W
        target = self.concentration[idx* self.seqlen+1: (idx+1)* self.seqlen+1 ,:,:][:,np.newaxis,:,:] # [t,1,H,W]

        return state_var, meteo, target
    
class AssimilationDataset(Dataset):
    def __init__(self, config, scalers, logger, seqlen=8, date=None) -> None:
        self.config = config
        self.seqlen = seqlen
        self.scalers = scalers
        self.NUM_DAYS = 5
        self.logger = logger

        self.emis_data, self.meteo, self.concentration, self.satellite, self.reanalysis = self._loaddata(date)
        self._min_max_scale()

    def _loaddata(self, date):

        time_start = time.time()

        date_end = (datetime.strptime(date,"%Y-%m-%d") + timedelta(days=self.NUM_DAYS)).strftime("%Y-%m-%d")
        # load data for five days
        emission = load_emis_data(self.config, self.config.EMISSION_DATA_PATH, self.config.FILENAMES[0]+'.nc', period=slice(date,date_end),)
        meteo = load_meteo_data(self.config, self.config.FCST_METEO_DATA_PATH, date+'.nc')
        concentration = load_cc_data(self.config, self.config.FCST_INIT_CONCEN_DATA_PATH, date+'.nc', )
        satellite = load_satellite_data(self.config, self.config.SATELLITE_DATA_PATH, self.config.FILENAMES[3]+'.nc', period=slice(date,date_end),)
        reanalysis = load_cc_data(self.config, self.config.REANA_DATA_PATH, self.config.FILENAMES[2]+'.nc', period=slice(date,date_end),)

        time_end = time.time()
        self.logger.info(f'Loaded Assimilation Data, takes {format(time_end - time_start, ".2f")} seconds')

        return emission, meteo, concentration, satellite, reanalysis
    
    
    def _min_max_scale(self):
        # emission
        self.emission = self.scalers[0].transform(self.emis_data.reshape(-1,1)).reshape(self.emis_data.shape)

        # meteo
        T, C, H, W = self.meteo.shape
        self.meteo = self.scalers[1].transform(self.meteo.transpose(0, 3, 2, 1).reshape(-1,C)).reshape(T,W,H,C).transpose(0,3,2,1)

        # concentration
        self.concentration = self.scalers[2].transform(self.concentration.reshape(-1,1)).reshape(self.concentration.shape)
        
        # satellite
        self.satellite = self.scalers[2].transform(self.satellite.reshape(-1,1)).reshape(self.satellite.shape)

    def __len__(self):
        return int(len(self.concentration) / self.seqlen)
    
    def __getitem__(self, idx):
        # TODO: add satellite data
        state_var = self.concentration[idx* self.seqlen: idx* self.seqlen+1,:,:] # C=1,H,W  UTC+0

        meteo = np.concatenate((self.meteo[idx * self.seqlen : (idx+1) * self.seqlen,:,:,:], # UTC+9, UTC+12, UTC+15, UTC+18, UTC+21
                                self.emission[idx * self.seqlen : (idx+1) * self.seqlen,:,:,:],
                                ), axis=1) # t,C,H,W
        sat = self.satellite[1 : self.seqlen +1 ,:,:][:,np.newaxis,:,:] # [t,1,H,W]  UTC+9, UTC+12, UTC+15, UTC+18, UTC+21

        return state_var, meteo, sat 
    

def load_train_data(config, scalers, logger):
    logger.info("Start loading training data...")
    dataset = ReanalysisDataset(config, scalers, logger, config.SEQ_SIZE)
    
    dataset_train, dataset_valid = random_split(dataset, [0.85, 0.15], 
                                           generator=torch.Generator().manual_seed(config.RANDOM_SEED))

    logger.info("Length of train set is: {}".format(len(dataset_train)))
    logger.info("Length of validate set is {} ".format(len(dataset_valid)))
    # x=[B,t,C,H,W], y=[B,C,1,H,W]
    
    trainloader = DataLoader(
        dataset_train, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS
    )
    valloader = DataLoader(
        dataset_valid, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS
    )
    return trainloader, valloader


def load_assimilation_data(config, scalers, date, logger):
    logger.info("Start loading assimilation data...")
    dataset_assimilation = AssimilationDataset(config, scalers, logger, config.SEQ_SIZE, date)
    # config.scalers = dataset_test.scalers
    logger.info(f"Length of assimilation set is {len(dataset_assimilation)}")
    # x=[B,t,C,H,W], y=[B,C,H,W]
    assimilationloader = DataLoader(
        dataset_assimilation,
        batch_size=1,
        shuffle=False,
        num_workers=config.NUM_WORKERS
    )
    return assimilationloader

# if __name__ == '__main__':
#     use_ddp = torch.cuda.device_count() > 1
#     world_size = torch.cuda.device_count() if use_ddp else 1
#     # test data loader
#     trainloader, valloader = load_train_data(config, use_ddp=False)
