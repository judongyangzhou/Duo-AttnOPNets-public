import sys
import os
import numpy as np
import random
import dask.array as da
import xarray as xr
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import torch.nn.functional as F
# from sklearn.metrics import (
#     mean_squared_error,
#     mean_absolute_error,
#     mean_absolute_percentage_error,
#     r2_score,
# )
# from .convLSTM import CALSTMNet, TALSTMNet
from.DuoAttnForeNet import DuoAttnForeNet
from utils.metrics import error_metrics
import torch.optim as optim
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP


class BuildModel:
    def __init__(self,config,logger):
        super().__init__()
        # Initialize model
        self.model = DuoAttnForeNet(
                config.INPUT_DIM,
                config.HIDDEN_DIM,
                config.KERNEL_SIZE,
                config.NUM_LAYERS,
                config.OUTPUT_DIM,
                attention='CS',
            )

        self.device = config.DEVICE
        self.model = self.model.to(self.device)
        self.config = config
        self.gradscaler = GradScaler()
        self.logger = logger

    def reset_logger(self, logger):
        self.logger = logger

    def train_epoch(self, data, optimizer, criterion):
        self.model.train()
        train_loss = 0.0
        train_err = np.zeros(len(self.config.METRICS))
        for X, meteo, y in data:
            X, meteo, y = X.to(self.device), meteo.to(self.device), y.to(self.device)
            optimizer.zero_grad()
            with autocast():
                output = self.model(X, meteo)
                loss = criterion(output, y)
            self.gradscaler.scale(loss).backward()  # amplify gradient
            self.gradscaler.step(optimizer)
            self.gradscaler.update()
            train_loss += loss.item() * X.shape[0]
            batch_err = error_metrics(
                y.detach().cpu().numpy(), output.float().detach().cpu().numpy(),metrics=self.config.METRICS
            )
            train_err += batch_err * X.shape[0]

            del X, meteo, y, batch_err, loss
            torch.cuda.empty_cache()

        train_loss /= len(data.dataset)
        train_err /= len(data.dataset)
        return train_loss, train_err

    def validate_epoch(self, data, criterion):
        self.model.eval()
        val_loss = 0.0
        val_err = np.zeros(len(self.config.METRICS))
        for X, meteo, y in data:
            with torch.no_grad():
                X, meteo, y = X.to(self.device), meteo.to(self.device), y.to(self.device)
                with autocast():
                    output = self.model(X, meteo)
                    loss = criterion(output, y)
                val_loss += loss.item() * X.shape[0]
                batch_err = error_metrics(y.cpu().numpy(), output.float().cpu().numpy(), metrics=self.config.METRICS)
                val_err += batch_err * X.shape[0]

            del X, meteo, y, batch_err, loss
            torch.cuda.empty_cache()

        val_loss /= len(data.dataset)
        val_err /= len(data.dataset)
        return val_loss, val_err
    
    def choose_optimizer(self,):
        # Choose optimizer based on configuration
        if self.config.OPTIMIZER == 'Adam':
            optimiser = optim.Adam(params=self.model.parameters(), **self.config.OPTIMIZER_PARAMS)
        elif self.config.OPTIMIZER == 'SGD':
            optimiser = optim.SGD(params=self.model.parameters(), **self.config.OPTIMIZER_PARAMS)
        else:
            optimiser = None
            raise Exception("Only support Adam and SDG optimizer")
        return optimiser
    
    def choose_criterion(self,):
        # criterion_e = EmissionLoss()
        if self.config.CRITERION == 'MSE':
            criterion_p = torch.nn.MSELoss()
        else:
            criterion_p = None
            raise Exception("Only support MSE at the moment")
        return criterion_p #, criterion_e
    

    def train(self, trainloader, valloader):
        # Choose optimizer based on configuration
        optimiser = self.choose_optimizer()
        # Choose criterion based on configuration
        criterion_p = self.choose_criterion()

        # Load pretrained model and previous epoch if available
        if type(self.config.PRETRAINED_MODEL_PATH) is str:
            self.model, optimiser, _, _,_, _ = load_checkpoint(self.model, optimiser, self.config.PRETRAINED_MODEL_PATH)
            self.logger.info(f'Load Model at checkpoint path {self.config.PRETRAINED_MODEL_PATH}')
            pre_epoch = int(self.config.PRETRAINED_MODEL_PATH.split("_")[-1].split(".")[0])
        else:
            pre_epoch = 0

        # make directories path for checkpoints and logs
        os.makedirs(self.config.MODEL_SAVE_PATH, exist_ok=True)
        os.makedirs(self.config.LOGS_PATH, exist_ok=True)


        self.logger.info("Start training...")
        for epoch in tqdm(range(pre_epoch, self.config.EPOCHS)):
            train_loss, train_err = self.train_epoch(trainloader, optimiser, criterion_p)
            val_loss, val_err = self.validate_epoch(valloader, criterion_p)

            torch.cuda.empty_cache()  # Empty cache
            # Log loss for each epoch
            log_i = f"Epoch {epoch+1}/{self.config.EPOCHS}, Train Loss: {train_loss}, Val Loss: {val_loss}, "
            for i, k in enumerate(self.config.METRICS):
                log_i += f"Train {k}: {train_err[i]:.4e}, Val {k}: {val_err[i]:.4e}, "
            self.logger.info(log_i)

            # Save model every 10 epochs
            if (epoch + 1) % 5 == 0 or epoch > 100:
                checkpoint_path = os.path.join(
                    self.config.MODEL_SAVE_PATH, 'Duo-AttnForeNet' ,f"model_{epoch+1}.pth"
                )
                save_checkpoint(self.model, optimiser, train_loss, val_loss, train_err, val_err ,checkpoint_path)
                self.logger.info(f"Model saved at {checkpoint_path}")


# Save checkpoint
def save_checkpoint(model, optimiser, train_loss, val_loss,train_err, val_err, checkpoint_path):
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimiser.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
        'train_err': train_err,
        'val_err': val_err,
    }
    torch.save(checkpoint, checkpoint_path)

def load_checkpoint_model(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

def load_checkpoint_optimiser(optimiser, checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
    return optimiser

def load_checkpoint(model, optimiser, checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimiser.load_state_dict(checkpoint['optimizer_state_dict'])
    # Load other training information if available
    train_loss = checkpoint.get('train_loss', None)
    val_loss = checkpoint.get('val_loss', None)
    train_err = checkpoint.get('train_err', None)
    val_err = checkpoint.get('val_err', None)

    return model, optimiser, train_loss, val_loss,train_err, val_err