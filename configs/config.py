import torch
import random
import numpy as np
import argparse

# Raw NETCDF Data Path
RAW_EMISSION_ANT_PATH = 'data/download/Emission/' 
RAW_EMISSION_BIO_PATH = 'data/downloads/Emission/Bio/' 
RAW_EMISSION_FIRE_PATH = 'data/downloads/Emission/Fire/' 
RAW_CONCEN_DATA_PATH = 'data/downloads/forecast/CO_2018_Jan_May/' 
RAW_METEO_DATA_PATH = 'data/downloads/EAC4/EAC4/' 
RAW_FORECAST_DATA_PATH = 'data/downloads/forecast/CH4_2018_Jan_Apr/' 
RAW_FORECAST_METEO_DATA_PATH = 'data/downloads/forecast/meteo_new_2018Jan/' 

# Reanalysis Data Path (after resampling)
REANA_DATA_PATH = 'data/reanalysis/'
# Emission Data Path (after resampling)
EMISSION_DATA_PATH = 'data/emission/'
# Forecast Data Path (after resampling)
FCST_DATA_PATH = 'data/forecast/'
FCST_METEO_DATA_PATH = FCST_DATA_PATH + 'meteorology/'
FCST_INIT_CONCEN_DATA_PATH = FCST_DATA_PATH + 'concentration/'
# Satellite Data Path (for data assimilation)
SATELLITE_DATA_PATH = 'data/satellite/'

# Scaler path
SCALER_PATH = 'data/scaler/'

# Model save path
MODEL_SAVE_PATH = 'model/checkpoints/'

# Pretrained model path
PRETRAINED_MODEL_PATH = None
TRAINED_MODEL_PATH = 'model/checkpoints/Duo-AttnForeNet/model_375.pth'

# Forecast result path
FCST_RES_PATH = 'results/forecast/'
# Data Assimilation result path
DA_RES_PATH = 'results/dataassimilation/'
# Operational forecasting result path
OPT_FCST_PATH = 'results/operationalforecasting/'
# Metrics result path
METRICS_PATH = 'results/metrics/'
# Computational Cost result path
COMPUTATIONAL_COST_PATH = 'results/computational_cost/'
# Inverse matrix of Observation error covariance matrix path
COV_MATRIX_PATH = 'data/covariance/'

# Logs path
LOGS_PATH = 'logs/'

# Filenames
FILENAMES = ['emission','meteorology','concentration','two_satellite'] #metop_ab

# Set time period and spatial resolution for data
TARGET_PERIOD =slice("2015-01-01", "2018-12-31")
TARGET_RESOLUTION = 0.75
TARGET_SHAPE = (241,480) 

# Set parameters for spliting train and test sets
TRAIN_PERIOD = slice("2015-01-01", "2017-12-31") 
TEST_PERIOD = slice("2018-01-01", "2018-12-31")

# Set variables names for meteorology and emissions
LIST_EMIS_VAR = ['total_ems']#['ant','emiss_bio','cofire']
LIST_METEO_VAR=['t2m','u10','v10','z','tcwv']
LIST_CC_VAR = ['co']
LIST_SAT_VAR = ['two_satellite'] # ias_co_combined

# float and tensor dtype
NP_FLOAT_TYPE = 'float32'

# Model hyperparameters
INPUT_DIM = (1,6)
HIDDEN_DIM = [64,64,1]
OUTPUT_DIM = 1
KERNEL_SIZE = [
        (7, 7),
        (5, 5),
        (3, 3),
    ]
NUM_LAYERS = 3
# CONVLSTM_ACT = 'sigmoid'
OUTPUT_ACT = 'relu'
SEQ_SIZE = 8 # Time sequence length for each sample

# Training hyperparameters
LEARNING_RATE = 1e-3
BATCH_SIZE = 8
EPOCHS = 400
NUM_WORKERS = 4
# Loss for training
CRITERION = 'MSE'
# Optimizer for training
OPTIMIZER = 'Adam' # or SGD
OPTIMIZER_PARAMS = {
    'lr': LEARNING_RATE,}


# Data Assimilation hyperparameters
MAX_ITERATION = 10000
TOLERANCE = 100
DA_LEARNING_RATE = 2.5e-3

# Device configuration
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# metrics for evaluation
METRICS=('rmse','cc',) #'r2', 'cc',)

# Number of days for forecasting
NUM_DAYS = 5


# Variables to control the flow of the program
# data preprocessing from raw downloaded data to resmapled and unified data
PREPROCESSING = False
# Training Model
TRAIN = False
# Forecasting
FORECAST = False
# Data Assimilation
ASSIMILATION = False
# Operational Forecasting
OPFORECAST = False
# Computational Cost experiment
COMPUTATIONAL_COST = False
# Computational Cost experiment for SGD optimizer (in subsequent experiments)
COMPUTATIONAL_COST_SGD = False
# Seed for reproducibility
RANDOM_SEED = 42


# Set the random seed for reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True


region_dict = {
    'europe':{
        'lat':[35.0,75.0],
        'lon':[-12.5, 42.5]
    },
    'n.atl':{
        'lat':[25.0,65.0],
        'lon':[-70.0,-10.0],
    },
    'n.amer':{
        'lat':[25.0,60.0],
        'lon':[-120.0,-75.0],
    },
    'n.pac':{
        'lat':[25.0,60.0],
        'lon':[145.0,-130] # 145-180,-180~-130
    },
    'e.asia':{
        'lat':[25.0,60.0],
        'lon':[102.5,150.0]
    },
    'austnz':{
        'lat':[-45.0,-12.5],
        'lon':[120.0,175.0]
    },
    'arctic':{
        'lat':[60.0,90.0],
        'lon':[-180,180]
    },
    'antarctic':{
        'lat':[-90.0,-60.0],
        'lon':[-179.25,180.0]
    },
    'global':{
        'lat':[-90.0,90.0],
        'lon':[-179.25,180.0]
    },
    'tropics':{
        'lat':[-20.0,20.0],
        'lon':[-179.25,180.0]
    },
    's.hem':{
        'lat':[-90.0,-20.0],
        'lon':[-179.25,180.0]
    },
    'n.hem':{
        'lat':[20.0,90.0],
        'lon':[-179.25,180.0]
    },
}
