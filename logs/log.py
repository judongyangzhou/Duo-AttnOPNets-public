import logging
from configs import config
import os

# logging setup
# Function to set up a logger
def setup_logger(name, log_file, level=logging.INFO):
    logger = logging.getLogger(name)
    handler = logging.FileHandler(os.path.join(config.LOGS_PATH, log_file))
    formatter = logging.Formatter("%(asctime)s:%(levelname)s:%(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(level)
    return logger

# main_logger = setup_logger('main_logger', 'main.log')
# train_logger = setup_logger('train_logger', 'training.log')
# forecast_logger = setup_logger('forecast_logger', 'forecast.log')
# dataassim_logger = setup_logger('dataassim_logger', 'dataassim.log')
