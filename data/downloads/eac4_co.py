import cdsapi

# This script retrieves carbon monoxide data from the CAMS EAC4 reanalysis dataset
# Data is requested for the year 2012 to 2018 at model level 60
# The data is used for 1. training Duo-AttnForeNet 2. ground truth for evaluation

dataset = "cams-global-reanalysis-eac4"
request = {
    "model_level": ["60"],
    "date": ["2012-01-01/2018-12-31"],
    "time": [
        "00:00", "03:00", "06:00",
        "09:00", "12:00", "15:00",
        "18:00", "21:00"
    ],
    "data_format": "netcdf_zip",
    "variable": ["carbon_monoxide"]
}

client = cdsapi.Client(timeout=3600,quiet=False,debug=False)
client.retrieve(dataset, request).download()
