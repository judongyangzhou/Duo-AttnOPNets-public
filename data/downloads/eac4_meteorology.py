import cdsapi

# This script retrieves meteorology data from the CAMS EAC4 reanalysis dataset
# Data is requested for the year 2012 to 2017 at surface level
# The data is used for training Duo-AttnForeNet

dataset = "cams-global-reanalysis-eac4"
request = {
    "variable": [
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "2m_temperature",
        "surface_geopotential",
        "total_column_water_vapour"
    ],
    "date": ["2012-01-01/2017-12-31"],
    "time": [
        "00:00", "03:00", "06:00",
        "09:00", "12:00", "15:00",
        "18:00", "21:00"
    ],
    "data_format": "netcdf_zip"
}

client = cdsapi.Client()
client.retrieve(dataset, request).download()