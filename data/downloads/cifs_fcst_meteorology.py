import cdsapi

# This script retrieves meteorology data from the CAMS global atmospheric composition forecasts (C-IFS)
# Data is requested for the year 2018 at surface level
# The data is used as input to Duo-AttnForeNet when evaluating the model's performance

dataset = "cams-global-atmospheric-composition-forecasts"
request = {
    "variable": [
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "2m_temperature",
        "surface_geopotential",
        "total_column_water_vapour"
    ],
    "date": ["2018-01-01/2018-12-31"],
    "time": ["00:00"],
    "leadtime_hour": [
        "0",
        "3",
        "6",
        "9",
        "12",
        "15",
        "18",
        "21",
        "24",
        "27",
        "30",
        "33",
        "36",
        "39",
        "42",
        "45",
        "48",
        "51",
        "54",
        "57",
        "60",
        "63",
        "66",
        "69",
        "72",
        "75",
        "78",
        "81",
        "84",
        "87",
        "90",
        "93",
        "96",
        "99",
        "102",
        "105",
        "108",
        "111",
        "114",
        "117",
        "120"
    ],
    "type": ["forecast"],
    "data_format": "netcdf_zip"
}

client = cdsapi.Client(timeout=3600,quiet=False,debug=False)
client.retrieve(dataset, request).download()