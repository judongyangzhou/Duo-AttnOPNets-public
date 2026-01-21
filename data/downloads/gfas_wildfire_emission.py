import cdsapi

dataset = "cams-global-fire-emissions-gfas"
request = {
    "variable": ["wildfire_flux_of_carbon_monoxide"],
    "date": ["2012-01-01/2018-12-31"],
    "data_format": "netcdf"
}

client = cdsapi.Client(timeout=3600,quiet=False,debug=False)
client.retrieve(dataset, request).download()