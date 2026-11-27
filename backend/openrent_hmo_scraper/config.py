# config.py
BASE_URL = "https://www.openrent.co.uk"
SEARCH_PATH = "/properties-to-rent/"

# Ground-truth-covered areas: Liverpool (with key postcode districts) first,
# then councils whose register the pi refreshes automatically from the
# council's own publication (no FOI, so it never goes stale: Nottingham,
# Camden, Leicester, Sheffield, Bath and North East Somerset - see
# scripts/acquire_council_registers.py), then every other council whose
# register is indexed.
# Scraped first, and always finished before SECONDARY_LOCATIONS below.
PRIORITY_LOCATIONS = [
    # Liverpool (highest priority — primary mandatory-HMO breach cluster)
    "Liverpool", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8",
    "L13", "L15", "L17", "L18", "L19", "L25",
    # Camden (weekly open-data register)
    "Camden", "NW1", "NW3", "NW5", "NW6", "WC1",
    # Leicester (open-data register)
    "Leicester", "LE1", "LE2", "LE3", "LE4", "LE5",
    # Bath and North East Somerset (live council API)
    "Bath", "BA1", "BA2",
    # Birmingham
    "Birmingham", "B1", "B5", "B12", "B13", "B15", "B16", "B17", "B29",
    # Nottingham
    "Nottingham", "NG1", "NG2", "NG3", "NG5", "NG7",
    # Sheffield
    "Sheffield", "S1", "S2", "S3", "S6", "S7", "S10", "S11",
    # Redbridge
    "Redbridge", "IG1", "IG2", "IG3", "IG4", "IG6",
    # Southwark
    "Southwark", "SE1", "SE5", "SE15", "SE16", "SE17", "SE22",
    # Manchester
    "Manchester", "M1", "M13", "M14", "M15", "M16", "M20",
    # Barking and Dagenham
    "Barking and Dagenham", "RM8", "RM9", "RM10", "IG11",
    # Waltham Forest
    "Waltham Forest", "E4", "E10", "E11", "E17",
    # Lambeth
    "Lambeth", "SE11", "SE24", "SE27", "SW2", "SW4", "SW8", "SW9", "SW16",
    # Stockport
    "Stockport", "SK1", "SK2", "SK3", "SK4", "SK5", "SK6", "SK7", "SK8",
]

# Areas with no loaded register yet (or active FOI requests).
SECONDARY_LOCATIONS = [
    "Leeds", "Bristol", "Newham", "Salford",
    "Newcastle", "Coventry", "Portsmouth",
]

SCRAPE_SECONDARY = True

DEFAULT_PARAMS = {
    "prices_min": "",             # optional min price
    "prices_max": "",             # optional max price
    "bedrooms_min": "",           # optional min bedrooms
    "bedrooms_max": "",           # optional max bedrooms
    "property_type": "",          # optional type filter if known
    "furnished": "",              # optional furnished filter
    "availability": "",           # optional availability filter
    "sort": "newest",             # sorting
}
REQUEST_DELAY = 4                 # seconds between requests to avoid blocking
MAX_PAGES = None                  # max pages to scrape (set None for all)
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
OUTPUT_DB = "hmo_properties.db"
