# config.py
BASE_URL = "https://www.openrent.co.uk"
SEARCH_PATH = "/properties-to-rent/"

# Ground-truth-covered areas: postcode coverage for the councils whose HMO
# licence register we've actually loaded (see ../data/registers_manifest.yaml)
# - Stockport, Manchester, Barking and Dagenham, Waltham Forest, Lambeth.
# Scraped first, and always fully finished before SECONDARY_LOCATIONS below:
# a listing here can be checked against real register data (confirmed
# matches, absence assertions - the checks that need register coverage at
# all), so these are worth more per listing than anywhere else right now.
PRIORITY_LOCATIONS = [
    # Stockport
    "Stockport", "SK1", "SK2", "SK3", "SK4", "SK5", "SK6", "SK7", "SK8",
    # Manchester (Sample of central/student postcodes, add more if needed)
    "Manchester", "M1", "M13", "M14", "M15", "M16", "M20",
    # Barking and Dagenham
    "Barking and Dagenham", "RM8", "RM9", "RM10", "IG11",
    # Waltham Forest
    "Waltham Forest", "E4", "E10", "E11", "E17",
    # Lambeth
    "Lambeth", "SE1", "SE11", "SE24", "SE27", "SW2", "SW4", "SW8", "SW9", "SW16"
]

# Areas with no loaded register at all - only scraped after every priority
# location above is done. Still useful: text-rule checks (fees, deposits,
# discriminatory terms), the EPC-based checks, and the self-referential
# cheap-room/room-count checks all need no register coverage - only the
# register-absence checks (no_licence_mandatory/selective/additional,
# street_level_discrepancy_flags) sit behind LicenceIndex.no_coverage and
# stay silent here. Edit this list freely - these are just OpenRent search
# terms, not verified data, so an empty/wrong one just returns no results,
# nothing more. A starter set of other large English rental/student-HMO
# markets, picked for being unambiguously real cities, not for any
# licensing-scheme knowledge about them.
SECONDARY_LOCATIONS = [
    "Leeds", "Sheffield", "Nottingham", "Birmingham", "Liverpool",
    "Leicester", "Bristol", "Newcastle", "Coventry", "Portsmouth",
]

# Set False to skip SECONDARY_LOCATIONS entirely and only ever scrape the
# ground-truth-covered areas above.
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
