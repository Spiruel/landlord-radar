# OpenRent HMO Scraper

A Python scraper to collect HMO (House in Multiple Occupation) listings from [OpenRent](https://www.openrent.co.uk).

## Features
- Searches OpenRent using a configurable term (default: "HMO")
- Scrapes property details: title, price, location, bedrooms, bathrooms, type, description, features, availability
- Flags likely HMO properties using keyword heuristics
- Pagination support (limit set via `MAX_PAGES`)
- Exports data to CSV and JSON
- Polite scraping with delay between requests

## Setup

1. Clone or download the repository.
2. Ensure you have [`uv`](https://docs.astral.sh/uv/) installed.
3. Install dependencies and sync the project:
   ```bash
   uv sync
   ```

Edit `config.py` to adjust search parameters (e.g., location, price range, number of pages).

Run the scraper:

```bash
uv run main.py
```

## Customization
To search in a specific area, modify `DEFAULT_PARAMS` in `config.py`. For example:

```python
DEFAULT_PARAMS = {
    "term": "HMO",
    "location": "Manchester",   # if OpenRent supports location parameter
}
```

You may need to inspect OpenRent's URL structure to find the correct parameter names.

Adjust CSS selectors in `parser.py` if the site's HTML changes.
