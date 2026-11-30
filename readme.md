# Create the virtual environment named 'venv'
python -m venv venv

# Activate it on Windows
venv\Scripts\activate

# OR Activate it on macOS/Linux
source venv/bin/activate

# Install required packages 
pip install -r requirements.txt

## Runtime configuration

Set `APP_LOGGING_ENABLED` in `.env` to control console and diagnostic logs:

- `APP_LOGGING_ENABLED=true` enables INFO-level timing and request logs.
- `APP_LOGGING_ENABLED=false` disables Python logging output.

`APP_LOGGING_ENABLED` must be explicitly set in `.env`.

There are no per-turn model/tool call caps. The `/limit` command has been removed.

## Approval history and bookings

Booking transition requests and kitchen order attempts are persisted in
`data/guests_booking.json`, including approved, rejected, invalid, and
approved-but-uncompleted outcomes. History tools let specialists answer future
questions from those records. Kitchen confirmation prompts include every item's
quantity, unit price, line total, and total; execution checks the approved quote
and does not charge a changed price.

Booking dates must include explicit times and are stored as ISO 8601 timestamps.
Date-only values are rejected rather than being assigned a code-level default.
The current status is derived from the check-in and checkout timestamps. Natural
language dates/times are interpreted using the machine's configured local
timezone. Each menu item stores its currency explicitly; current prices are INR.