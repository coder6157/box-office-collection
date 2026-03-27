# Box-office-predcition

Mastra app that uses Firecrawl to scrape Box Office Mojo 2025:
- movie-level summary CSV
- per-movie daily gross CSV
- rolling forecast model for final domestic gross

Target source pages:
- `https://www.boxofficemojo.com/year/?ref_=bo_nb_hm_secondarytab`
- `https://www.boxofficemojo.com/year/2025/?ref_=bo_yl_table_2`

## Run

```bash
npm install
npm run dev
```

Open `http://localhost:4111` and run workflow `boxOfficeWorkflow`.

## Environment

Set in `.env`:

```env
FIRECRAWL_API_KEY=your-firecrawl-api-key
```

## Outputs

Workflow writes two files by default:

- `src/mastra/public/box_office_2025_movies.csv`
- `src/mastra/public/box_office_2025_movie_daily.csv`

Movies CSV columns:
- `movie_name,distributor,domestic_gross,international_gross,worldwide_gross,movie_url`

Daily CSV columns:
- `movie_name,date,dow,daily_gross,pct_yesterday,pct_last_week,theatres,distributor,movie_url`

## Train Rolling Final Domestic Forecast

Training assumptions:
- `2025` master/daily CSVs are the training source
- `2026` master/daily CSVs are the holdout test source
- target is `log(final_domestic_gross / current_cumulative_domestic)`

Python setup:

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r modeling/requirements.txt
```

Create or refresh the metadata template before filling movie-level metadata:

```bash
npm run model:metadata:scaffold
```

List movies whose metadata is still incomplete:

```bash
npm run model:metadata:missing
```

Fill or update one movie row:

```bash
npm run model:metadata:upsert -- \
  --movie-url https://www.boxofficemojo.com/release/rl2303754241/ \
  --is-animation 1 \
  --is-family 1 \
  --is-franchise 1 \
  --genre-primary Animation \
  --genre-secondary Adventure \
  --mpaa-rating PG \
  --runtime-minutes 102 \
  --sequel-number 2
```

Train and evaluate:

```bash
npm run model:train
```

Optional: exclude very small titles from the training split while keeping full and filtered evaluation metrics:

```bash
npm run model:train -- --min-final-domestic-train 1000000
```

This creates a versioned bundle under `modeling/artifacts/` and refreshes `modeling/artifacts/latest/`.

Artifacts include:
- `model.cbm`
- `metadata.json`
- `validation_predictions.csv`
- `holdout_predictions.csv`
- optional enrichment file: `modeling/movie_metadata.csv`

`metadata.json` now includes:
- full-universe metrics
- filtered evaluation metrics for `>= $100k`, `>= $1M`, and `>= $10M`
- the applied `min_final_domestic_train` threshold

Movie metadata schema:
- `movie_url`
- `is_animation`
- `is_family`
- `is_franchise`
- `genre_primary`
- `genre_secondary`
- `mpaa_rating`
- `runtime_minutes`
- `sequel_number`

If metadata rows are missing, the pipeline falls back to `0` for numeric fields and `UNKNOWN` for categorical fields.
The scaffold command preserves any existing filled values and only adds missing `movie_url` rows.

Run single-movie inference from JSON stdin:

```bash
npm run model:predict
```

Payload shape:

```json
{
  "movie_name": "A Minecraft Movie",
  "distributor": "Warner Bros.",
  "movie_url": "https://www.boxofficemojo.com/release/rl746096129/?ref_=bo_yld_table_1",
  "is_animation": 0,
  "is_family": 1,
  "is_franchise": 0,
  "genre_primary": "Fantasy",
  "genre_secondary": "Adventure",
  "mpaa_rating": "PG",
  "runtime_minutes": 101,
  "sequel_number": 0,
  "reference_year": 2025,
  "daily_rows": [
    {
      "date": "Apr 4",
      "dow": "Friday",
      "daily_gross": "$57,113,324",
      "pct_yesterday": "-",
      "pct_last_week": "-",
      "theatres": "4,263"
    }
  ]
}
```

Mastra integration:
- tool id: `forecast-final-domestic`
- workflow id: `final-domestic-forecast-workflow`

Run Python unit tests:

```bash
npm run test:python
```

## Save CSVs to Supabase

1) Create tables in Supabase SQL editor:
- run `supabase/create_box_office_tables.sql`

2) Set Supabase keys in `.env`:
- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY` (preferred) or `SUPABASE_PUBLISHABLE_KEY`

3) Import both CSV files:

```bash
npm run import:supabase
```
