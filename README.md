# Box-office-predcition

Mastra app that uses Firecrawl to scrape Box Office Mojo 2025:
- movie-level summary CSV
- per-movie daily gross CSV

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
