create table if not exists public.box_office_2025_movies (
  id bigint generated always as identity primary key,
  movie_name text not null,
  distributor text,
  domestic_gross text,
  international_gross text,
  worldwide_gross text,
  movie_url text not null unique,
  created_at timestamptz not null default now()
);

create table if not exists public.box_office_2025_movie_daily (
  id bigint generated always as identity primary key,
  movie_name text not null,
  date text not null,
  dow text not null,
  daily_gross text,
  pct_yesterday text,
  pct_last_week text,
  theatres text,
  distributor text,
  movie_url text not null,
  created_at timestamptz not null default now(),
  unique (movie_url, date, dow)
);
