import { createTool } from '@mastra/core/tools';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { z } from 'zod';

const dailyRowSchema = z.object({
  date: z.string(),
  dow: z.string(),
  daily_gross: z.string(),
  pct_yesterday: z.string(),
  pct_last_week: z.string(),
  theatres: z.string(),
});

export const forecastInputSchema = z.object({
  movie_name: z.string(),
  distributor: z.string(),
  movie_url: z.string(),
  is_animation: z.number().optional(),
  is_family: z.number().optional(),
  is_franchise: z.number().optional(),
  genre_primary: z.string().optional(),
  genre_secondary: z.string().optional(),
  mpaa_rating: z.string().optional(),
  runtime_minutes: z.number().optional(),
  sequel_number: z.number().optional(),
  daily_rows: z.array(dailyRowSchema).min(1),
  reference_year: z.number().int().optional(),
  artifact_dir: z.string().optional(),
});

export const forecastOutputSchema = z.object({
  predicted_final_domestic: z.number(),
  predicted_remaining_gross: z.number(),
  current_cumulative_domestic: z.number(),
  observed_day: z.number().int(),
  model_version: z.string(),
  comp_forecast_final_domestic: z.number().optional(),
  comp_low_forecast_final_domestic: z.number().optional(),
  comp_high_forecast_final_domestic: z.number().optional(),
  comp_weighted_multiplier: z.number().optional(),
  similar_movies: z
    .array(
      z.object({
        movie_name: z.string(),
        movie_url: z.string(),
        observed_day: z.number().int(),
        similarity_score: z.number(),
        candidate_cumulative_domestic: z.number(),
        candidate_final_domestic: z.number(),
        candidate_multiplier: z.number(),
        weight: z.number(),
        corridor_bucket: z.string().optional(),
        scale_band: z.string().optional(),
        distributor_bucket: z.string().optional(),
        theatre_band: z.string().optional(),
        why_similar: z.array(z.string()).default([]),
      }),
    )
    .default([]),
});

export type ForecastFinalDomesticInput = z.infer<typeof forecastInputSchema>;

function resolvePythonExecutable(): string {
  const venvPython = resolve(process.cwd(), '.venv/bin/python3');
  return existsSync(venvPython) ? venvPython : 'python3';
}

export async function forecastFinalDomestic(input: ForecastFinalDomesticInput) {
  const artifactDir = input.artifact_dir ?? resolve(process.cwd(), 'modeling/artifacts/latest');
  const pythonExecutable = resolvePythonExecutable();
  const scriptPath = resolve(process.cwd(), 'modeling/predict_final_domestic.py');

  const commandResult = spawnSync(
    pythonExecutable,
    [scriptPath, '--artifact-dir', artifactDir],
    {
      input: JSON.stringify({
        movie_name: input.movie_name,
        distributor: input.distributor,
        movie_url: input.movie_url,
        is_animation: input.is_animation,
        is_family: input.is_family,
        is_franchise: input.is_franchise,
        genre_primary: input.genre_primary,
        genre_secondary: input.genre_secondary,
        mpaa_rating: input.mpaa_rating,
        runtime_minutes: input.runtime_minutes,
        sequel_number: input.sequel_number,
        daily_rows: input.daily_rows,
        reference_year: input.reference_year,
      }),
      encoding: 'utf8',
      env: process.env,
    },
  );

  if (commandResult.error) {
    throw commandResult.error;
  }

  if (commandResult.status !== 0) {
    throw new Error(commandResult.stderr || 'Forecast CLI failed');
  }

  return forecastOutputSchema.parse(JSON.parse(commandResult.stdout));
}

export const forecastFinalDomesticTool = createTool({
  id: 'forecast-final-domestic',
  description:
    'Predict final domestic gross for a movie from currently observed day-wise domestic box office rows.',
  inputSchema: forecastInputSchema,
  outputSchema: forecastOutputSchema,
  execute: async (input) => forecastFinalDomestic(forecastInputSchema.parse(input)),
});
