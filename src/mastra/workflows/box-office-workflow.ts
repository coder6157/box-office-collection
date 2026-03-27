import { createStep, createWorkflow } from '@mastra/core/workflows';
import { z } from 'zod';
import { scrapeBoxOffice2025ToCsv } from '../tools/box-office-scraper-tool';

const scrapeBoxOfficeStep = createStep({
  id: 'scrape-box-office-2025',
  description: 'Scrape Box Office Mojo 2025 and write summary + daily CSV files',
  inputSchema: z.object({
    outputSummaryPath: z.string().default('src/mastra/public/box_office_2025_movies.csv'),
    outputDailyPath: z.string().default('src/mastra/public/box_office_2025_movie_daily.csv'),
    maxMovies: z.number().int().positive().optional(),
  }),
  outputSchema: z.object({
    sourceUrl: z.string(),
    movieCount: z.number(),
    dailyRowCount: z.number(),
    skippedMovies: z.number(),
    outputSummaryPath: z.string(),
    outputDailyPath: z.string(),
  }),
  execute: async ({ inputData }) => {
    if (!inputData) {
      throw new Error('Input data not found');
    }
    return scrapeBoxOffice2025ToCsv(
      inputData.outputSummaryPath,
      inputData.outputDailyPath,
      inputData.maxMovies,
    );
  },
});

export const boxOfficeWorkflow = createWorkflow({
  id: 'box-office-workflow',
  inputSchema: z.object({
    outputSummaryPath: z.string().default('src/mastra/public/box_office_2025_movies.csv'),
    outputDailyPath: z.string().default('src/mastra/public/box_office_2025_movie_daily.csv'),
    maxMovies: z.number().int().positive().optional(),
  }),
  outputSchema: z.object({
    sourceUrl: z.string(),
    movieCount: z.number(),
    dailyRowCount: z.number(),
    skippedMovies: z.number(),
    outputSummaryPath: z.string(),
    outputDailyPath: z.string(),
  }),
}).then(scrapeBoxOfficeStep);

boxOfficeWorkflow.commit();
