import { createTool } from '@mastra/core/tools';
import { writeFile } from 'node:fs/promises';
import { z } from 'zod';

const YEAR_PAGE_URL = 'https://www.boxofficemojo.com/year/2025/?ref_=bo_yl_table_2';
const FIRECRAWL_URL = 'https://api.firecrawl.dev/v1/scrape';

type MovieSummary = {
  movieName: string;
  distributor: string;
  domesticGross: string;
  internationalGross: string;
  worldwideGross: string;
  movieUrl: string;
};

type MovieDaily = {
  movieName: string;
  date: string;
  dow: string;
  dailyGross: string;
  pctYD: string;
  pctLW: string;
  theatres: string;
  distributor: string;
  movieUrl: string;
};

function csvEscape(value: string): string {
  if (value.includes('"') || value.includes(',') || value.includes('\n')) {
    return `"${value.replaceAll('"', '""')}"`;
  }
  return value;
}

function stripMarkdownLink(value: string): string {
  return value.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1').trim();
}

function extractMarkdownLinkUrl(value: string): string | null {
  const match = value.match(/\[[^\]]+\]\(([^)]+)\)/);
  return match?.[1] ?? null;
}

function parseMarkdownTableRows(markdown: string, headerStartsWith: string): string[][] {
  const lines = markdown.split('\n');
  const headerIndex = lines.findIndex((line) => line.includes(`| ${headerStartsWith}`));
  if (headerIndex === -1) {
    return [];
  }

  const rows: string[][] = [];
  for (let i = headerIndex + 1; i < lines.length; i += 1) {
    const line = lines[i]?.trim() ?? '';
    if (!line) {
      continue;
    }
    if (!line.startsWith('|')) {
      if (rows.length > 0) {
        break;
      }
      continue;
    }
    if (line.includes(headerStartsWith) || line.includes('| ---')) {
      continue;
    }
    const columns = line
      .split('|')
      .slice(1, -1)
      .map((value) => value.trim());
    if (columns.every((value) => value === '-')) {
      continue;
    }
    rows.push(columns);
  }
  return rows;
}

async function firecrawlMarkdown(url: string): Promise<string> {
  const apiKey = process.env.FIRECRAWL_API_KEY;
  if (!apiKey) {
    throw new Error('Missing FIRECRAWL_API_KEY in .env');
  }

  let lastStatus = 0;
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    const response = await fetch(FIRECRAWL_URL, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        url,
        formats: ['markdown'],
        onlyMainContent: true,
      }),
    });

    if (response.ok) {
      const payload = (await response.json()) as {
        success?: boolean;
        data?: { markdown?: string };
      };

      const markdown = payload.data?.markdown;
      if (markdown) {
        return markdown;
      }
    } else {
      lastStatus = response.status;
    }

    await new Promise((resolve) => setTimeout(resolve, attempt * 500));
  }
  throw new Error(`Firecrawl scrape failed for ${url}: ${lastStatus || 'no markdown'}`);
}

function parseMovieDailyRows(markdown: string, movieName: string, distributor: string, movieUrl: string): MovieDaily[] {
  const tableRows = parseMarkdownTableRows(markdown, '[Date]');
  return tableRows
    .map((row) => {
      if (row.length < 7) {
        return null;
      }
      return {
        movieName,
        date: stripMarkdownLink(row[0] ?? ''),
        dow: stripMarkdownLink(row[1] ?? ''),
        dailyGross: row[3] ?? '',
        pctYD: row[4] ?? '',
        pctLW: row[5] ?? '',
        theatres: row[6] ?? '',
        distributor,
        movieUrl,
      };
    })
    .filter((row): row is MovieDaily => Boolean(row && row.dailyGross));
}

function parseMovieSummaryFromMoviePage(markdown: string, base: { movieName: string; distributor: string; movieUrl: string }): MovieSummary {
  const grossesSection = markdown.split('## Grosses')[1]?.split('Summary Details')[0] ?? markdown;
  const findGrossAfter = (marker: string): string => {
    const idx = grossesSection.toLowerCase().indexOf(marker.toLowerCase());
    if (idx === -1) {
      return '';
    }
    const window = grossesSection.slice(idx, idx + 300);
    return window.match(/\$[0-9,]+/)?.[0] ?? '';
  };

  const domestic = findGrossAfter('Domestic (');
  const international = findGrossAfter('International (');
  const worldwide = findGrossAfter('Worldwide');
  const distributorMatch = markdown.match(/Distributor\s*([^\n\[]+)/i);

  return {
    movieName: base.movieName,
    distributor: distributorMatch?.[1]?.trim() || base.distributor,
    domesticGross: domestic,
    internationalGross: international,
    worldwideGross: worldwide,
    movieUrl: base.movieUrl,
  };
}

async function scrapeMovieSet(maxMovies?: number): Promise<{ summaryRows: MovieSummary[]; dailyRows: MovieDaily[]; skippedMovies: number }> {
  const yearMarkdown = await firecrawlMarkdown(YEAR_PAGE_URL);
  const yearRows = parseMarkdownTableRows(yearMarkdown, '[Rank]');

  const parsedYearRows = yearRows
    .map((row) => {
      if (row.length < 10) {
        return null;
      }
      const movieUrl = extractMarkdownLinkUrl(row[1] ?? '');
      const movieName = stripMarkdownLink(row[1] ?? '');
      const distributor = stripMarkdownLink(row[9] ?? '');
      if (!movieUrl || !movieName || movieName === '-') {
        return null;
      }
      return { movieName, distributor, movieUrl: new URL(movieUrl, YEAR_PAGE_URL).toString() };
    })
    .filter((row): row is { movieName: string; distributor: string; movieUrl: string } => Boolean(row));

  const movieTargets = typeof maxMovies === 'number' && maxMovies > 0 ? parsedYearRows.slice(0, maxMovies) : parsedYearRows;

  const summaryRows: MovieSummary[] = [];
  const dailyRows: MovieDaily[] = [];
  let skippedMovies = 0;

  for (const movie of movieTargets) {
    try {
      const movieMarkdown = await firecrawlMarkdown(movie.movieUrl);
      summaryRows.push(parseMovieSummaryFromMoviePage(movieMarkdown, movie));
      dailyRows.push(...parseMovieDailyRows(movieMarkdown, movie.movieName, movie.distributor, movie.movieUrl));
    } catch {
      skippedMovies += 1;
    }
  }

  return { summaryRows, dailyRows, skippedMovies };
}

function summaryCsv(rows: MovieSummary[]): string {
  const header = 'movie_name,distributor,domestic_gross,international_gross,worldwide_gross,movie_url';
  const body = rows
    .map((row) =>
      [
        row.movieName,
        row.distributor,
        row.domesticGross,
        row.internationalGross,
        row.worldwideGross,
        row.movieUrl,
      ]
        .map(csvEscape)
        .join(','),
    )
    .join('\n');
  return `${header}\n${body}\n`;
}

function dailyCsv(rows: MovieDaily[]): string {
  const header = 'movie_name,date,dow,daily_gross,pct_yesterday,pct_last_week,theatres,distributor,movie_url';
  const body = rows
    .map((row) =>
      [
        row.movieName,
        row.date,
        row.dow,
        row.dailyGross,
        row.pctYD,
        row.pctLW,
        row.theatres,
        row.distributor,
        row.movieUrl,
      ]
        .map(csvEscape)
        .join(','),
    )
    .join('\n');
  return `${header}\n${body}\n`;
}

export async function scrapeBoxOffice2025ToCsv(outputSummaryPath: string, outputDailyPath: string, maxMovies?: number) {
  const { summaryRows, dailyRows, skippedMovies } = await scrapeMovieSet(maxMovies);
  await writeFile(outputSummaryPath, summaryCsv(summaryRows), 'utf8');
  await writeFile(outputDailyPath, dailyCsv(dailyRows), 'utf8');
  return {
    sourceUrl: YEAR_PAGE_URL,
    movieCount: summaryRows.length,
    dailyRowCount: dailyRows.length,
    skippedMovies,
    outputSummaryPath,
    outputDailyPath,
  };
}

export const scrapeBoxOffice2025ToCsvTool = createTool({
  id: 'scrape-box-office-2025-to-csv',
  description:
    'Use Firecrawl to scrape Box Office Mojo 2025 movie list and per-movie daily table into two CSV files.',
  inputSchema: z.object({
    outputSummaryPath: z.string().default('src/mastra/public/box_office_2025_movies.csv'),
    outputDailyPath: z.string().default('src/mastra/public/box_office_2025_movie_daily.csv'),
    maxMovies: z.number().int().positive().optional().describe('Optional limit for testing'),
  }),
  outputSchema: z.object({
    sourceUrl: z.string(),
    movieCount: z.number(),
    dailyRowCount: z.number(),
    skippedMovies: z.number(),
    outputSummaryPath: z.string(),
    outputDailyPath: z.string(),
  }),
  execute: async (input) => {
    return scrapeBoxOffice2025ToCsv(
      input?.outputSummaryPath ?? 'src/mastra/public/box_office_2025_movies.csv',
      input?.outputDailyPath ?? 'src/mastra/public/box_office_2025_movie_daily.csv',
      input?.maxMovies,
    );
  },
});
