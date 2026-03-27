import 'dotenv/config';
import { createClient } from '@supabase/supabase-js';
import { readFile } from 'node:fs/promises';

const MOVIES_CSV = 'src/mastra/public/box_office_2025_movies.csv';
const DAILY_CSV = 'src/mastra/public/box_office_2025_movie_daily.csv';

function parseCsv(content: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let inQuotes = false;

  for (let i = 0; i < content.length; i += 1) {
    const ch = content[i] ?? '';
    const next = content[i + 1] ?? '';

    if (ch === '"') {
      if (inQuotes && next === '"') {
        cell += '"';
        i += 1;
      } else {
        inQuotes = !inQuotes;
      }
      continue;
    }

    if (ch === ',' && !inQuotes) {
      row.push(cell);
      cell = '';
      continue;
    }

    if ((ch === '\n' || ch === '\r') && !inQuotes) {
      if (ch === '\r' && next === '\n') {
        i += 1;
      }
      row.push(cell);
      if (row.length > 1 || row[0] !== '') {
        rows.push(row);
      }
      row = [];
      cell = '';
      continue;
    }

    cell += ch;
  }

  if (cell.length > 0 || row.length > 0) {
    row.push(cell);
    rows.push(row);
  }

  return rows;
}

function toRecords(rows: string[][]): Array<Record<string, string>> {
  const [header, ...body] = rows;
  if (!header) {
    return [];
  }
  return body
    .filter((r) => r.some((v) => v.trim() !== ''))
    .map((r) => {
      const record: Record<string, string> = {};
      header.forEach((name, idx) => {
        record[name] = (r[idx] ?? '').trim();
      });
      return record;
    });
}

async function main() {
  const supabaseUrl = process.env.SUPABASE_URL ?? 'https://tvlwlolsujskqhibspul.supabase.co';
  const supabaseKey =
    process.env.SUPABASE_SERVICE_ROLE_KEY ?? process.env.SUPABASE_PUBLISHABLE_KEY ?? '';

  if (!supabaseKey) {
    throw new Error('Missing SUPABASE_SERVICE_ROLE_KEY or SUPABASE_PUBLISHABLE_KEY in .env');
  }

  const [moviesRaw, dailyRaw] = await Promise.all([
    readFile(MOVIES_CSV, 'utf8'),
    readFile(DAILY_CSV, 'utf8'),
  ]);

  const movieRecords = toRecords(parseCsv(moviesRaw));
  const dailyRecords = toRecords(parseCsv(dailyRaw));

  const supabase = createClient(supabaseUrl, supabaseKey);

  const { error: movieError } = await supabase
    .from('box_office_2025_movies')
    .upsert(movieRecords, { onConflict: 'movie_url', ignoreDuplicates: false });

  if (movieError) {
    throw new Error(`Movies upsert failed: ${movieError.message}`);
  }

  const chunkSize = 1000;
  let importedDaily = 0;
  for (let i = 0; i < dailyRecords.length; i += chunkSize) {
    const chunk = dailyRecords.slice(i, i + chunkSize);
    const { error } = await supabase
      .from('box_office_2025_movie_daily')
      .upsert(chunk, { onConflict: 'movie_url,date,dow', ignoreDuplicates: false });
    if (error) {
      throw new Error(`Daily upsert failed at chunk ${i / chunkSize + 1}: ${error.message}`);
    }
    importedDaily += chunk.length;
  }

  // eslint-disable-next-line no-console
  console.log(
    JSON.stringify(
      {
        supabaseUrl,
        moviesImported: movieRecords.length,
        dailyImported: importedDaily,
      },
      null,
      2,
    ),
  );
}

await main();
