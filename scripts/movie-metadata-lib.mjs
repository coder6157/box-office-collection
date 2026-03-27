import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

export const root = process.cwd();
export const moviesCsvPaths = [
  resolve(root, 'src/mastra/public/box_office_2025_movies.csv'),
  resolve(root, 'src/mastra/public/box_office_2026_movies.csv'),
];
export const metadataCsvPath = resolve(root, 'modeling/movie_metadata.csv');

export const metadataHeader = [
  'movie_url',
  'is_animation',
  'is_family',
  'is_franchise',
  'genre_primary',
  'genre_secondary',
  'mpaa_rating',
  'runtime_minutes',
  'sequel_number',
];

export function canonicalMovieUrl(value) {
  const url = new URL(String(value));
  return `${url.protocol}//${url.host}${url.pathname.replace(/\/$/, '')}`;
}

export function parseCsv(content) {
  const rows = [];
  let row = [];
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

export function escapeCsv(value) {
  const text = String(value ?? '');
  if (text.includes('"') || text.includes(',') || text.includes('\n')) {
    return `"${text.replaceAll('"', '""')}"`;
  }
  return text;
}

export function readMovieRows(path) {
  const content = readFileSync(path, 'utf8');
  const [header, ...body] = parseCsv(content);
  if (!header) {
    return [];
  }

  return body
    .filter((row) => row.some((value) => value.trim() !== ''))
    .map((row) => Object.fromEntries(header.map((name, index) => [name, row[index] ?? ''])));
}

export function readAllMovies() {
  return moviesCsvPaths.flatMap(readMovieRows);
}

export function readMetadataRows() {
  try {
    const content = readFileSync(metadataCsvPath, 'utf8');
    const [header, ...body] = parseCsv(content);
    if (!header) {
      return new Map();
    }

    const byUrl = new Map();
    for (const row of body) {
      if (!row.some((value) => value.trim() !== '')) {
        continue;
      }
      const record = Object.fromEntries(header.map((name, index) => [name, row[index] ?? '']));
      byUrl.set(record.movie_url, record);
    }
    return byUrl;
  } catch {
    return new Map();
  }
}

export function emptyMetadata(movieUrl) {
  return {
    movie_url: movieUrl,
    is_animation: '',
    is_family: '',
    is_franchise: '',
    genre_primary: '',
    genre_secondary: '',
    mpaa_rating: '',
    runtime_minutes: '',
    sequel_number: '',
  };
}

export function writeMetadataRows(rows) {
  const csvLines = [
    metadataHeader.join(','),
    ...rows.map((row) => metadataHeader.map((key) => escapeCsv(row[key] ?? '')).join(',')),
  ];
  writeFileSync(metadataCsvPath, `${csvLines.join('\n')}\n`, 'utf8');
}
