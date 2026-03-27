import {
  canonicalMovieUrl,
  emptyMetadata,
  readMetadataRows,
  writeMetadataRows,
} from './movie-metadata-lib.mjs';

const validKeys = new Set([
  'movie_url',
  'is_animation',
  'is_family',
  'is_franchise',
  'genre_primary',
  'genre_secondary',
  'mpaa_rating',
  'runtime_minutes',
  'sequel_number',
]);

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 1) {
    const current = argv[i];
    if (!current?.startsWith('--')) {
      continue;
    }
    const key = current.slice(2);
    const value = argv[i + 1];
    if (!value || value.startsWith('--')) {
      args[key] = '1';
      continue;
    }
    args[key] = value;
    i += 1;
  }
  return args;
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args['movie-url']) {
    throw new Error('Missing required --movie-url');
  }

  const movieUrl = canonicalMovieUrl(args['movie-url']);
  const metadataMap = readMetadataRows();
  const existing = metadataMap.get(movieUrl) ?? emptyMetadata(movieUrl);

  const updates = {
    movie_url: movieUrl,
    is_animation: args['is-animation'] ?? existing.is_animation,
    is_family: args['is-family'] ?? existing.is_family,
    is_franchise: args['is-franchise'] ?? existing.is_franchise,
    genre_primary: args['genre-primary'] ?? existing.genre_primary,
    genre_secondary: args['genre-secondary'] ?? existing.genre_secondary,
    mpaa_rating: args['mpaa-rating'] ?? existing.mpaa_rating,
    runtime_minutes: args['runtime-minutes'] ?? existing.runtime_minutes,
    sequel_number: args['sequel-number'] ?? existing.sequel_number,
  };

  for (const key of Object.keys(updates)) {
    if (!validKeys.has(key)) {
      throw new Error(`Unsupported field: ${key}`);
    }
  }

  metadataMap.set(movieUrl, updates);
  const sortedRows = [...metadataMap.values()].sort((left, right) => left.movie_url.localeCompare(right.movie_url));
  writeMetadataRows(sortedRows);

  console.log(JSON.stringify(updates, null, 2));
}

main();
