import {
  canonicalMovieUrl,
  emptyMetadata,
  metadataCsvPath,
  metadataHeader,
  readAllMovies,
  readMetadataRows,
  writeMetadataRows,
} from './movie-metadata-lib.mjs';

function main() {
  const movies = readAllMovies();
  const existingMetadata = readMetadataRows();
  const allMovieUrls = [...new Set(movies.map((movie) => canonicalMovieUrl(movie.movie_url)))].sort();

  const mergedRows = allMovieUrls.map((movieUrl) => existingMetadata.get(movieUrl) ?? emptyMetadata(movieUrl));
  writeMetadataRows(mergedRows);

  const preservedCount = mergedRows.filter((row) =>
    metadataHeader.some((key) => key !== 'movie_url' && (row[key] ?? '').trim() !== ''),
  ).length;

  console.log(
    JSON.stringify(
      {
        outputPath: metadataCsvPath,
        movieCount: mergedRows.length,
        preservedRows: preservedCount,
        blankRows: mergedRows.length - preservedCount,
      },
      null,
      2,
    ),
  );
}

main();
