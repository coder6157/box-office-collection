import { metadataHeader, readMetadataRows } from './movie-metadata-lib.mjs';

function main() {
  const metadata = [...readMetadataRows().values()];
  const rows = metadata.filter((row) =>
    metadataHeader.some((key) => key !== 'movie_url' && String(row[key] ?? '').trim() === ''),
  );

  console.log(
    JSON.stringify(
      {
        totalRows: metadata.length,
        incompleteRows: rows.length,
        sample: rows.slice(0, 20),
      },
      null,
      2,
    ),
  );
}

main();
