import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { resolve } from 'node:path';
import { forecastFinalDomestic } from '../src/mastra/tools/final-domestic-forecast-tool';

const payloadPath = resolve(process.cwd(), 'modeling/tests/fixtures/sample_inference_payload.json');
const artifactDir = resolve(process.cwd(), 'modeling/artifacts/latest');
const pythonExecutable = resolve(process.cwd(), '.venv/bin/python3');
const pythonScript = resolve(process.cwd(), 'modeling/predict_final_domestic.py');

function assertClose(label: string, left: number, right: number, tolerance = 0.01) {
  if (Math.abs(left - right) > tolerance) {
    throw new Error(`${label} mismatch: ${left} vs ${right}`);
  }
}

async function main() {
  const payload = JSON.parse(readFileSync(payloadPath, 'utf8'));
  const toolResult = await forecastFinalDomestic({
    ...payload,
    artifact_dir: artifactDir,
  });

  const cliResult = spawnSync(
    pythonExecutable,
    [pythonScript, '--artifact-dir', artifactDir],
    {
      input: JSON.stringify(payload),
      encoding: 'utf8',
      env: process.env,
    },
  );

  if (cliResult.error) {
    throw cliResult.error;
  }

  if (cliResult.status !== 0) {
    throw new Error(cliResult.stderr || 'Python CLI consistency check failed');
  }

  const pythonResult = JSON.parse(cliResult.stdout);
  assertClose(
    'predicted_final_domestic',
    toolResult.predicted_final_domestic,
    pythonResult.predicted_final_domestic,
  );
  assertClose(
    'predicted_remaining_gross',
    toolResult.predicted_remaining_gross,
    pythonResult.predicted_remaining_gross,
  );
  assertClose(
    'current_cumulative_domestic',
    toolResult.current_cumulative_domestic,
    pythonResult.current_cumulative_domestic,
  );
  if (
    toolResult.comp_forecast_final_domestic !== undefined &&
    pythonResult.comp_forecast_final_domestic !== undefined
  ) {
    assertClose(
      'comp_forecast_final_domestic',
      toolResult.comp_forecast_final_domestic,
      pythonResult.comp_forecast_final_domestic,
    );
  }
  if (
    toolResult.comp_weighted_multiplier !== undefined &&
    pythonResult.comp_weighted_multiplier !== undefined
  ) {
    assertClose(
      'comp_weighted_multiplier',
      toolResult.comp_weighted_multiplier,
      pythonResult.comp_weighted_multiplier,
      0.0001,
    );
  }

  if (toolResult.observed_day !== pythonResult.observed_day) {
    throw new Error(`observed_day mismatch: ${toolResult.observed_day} vs ${pythonResult.observed_day}`);
  }

  if (toolResult.model_version !== pythonResult.model_version) {
    throw new Error(`model_version mismatch: ${toolResult.model_version} vs ${pythonResult.model_version}`);
  }
  if (toolResult.similar_movies.length !== pythonResult.similar_movies.length) {
    throw new Error(
      `similar_movies length mismatch: ${toolResult.similar_movies.length} vs ${pythonResult.similar_movies.length}`,
    );
  }

  console.log(
    JSON.stringify(
      {
        ok: true,
        observed_day: toolResult.observed_day,
        model_version: toolResult.model_version,
        similar_movie_count: toolResult.similar_movies.length,
      },
      null,
      2,
    ),
  );
}

await main();
