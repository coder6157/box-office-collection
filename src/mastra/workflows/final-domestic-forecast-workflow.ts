import { createStep, createWorkflow } from '@mastra/core/workflows';
import {
  forecastFinalDomestic,
  forecastInputSchema,
  forecastOutputSchema,
} from '../tools/final-domestic-forecast-tool';

const forecastFinalDomesticStep = createStep({
  id: 'forecast-final-domestic',
  description: 'Generate a rolling final domestic gross forecast from observed daily rows',
  inputSchema: forecastInputSchema,
  outputSchema: forecastOutputSchema,
  execute: async ({ inputData }) => {
    if (!inputData) {
      throw new Error('Input data not found');
    }

    return forecastFinalDomestic(inputData);
  },
});

export const finalDomesticForecastWorkflow = createWorkflow({
  id: 'final-domestic-forecast-workflow',
  inputSchema: forecastInputSchema,
  outputSchema: forecastOutputSchema,
}).then(forecastFinalDomesticStep);

finalDomesticForecastWorkflow.commit();
