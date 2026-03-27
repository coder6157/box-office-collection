import { Agent } from '@mastra/core/agent';
import { Memory } from '@mastra/memory';
import { createOllama } from 'ollama-ai-provider-v2';
import { forecastFinalDomesticTool } from '../tools/final-domestic-forecast-tool';
import { scrapeBoxOffice2025ToCsvTool } from '../tools/box-office-scraper-tool';

const ollama = createOllama({ baseURL: 'http://localhost:11434/api' });

export const boxOfficeAgent = new Agent({
  id: 'box-office-agent',
  name: 'Box Office Scraper Agent',
  instructions: `
      You help with two kinds of box office tasks:
      1) scraping Box Office Mojo 2025 data into CSVs with scrapeBoxOffice2025ToCsvTool
      2) forecasting final domestic gross from observed daily rows with forecastFinalDomesticTool

      Use the scraping tool for CSV generation and the forecast tool for rolling final domestic predictions.
`,
  model: ollama('qwen3:8b'),
  tools: { scrapeBoxOffice2025ToCsvTool, forecastFinalDomesticTool },
  memory: new Memory(),
});
