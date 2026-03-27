import { Agent } from '@mastra/core/agent';
import { Memory } from '@mastra/memory';
import { createOllama } from 'ollama-ai-provider-v2';
import { scrapeBoxOffice2025ToCsvTool } from '../tools/box-office-scraper-tool';

const ollama = createOllama({ baseURL: 'http://localhost:11434/api' });

export const boxOfficeAgent = new Agent({
  id: 'box-office-agent',
  name: 'Box Office Scraper Agent',
  instructions: `
      You scrape Box Office Mojo 2025 data with Firecrawl and export two CSV files:
      1) movie summary: movie_name, distributor, domestic_gross, international_gross, worldwide_gross
      2) movie daily rows: movie_name, date, dow, daily_gross, %± YD, %± LW, theatres, distributor

      Always use scrapeBoxOffice2025ToCsvTool for execution.
`,
  model: ollama('qwen3:8b'),
  tools: { scrapeBoxOffice2025ToCsvTool },
  memory: new Memory(),
});
