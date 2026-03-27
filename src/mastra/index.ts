import { Mastra } from '@mastra/core/mastra';
import { LibSQLStore } from '@mastra/libsql';
import { PinoLogger } from '@mastra/loggers';
import { CloudExporter, DefaultExporter, Observability, SensitiveDataFilter } from '@mastra/observability';
import { boxOfficeAgent } from './agents/box-office-agent';
import { boxOfficeWorkflow } from './workflows/box-office-workflow';
import { finalDomesticForecastWorkflow } from './workflows/final-domestic-forecast-workflow';

export const mastra = new Mastra({
  workflows: { boxOfficeWorkflow, finalDomesticForecastWorkflow },
  agents: { boxOfficeAgent },
  storage: new LibSQLStore({
    id: 'mastra-storage',
    url: 'file:./mastra.db',
  }),
  logger: new PinoLogger({
    name: 'Mastra',
    level: 'info',
  }),
  observability: new Observability({
    configs: {
      default: {
        serviceName: 'mastra',
        exporters: [new DefaultExporter(), new CloudExporter()],
        spanOutputProcessors: [new SensitiveDataFilter()],
      },
    },
  }),
});
