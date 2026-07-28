import { defineConfig, devices } from "@playwright/test";
import path from "node:path";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "on-first-retry",
  },
  webServer: [
    {
      command: "uv run uvicorn backend.app.main:create_app --factory --port 5174 --host 127.0.0.1",
      url: "http://127.0.0.1:5174/api/explore/scheduled-topic-profiles",
      reuseExistingServer: false,
      env: {
        MORNING_DISPATCH_RESEARCH_VERSION: "1",
        MORNING_DISPATCH_DATA_DIR: path.resolve(".playwright-data"),
        MORNING_DISPATCH_DB_PATH: path.resolve(".playwright-data/morning-dispatch.sqlite3"),
        MORNING_DISPATCH_TAVILY_API_KEY: "playwright-placeholder",
        PLAYWRIGHT_TEST: "1",
      },
    },
    {
      command: "npm run dev -- --port 5173 --strictPort",
      url: "http://127.0.0.1:5173",
      reuseExistingServer: false,
      env: {
        MORNING_DISPATCH_API_PROXY: "http://127.0.0.1:5174",
      },
    },
  ],
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
});
