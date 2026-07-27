import { defineConfig, devices } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:5173",
    trace: "on-first-retry",
  },
  webServer: {
    command: "uv run uvicorn backend.app.main:create_app --factory --port 5173 --host 127.0.0.1",
    url: "http://127.0.0.1:5173/api/explore/scheduled-topic-profiles",
    reuseExistingServer: false,
    env: {
      MORNING_DISPATCH_RESEARCH_VERSION: "2",
      PLAYWRIGHT_TEST: "1",
    },
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
});
