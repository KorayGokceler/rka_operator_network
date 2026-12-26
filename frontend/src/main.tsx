import React from "react";
import ReactDOM from "react-dom/client";
import { HashRouter } from "react-router-dom";
import {
  QueryCache,
  QueryClient,
  QueryClientProvider,
  MutationCache,
} from "@tanstack/react-query";
import "@fontsource/ibm-plex-sans/latin-400.css";
import "@fontsource/ibm-plex-sans/latin-500.css";
import "@fontsource/ibm-plex-sans/latin-600.css";
import "@fontsource/ibm-plex-sans/latin-ext-400.css";
import "@fontsource/ibm-plex-sans/latin-ext-500.css";
import "@fontsource/ibm-plex-sans/latin-ext-600.css";
import "@fontsource/ibm-plex-sans/greek-400.css";
import "@fontsource/ibm-plex-sans/greek-500.css";
import "@fontsource/ibm-plex-sans/greek-600.css";
import "./styles/global.css";
import { App } from "./App";
import { toastError, useUi } from "./store/ui";
import { setTransport } from "./api/client";
import { syncHtmlLang } from "./i18n";

const queryClient = new QueryClient({
  queryCache: new QueryCache({
    onError: (error, query) => {
      if (!query.meta?.silent) toastError(error);
    },
  }),
  mutationCache: new MutationCache({ onError: (error) => toastError(error) }),
  defaultOptions: {
    queries: { retry: 1, refetchOnWindowFocus: false, staleTime: 2000 },
  },
});

async function bootstrap() {
  document.documentElement.dataset.theme = useUi.getState().theme;
  syncHtmlLang();
  if (
    import.meta.env.VITE_MOCK === "1" ||
    import.meta.env.VITE_MOCK === "true"
  ) {
    const { createMockTransport } = await import("./api/mock/server");
    setTransport(createMockTransport());
  }
  ReactDOM.createRoot(document.getElementById("root")!).render(
    <React.StrictMode>
      <QueryClientProvider client={queryClient}>
        <HashRouter
          future={{ v7_startTransition: true, v7_relativeSplatPath: true }}
        >
          <App />
        </HashRouter>
      </QueryClientProvider>
    </React.StrictMode>,
  );
}

void bootstrap();

// warm the heavy chunks (results page, 3-D viewer, Plotly) once the first page is idle, so opening a design is instant
function prefetchChunks() {
  void import("./pages/ResultsPage");
  void import("./pages/DatasetPage");
  void import("./charts/PlotlyChart").then((m) => m.loadPlotly());
}
const idle = (
  window as unknown as {
    requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number;
  }
).requestIdleCallback;
if (idle) idle(prefetchChunks, { timeout: 4000 });
else window.setTimeout(prefetchChunks, 2500);
