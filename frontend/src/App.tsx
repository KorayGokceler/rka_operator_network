import { lazy, Suspense } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { Loading } from './components/ui';

const GeometryPage = lazy(() => import('./pages/GeometryPage'));
const JobSetupPage = lazy(() => import('./pages/JobSetupPage'));
const JobsPage = lazy(() => import('./pages/JobsPage'));
const JobDetailPage = lazy(() => import('./pages/JobDetailPage'));
const ResultsPage = lazy(() => import('./pages/ResultsPage'));
const DatasetPage = lazy(() => import('./pages/DatasetPage'));
const TrainingPage = lazy(() => import('./pages/TrainingPage'));
const DesignPage = lazy(() => import('./pages/DesignPage'));
const OptimizePage = lazy(() => import('./pages/OptimizePage'));

export function App() {
  return (
    <Suspense fallback={<Loading />}>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Navigate to="/geometri" replace />} />
          <Route path="geometri" element={<GeometryPage />} />
          <Route path="geometri/:id" element={<GeometryPage />} />
          <Route path="analiz" element={<JobSetupPage />} />
          <Route path="isler" element={<JobsPage />} />
          <Route path="isler/:id" element={<JobDetailPage />} />
          <Route path="sonuclar" element={<ResultsPage />} />
          <Route path="sonuclar/:id" element={<ResultsPage />} />
          <Route path="veri" element={<DatasetPage />} />
          <Route path="egitim" element={<TrainingPage />} />
          <Route path="tasarim" element={<DesignPage />} />
          <Route path="demo" element={<Navigate to="/tasarim" replace />} />
          <Route path="optimizasyon" element={<OptimizePage />} />
          <Route path="optimizasyon/:id" element={<OptimizePage />} />
          <Route path="*" element={<Navigate to="/geometri" replace />} />
        </Route>
      </Routes>
    </Suspense>
  );
}
