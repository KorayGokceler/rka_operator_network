import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { setTransport } from '../api/client';
import { useLang } from '../i18n';
import { reportRequest } from '../lib/report';
import JobsPage from '../pages/JobsPage';
import { usePrefs, useUi } from '../store/ui';
import { ReportMenu } from './ReportMenu';

const saved: { name: string; blob: Blob }[] = [];
vi.mock('../lib/format', async (orig) => ({ ...(await orig<object>()), downloadBlob: (blob: Blob, name: string) => saved.push({ blob, name }) }));

let posts: { url: string; body: Record<string, unknown> }[] = [];
const JOBS = ['a', 'b', 'c', 'd', 'e', 'f'].map((id, i) => ({
  id, name: `iş ${id}`, geometry_id: 'g', status: i === 5 ? 'failed' : 'completed', created_at: `2026-12-0${i + 1}T10:00:00Z`, started_at: null, finished_at: null,
  config: { frequency_hz: 3e8 }, progress: null, mesh_info: null, setup_info: null, error: null, summary: null, warnings: [],
}));

beforeEach(() => {
  posts = [];
  saved.length = 0;
  useLang.getState().setLang('tr');
  usePrefs.getState().setReportHead('', null);
  setTransport({
    fetch: async (url, init) => {
      if (init?.method === 'POST') posts.push({ url, body: JSON.parse(String(init.body)) as Record<string, unknown> });
      if (url.startsWith('/api/reports/jobs')) return (posts.at(-1)!.body.jobs as string[])[0] === 'gone' ? new Response(JSON.stringify({ detail: 'İş bulunamadı: gone' }), { status: 404 }) : new Response('%PDF-1.7');
      return new Response(JSON.stringify(url === '/api/jobs' ? JOBS : []));
    },
    createSocket: () => { throw new Error('x'); },
  });
});
afterEach(cleanup);

describe('PDF report', () => {
  it('sends what was chosen and saves the file', async () => {
    render(<ReportMenu target={{ kind: 'jobs', jobs: ['j_1'] }} />);
    fireEvent.click(screen.getByTestId('report-menu'));
    fireEvent.change(screen.getByTestId('report-organisation'), { target: { value: ' Örnek A.Ş. ' } });
    fireEvent.click(screen.getByText('English'));
    fireEvent.click(screen.getByLabelText('Geometri görünsün'));
    expect(screen.getByText(/Uyarılar raporun ilk sayfasında/)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('report-download'));
    await waitFor(() => expect(saved).toHaveLength(1));
    expect(saved[0].name).toBe('crest-studio-rapor-j_1.pdf');
    expect(posts).toEqual([{ url: '/api/reports/jobs', body: { jobs: ['j_1'], lang: 'en', organisation: 'Örnek A.Ş.', logo: null, geometry: false } }]);
  });

  it('shows the answer of the server when there is no report', async () => {
    render(<ReportMenu target={{ kind: 'jobs', jobs: ['gone'] }} />);
    fireEvent.click(screen.getByTestId('report-download'));
    await waitFor(() => expect(useUi.getState().toasts.some((t) => t.message.includes('gone'))).toBe(true));
    expect(saved).toHaveLength(0);
  });

  it('compares two to four completed jobs of the list', async () => {
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <MemoryRouter>
          <JobsPage />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    const boxes = (await screen.findAllByRole('checkbox', { name: /Karşılaştırma için seç/ })) as HTMLInputElement[];
    expect(boxes).toHaveLength(5); // not the failed one
    fireEvent.click(boxes[0]);
    expect(screen.queryByTestId('report-menu')).toBeNull();
    boxes.slice(1, 4).forEach((b) => fireEvent.click(b));
    expect(screen.getByTestId('report-menu')).toHaveTextContent('4 işi karşılaştır');
    expect(boxes[4]).toBeDisabled();
    fireEvent.click(boxes[1]);
    fireEvent.click(screen.getByTestId('report-download'));
    await waitFor(() => expect(saved).toHaveLength(1));
    expect(posts[0].body.jobs).toHaveLength(3);
  });

  it('names the parameters of a search in the language of the report', () => {
    const target = { kind: 'search' as const, id: 'o_1', familyName: 'İHA, 9.65 GHz', labels: (lang: string) => ({ span: lang === 'tr' ? 'Kanat' : 'Wing' }) };
    const o = { organisation: '', logo: null, geometry: true };
    expect(reportRequest(target, { ...o, lang: 'tr' }).body.labels).toEqual({ span: 'Kanat', 'İHA, 9.65 GHz': 'İHA, 9.65 GHz' });
    const en = reportRequest(target, { ...o, lang: 'en' });
    expect(en.path).toBe('/reports/optimizations/o_1');
    expect(en.body.labels).toEqual({ span: 'Wing', 'İHA, 9.65 GHz': 'UAV, 9.65 GHz' });
  });
});
