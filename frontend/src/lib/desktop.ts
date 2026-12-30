/** The installed application (desktop/crest_desktop): its window offers these calls; a browser has none of them. */
export interface DesktopApi {
  open_url(url: string): Promise<boolean>;
  show_connection(): Promise<void>;
}

export const desktop = (): DesktopApi | null => (window as unknown as { pywebview?: { api?: DesktopApi } }).pywebview?.api ?? null;
