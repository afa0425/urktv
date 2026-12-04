// The AI models and where each comes from (public/models.json, editable without touching code).
// The singer's computer downloads them from their authors' official pages.
export interface ModelInfo {
  name: string;
  version: string;
  url: string;
  tokens?: string;
  size: number;
  license: string;
  source: string;
  needs?: string;
  /** what one run computes (billions of operations) and how many seconds of song it covers */
  work?: { gflop: number; seconds: number };
}
export type ModelKey = 'backing.fast' | 'backing.best' | 'align.fast' | 'align.best' | 'pitch';

let list: Promise<Record<string, ModelInfo>> | null = null;
export function loadModels(): Promise<Record<string, ModelInfo>> {
  return (list ??= fetch(new URL('models.json', document.baseURI).href, { cache: 'no-cache' })
    .then((r) => (r.ok ? r.json() : Promise.reject()))
    .then((d) => (d?.models ?? {}) as Record<string, ModelInfo>)
    .catch(() => ((list = null), {})));
}
export async function model(key: ModelKey): Promise<ModelInfo | null> {
  return (await loadModels())[key] ?? null;
}
/** MB, for telling the singer how much a choice downloads (once). */
export const mb = (bytes: number) => Math.round(bytes / 1e6);
