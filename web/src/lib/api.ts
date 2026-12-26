import { useEffect, useState } from 'react';

export const apiUrl = (path: string) => `${import.meta.env.BASE_URL}api/${path}`;
const cache = new Map<string, Promise<unknown>>();

export function load<T>(path: string): Promise<T> {
  let hit = cache.get(path);
  if (!hit) {
    hit = fetch(apiUrl(path), { signal: AbortSignal.timeout(20_000) }).then(async (r) => {
      if (r.ok) return r.json();
      if (r.status === 404) throw new Error('This record does not exist.');
      if (r.status === 429) throw new Error('Too many requests. Wait a few seconds and try again.');
      throw new Error(`The server answered with status ${r.status}.`);
    });
    cache.set(path, hit);
    hit.catch(() => cache.delete(path)); // a failed request can be retried
  }
  return hit as Promise<T>;
}

export interface Loaded<T> { data?: T; error?: string; retry: () => void }

/** Loads an API path; keeps the previous data visible while a new path loads. */
export function useApi<T>(path: string | null): Loaded<T> & { stale: boolean } {
  const [state, set] = useState<{ path?: string; data?: T; error?: string }>({});
  const [attempt, again] = useState(0);
  useEffect(() => {
    if (!path) return;
    let live = true;
    load<T>(path).then(
      (data) => live && set({ path, data }),
      (e: Error) => live && set({ path, error: e.name === 'TypeError' ? 'The server could not be reached.' : e.message }),
    );
    return () => { live = false; };
  }, [path, attempt]);
  return { data: state.data, error: state.path === path ? state.error : undefined, stale: state.path !== path, retry: () => { set({}); again((n) => n + 1); } };
}

export function download(name: string, content: BlobPart, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = Object.assign(document.createElement('a'), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
