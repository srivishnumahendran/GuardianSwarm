import { useEffect, useState } from 'react';

/** Follows the page theme, including while the canvas is mounted. */
export function useTheme() {
  const read = () => (document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light') as 'dark' | 'light';
  const [theme, set] = useState(read);
  useEffect(() => {
    const o = new MutationObserver(() => set(read()));
    o.observe(document.documentElement, { attributeFilter: ['data-theme'] });
    return () => o.disconnect();
  }, []);
  return theme;
}
