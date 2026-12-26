import { useCallback, useEffect, useRef, useState } from 'react';

/** Playback clock. `ref` is exact and read every rendered frame; `t` updates React about 15 times a second. */
export function useClock(end: number, initial = 0) {
  const ref = useRef(initial);
  const [t, setT] = useState(initial), [playing, setPlaying] = useState(false), [speed, setSpeed] = useState(2);
  const seek = useCallback((v: number) => { ref.current = Math.min(Math.max(v, 0), end); setT(ref.current); }, [end]);
  useEffect(() => {
    if (!playing || !end) return;
    let id = 0, last = performance.now(), shown = 0;
    const tick = (now: number) => {
      ref.current = Math.min(end, ref.current + Math.min(now - last, 250) / 1000 * speed);
      last = now;
      if (now - shown > 66 || ref.current >= end) { shown = now; setT(ref.current); }
      if (ref.current >= end) setPlaying(false); else id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, speed, end]);
  const toggle = useCallback(() => { if (!playing && ref.current >= end) seek(0); setPlaying(!playing); }, [playing, end, seek]);
  return { ref, t, playing, speed, setSpeed, seek, toggle, pause: () => setPlaying(false) };
}
export type Clock = ReturnType<typeof useClock>;
