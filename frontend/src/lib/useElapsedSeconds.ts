import { useEffect, useRef, useState } from 'react';

// Counts seconds since `active` last became true - starts again from `from`
// (0, or how long it had been going already) whenever it goes false then true. Used to show "12s elapsed…" while waiting on a
// slow local-model call, since these local AI features can take anywhere
// from a couple seconds to over a minute and a static "please wait" message
// gives no sense of whether it's still working.
export function useElapsedSeconds(active: boolean, from = 0): number {
  const [seconds, setSeconds] = useState(active ? from : 0);
  const [wasActive, setWasActive] = useState(active);
  if (wasActive !== active) {  // started again
    setWasActive(active);
    if (active) setSeconds(from);
  }
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    if (active) {
      intervalRef.current = setInterval(() => setSeconds((s) => s + 1), 1000);
    } else if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current);
    };
  }, [active]);

  return seconds;
}
