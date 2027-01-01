import { type RefObject, useCallback, useEffect, useLayoutEffect, useState } from "react";

/** A path that leaves the reference, runs along the left margin and arrives at the name. */
export function threadPath(box: Element, from: Element, to: Element): string {
  const o = box.getBoundingClientRect();
  const a = from.getClientRects()[0] ?? from.getBoundingClientRect();
  const b = to.getClientRects()[0] ?? to.getBoundingClientRect();
  const [x1, y1, x2, y2] = [a.left - o.left, a.bottom - o.top + 1, b.left - o.left, b.bottom - o.top + 1];
  const m = 12;
  if (Math.abs(y1 - y2) < 4) return `M${x1} ${y1} H${x2}`; // both on one line
  const r = Math.min(14, Math.abs(y1 - y2) / 2);
  const s = Math.sign(y2 - y1);
  return `M${x1} ${y1} H${m + r} Q${m} ${y1} ${m} ${y1 + s * r} V${y2 - s * r} Q${m} ${y2} ${m + r} ${y2} H${x2}`;
}

interface Props {
  box: RefObject<HTMLElement | null>;
  from: string;
  to: string;
  colour: number;
}

/** Draws the thread inside `box` and keeps it in place when the layout changes. */
export function Thread({ box, from, to, colour }: Props) {
  const [path, setPath] = useState("");
  const draw = useCallback(() => {
    const el = box.current;
    const a = el?.querySelector(from);
    const b = el?.querySelector(to);
    setPath(el && a && b ? threadPath(el, a, b) : "");
  }, [box, from, to]);
  useLayoutEffect(draw, [draw]);
  useEffect(() => {
    if (!box.current) return;
    const ro = new ResizeObserver(draw);
    ro.observe(box.current);
    document.fonts?.ready.then(draw);
    return () => ro.disconnect();
  }, [box, draw]);
  if (!path) return null;
  return (
    <svg aria-hidden="true" className={`thread-${colour} pointer-events-none absolute inset-0 size-full`}>
      <path
        key={from + to}
        className="pull"
        d={path}
        pathLength={1}
        fill="none"
        stroke="var(--thread)"
        strokeWidth={2}
      />
    </svg>
  );
}
