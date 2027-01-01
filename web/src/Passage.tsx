import { useMemo } from "react";
import { type Mark, segment, threadOf } from "./segments";
import type { Link } from "./types";

export const linkKey = (l: Link) => `${l.ref_start}-${l.ref_end}-${l.ant_start}`;

interface Props {
  text: string;
  base: number;
  marks: Mark[];
  active?: Link | null;
  onLink?: (link: Link) => void;
}

/** Source text, character for character, with its references marked. */
export function PassageText({ text, base, marks, active, onLink }: Props) {
  const segments = useMemo(() => segment(text, base, marks), [text, base, marks]);
  return (
    <>
      {segments.map((s) => {
        const ref = s.marks.find((m) => m.role === "ref")?.link;
        const ant = s.marks.find((m) => m.role === "ant")?.link;
        const quoted = s.marks.some((m) => m.role === "quote") ? " quote" : "";
        const link = ref ?? ant;
        if (!link)
          return quoted ? (
            <mark key={s.start} className="quote text-inherit">
              {s.text}
            </mark>
          ) : (
            s.text
          );
        const lit =
          active &&
          ((ref && linkKey(ref) === linkKey(active)) ||
            s.marks.some((m) => m.role === "ant" && m.link?.ant_start === active.ant_start))
            ? " lit"
            : "";
        const cls = `thread-${threadOf(link)} ${ref ? "ref" : "ant"}${lit}${quoted}`;
        const data = {
          "data-ref": ref && s.start === ref.ref_start ? linkKey(ref) : undefined,
          "data-ant": s.marks.find((m) => m.role === "ant" && m.start === s.start)?.start,
        };
        if (!ref || !onLink)
          return (
            <span key={s.start} className={cls} {...data}>
              {s.text}
            </span>
          );
        return (
          <span
            key={s.start}
            className={cls}
            {...data}
            role="button"
            tabIndex={0}
            aria-label={`${ref.ref}, refers to ${ref.ant}`}
            onClick={() => onLink(ref)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onLink(ref);
              }
            }}
          >
            {s.text}
          </span>
        );
      })}
    </>
  );
}
