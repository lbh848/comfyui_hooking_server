export type CbsPart = { text: string; syntax: boolean };

const PRESERVED_CBS_TOKEN_RE = /^\{\{[ \t]*user[ \t]*\}\}$/i;

export function analyzeCbsSyntax(text: string): { parts: CbsPart[]; content: string } {
  const parts: CbsPart[] = [];
  let cursor = 0;
  let plainStart = 0;
  while (cursor < text.length) {
    const start = text.indexOf("{{", cursor);
    if (start < 0) break;
    let depth = 1;
    let end = start + 2;
    // Conditions can contain multiple nested expressions. A flat regex stops
    // at the first inner closing pair and leaves part of the condition behind.
    while (end < text.length && depth > 0) {
      if (text.startsWith("{{", end)) { depth++; end += 2; }
      else if (text.startsWith("}}", end)) { depth--; end += 2; }
      else end++;
    }
    // Preserve an unfinished expression rather than treating its trailing prose
    // as syntax. Only complete expressions are marked for removal.
    if (depth > 0) break;
    const token = text.slice(start, end);
    if (PRESERVED_CBS_TOKEN_RE.test(token)) {
      cursor = end;
      continue;
    }
    if (start > plainStart) parts.push({ text: text.slice(plainStart, start), syntax: false });
    parts.push({ text: token, syntax: true });
    cursor = end;
    plainStart = end;
  }
  if (plainStart < text.length) parts.push({ text: text.slice(plainStart), syntax: false });
  return { parts, content: parts.filter(part => !part.syntax).map(part => part.text).join("") };
}
