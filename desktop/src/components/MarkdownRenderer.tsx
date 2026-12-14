import { Fragment, ReactNode, useState } from "react";
import { Check, Copy, Eye } from "lucide-react";

export interface PreviewArtifact {
  lang: string;
  code: string;
}

interface MarkdownRendererProps {
  content: string;
  streaming?: boolean;
  onPreviewArtifact?: (artifact: PreviewArtifact) => void;
}

function renderInline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  // Order matters: inline code first so markdown chars inside `...` are preserved verbatim.
  const tokenRe = /(`[^`]+`|\*\*[^*\n]+\*\*|__[^_\n]+__|\*[^*\n]+\*|_[^_\n]+_|~~[^~\n]+~~|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\))/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let idx = 0;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    const k = `${keyPrefix}-${idx++}`;
    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={k} className="owui-inline-code">
          {token.slice(1, -1)}
        </code>,
      );
    } else if (
      (token.startsWith("**") && token.endsWith("**")) ||
      (token.startsWith("__") && token.endsWith("__"))
    ) {
      nodes.push(<strong key={k}>{renderInline(token.slice(2, -2), k)}</strong>);
    } else if (token.startsWith("~~") && token.endsWith("~~")) {
      nodes.push(<del key={k}>{renderInline(token.slice(2, -2), k)}</del>);
    } else if (
      (token.startsWith("*") && token.endsWith("*")) ||
      (token.startsWith("_") && token.endsWith("_"))
    ) {
      nodes.push(<em key={k}>{renderInline(token.slice(1, -1), k)}</em>);
    } else if (match[2] && match[3]) {
      nodes.push(
        <a key={k} href={match[3]} target="_blank" rel="noreferrer" className="owui-link">
          {match[2]}
        </a>,
      );
    } else {
      nodes.push(token);
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

function CodeBlock({
  lang,
  code,
  onPreviewArtifact,
}: {
  lang: string;
  code: string;
  onPreviewArtifact?: (artifact: PreviewArtifact) => void;
}) {
  const [copied, setCopied] = useState(false);
  const normalizedLang = (lang || "").trim().toLowerCase();
  const isPreviewable = normalizedLang === "html" || normalizedLang === "htm" || normalizedLang === "svg";

  const onCopy = () => {
    void navigator.clipboard.writeText(code);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="owui-codeblock">
      <div className="owui-codeblock-header">
        <span className="owui-codeblock-lang">{lang || "text"}</span>
        <div className="owui-codeblock-actions">
          {isPreviewable && onPreviewArtifact && (
            <button
              type="button"
              className="owui-codeblock-copy"
              onClick={() => onPreviewArtifact({ lang: normalizedLang, code })}
            >
              <Eye size={13} />
              <span>Preview</span>
            </button>
          )}
          <button type="button" className="owui-codeblock-copy" onClick={onCopy}>
            {copied ? <Check size={13} /> : <Copy size={13} />}
            <span>{copied ? "Copied" : "Copy code"}</span>
          </button>
        </div>
      </div>
      <pre className="owui-codeblock-pre">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function splitTableCells(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  return /^\|?(\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?$/.test(trimmed);
}

function renderBlocks(text: string, blockPrefix: string): ReactNode[] {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const out: ReactNode[] = [];
  let i = 0;
  let blockId = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^(---|\*\*\*|___)$/.test(trimmed)) {
      out.push(<hr key={`${blockPrefix}-hr-${blockId++}`} className="owui-hr" />);
      i++;
      continue;
    }

    // ATX Headings (# ... ######)
    const headingMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const body = renderInline(headingMatch[2], `${blockPrefix}-h-${blockId}`);
      const k = `${blockPrefix}-h-${blockId++}`;
      if (level === 1) out.push(<h1 key={k} className="owui-h1">{body}</h1>);
      else if (level === 2) out.push(<h2 key={k} className="owui-h2">{body}</h2>);
      else if (level === 3) out.push(<h3 key={k} className="owui-h3">{body}</h3>);
      else out.push(<h4 key={k} className="owui-h4">{body}</h4>);
      i++;
      continue;
    }

    // Markdown Table
    if (trimmed.includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableCells(trimmed);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim().includes("|")) {
        rows.push(splitTableCells(lines[i]));
        i++;
      }
      const k = `${blockPrefix}-tbl-${blockId++}`;
      out.push(
        <div key={k} className="owui-table-wrap">
          <table className="owui-table">
            <thead>
              <tr>
                {headers.map((h, ci) => (
                  <th key={ci}>{renderInline(h, `${k}-th-${ci}`)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri}>
                  {headers.map((_, ci) => (
                    <td key={ci}>{renderInline(r[ci] ?? "", `${k}-r${ri}-c${ci}`)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    // Blockquote
    if (trimmed.startsWith(">")) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      const k = `${blockPrefix}-q-${blockId++}`;
      out.push(
        <blockquote key={k} className="owui-blockquote">
          {quoteLines.map((ql, qi) => (
            <Fragment key={qi}>
              {qi > 0 && <br />}
              {renderInline(ql, `${k}-${qi}`)}
            </Fragment>
          ))}
        </blockquote>,
      );
      continue;
    }

    // Unordered list
    if (/^[-*+]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*+]\s+/, ""));
        i++;
      }
      const k = `${blockPrefix}-ul-${blockId++}`;
      out.push(
        <ul key={k} className="owui-list">
          {items.map((item, li) => (
            <li key={li}>{renderInline(item, `${k}-${li}`)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i++;
      }
      const k = `${blockPrefix}-ol-${blockId++}`;
      out.push(
        <ol key={k} className="owui-list">
          {items.map((item, li) => (
            <li key={li}>{renderInline(item, `${k}-${li}`)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    // Paragraph (consume until blank line or next structural block)
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,4}\s+|[-*+]\s+|\d+\.\s+|>\s?|---$|\*\*\*$)/.test(lines[i].trim())
    ) {
      if (lines[i].trim().includes("|") && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        break;
      }
      paraLines.push(lines[i]);
      i++;
    }
    const k = `${blockPrefix}-p-${blockId++}`;
    out.push(
      <p key={k} className="owui-p">
        {paraLines.map((pl, pi) => (
          <Fragment key={pi}>
            {pi > 0 && <br />}
            {renderInline(pl, `${k}-${pi}`)}
          </Fragment>
        ))}
      </p>,
    );
  }

  return out;
}

export function MarkdownRenderer({ content, streaming, onPreviewArtifact }: MarkdownRendererProps) {
  if (!content) {
    return streaming ? <span className="owui-cursor" /> : null;
  }

  // Split by fenced code blocks (supports unclosed trailing fence while streaming)
  const parts: Array<{ type: "text" | "code"; lang?: string; body: string }> = [];
  const fenceRe = /```([a-zA-Z0-9_+-]*)[ \t]*\n([\s\S]*?)(?:```|$)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = fenceRe.exec(content)) !== null) {
    if (match.index > lastIndex) {
      parts.push({ type: "text", body: content.slice(lastIndex, match.index) });
    }
    parts.push({ type: "code", lang: match[1] || "text", body: match[2].replace(/\n$/, "") });
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < content.length) {
    parts.push({ type: "text", body: content.slice(lastIndex) });
  }

  return (
    <div className="owui-markdown">
      {parts.map((part, idx) =>
        part.type === "code" ? (
          <CodeBlock
            key={`cb-${idx}`}
            lang={part.lang ?? "text"}
            code={part.body}
            onPreviewArtifact={onPreviewArtifact}
          />
        ) : (
          <Fragment key={`txt-${idx}`}>{renderBlocks(part.body, `b${idx}`)}</Fragment>
        ),
      )}
      {streaming && <span className="owui-cursor" />}
    </div>
  );
}
