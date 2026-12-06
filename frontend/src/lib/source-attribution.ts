/**
 * Pure, framework-agnostic source attribution and URL sanitization utilities
 * for Document-First RAG + Web Search Fallback UI rendering.
 */

export type SourceMode = "document" | "web" | "hybrid";

export interface SanitizedWebSource {
  source_type: "web";
  source_id?: string;
  title: string;
  url: string;
  domain: string;
  snippet?: string;
}

export interface SourceAttributionMeta {
  badge: string;
  notice: string | null;
}

export const SOURCE_ATTRIBUTION_META: Record<SourceMode, SourceAttributionMeta> = {
  document: {
    badge: "From your document",
    notice: null,
  },
  web: {
    badge: "Web Search Answer",
    notice:
      "This information was not sufficiently covered in your uploaded document. The answer below is based on external web sources.",
  },
  hybrid: {
    badge: "Document + Web Sources",
    notice:
      "This answer combines evidence from your uploaded document with external web sources.",
  },
};

const UNSAFE_CONTROL_OR_SPACE_RE = /[\x00-\x1f\x7f\s]/;

/**
 * Strictly validate an external web URL, allowing only absolute http(s) URLs
 * without embedded credentials or control characters. Rejects javascript:,
 * data:, vbscript:, file:, protocol-relative, and malformed URLs.
 */
export function sanitizeWebUrl(rawUrl: unknown): string | null {
  if (typeof rawUrl !== "string") return null;
  const trimmed = rawUrl.trim();
  if (!trimmed || trimmed.length > 2000 || UNSAFE_CONTROL_OR_SPACE_RE.test(trimmed)) {
    return null;
  }
  try {
    const parsed = new URL(trimmed);
    const protocol = parsed.protocol.toLowerCase();
    if (protocol !== "http:" && protocol !== "https:") {
      return null;
    }
    if (parsed.username || parsed.password) {
      return null;
    }
    const hostname = parsed.hostname.toLowerCase();
    if (!hostname || (!hostname.includes(".") && hostname !== "localhost")) {
      return null;
    }
    return trimmed;
  } catch {
    return null;
  }
}

function normalizedUrlKey(url: string): string {
  const parsed = new URL(url);
  const host = parsed.host.toLowerCase().replace(/^www\./, "");
  const path = parsed.pathname.replace(/\/+$/, "");
  return `${parsed.protocol.toLowerCase()}//${host}${path}${parsed.search}`;
}

function deriveDomain(url: string): string {
  try {
    const parsed = new URL(url);
    return parsed.hostname.replace(/^www\./i, "") || url.slice(0, 40);
  } catch {
    return url.slice(0, 40);
  }
}

/**
 * Filter unsafe/malformed URLs and deduplicate web sources while preserving order.
 */
export function sanitizeWebSources(rawSources: unknown): SanitizedWebSource[] {
  if (!Array.isArray(rawSources)) return [];
  const seen = new Set<string>();
  const sanitized: SanitizedWebSource[] = [];

  for (const item of rawSources) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    const safeUrl = sanitizeWebUrl(rec.url);
    if (!safeUrl) continue;

    const key = normalizedUrlKey(safeUrl);
    if (seen.has(key)) continue;
    seen.add(key);

    const domain =
      typeof rec.domain === "string" && rec.domain.trim()
        ? rec.domain.trim().replace(/^www\./i, "")
        : deriveDomain(safeUrl);
    const title =
      typeof rec.title === "string" && rec.title.trim()
        ? rec.title.trim().slice(0, 300)
        : domain;
    const snippet =
      typeof rec.snippet === "string" && rec.snippet.trim()
        ? rec.snippet.trim().slice(0, 300)
        : undefined;
    const sourceId =
      typeof rec.source_id === "string" && rec.source_id.trim()
        ? rec.source_id.trim()
        : `web_${sanitized.length + 1}`;

    sanitized.push({
      source_type: "web",
      source_id: sourceId,
      title,
      url: safeUrl,
      domain,
      ...(snippet ? { snippet } : {}),
    });
  }

  return sanitized;
}

export interface AttributableMessageLike {
  role?: string;
  citations?: unknown[] | null;
  web_sources?: unknown[] | null;
  source_mode?: SourceMode | string | null;
  used_web_fallback?: boolean | null;
  generation_status?: string | null;
  generation_metadata?: {
    source_mode?: SourceMode | string | null;
    used_web_fallback?: boolean | null;
    web_sources?: unknown[] | null;
  } | null;
}

/**
 * Resolve sanitized web sources from either live SSE state or persisted generation_metadata.
 */
export function resolveMessageWebSources(message: AttributableMessageLike): SanitizedWebSource[] {
  if (Array.isArray(message.web_sources) && message.web_sources.length > 0) {
    return sanitizeWebSources(message.web_sources);
  }
  return sanitizeWebSources(message.generation_metadata?.web_sources);
}

/**
 * Determine the authoritative provenance badge mode for an assistant message.
 * Returns null for user messages, failed/error-only replies, or legacy messages
 * without provenance metadata or citations.
 */
export function resolveMessageSourceMode(message: AttributableMessageLike): SourceMode | null {
  if (message.role && message.role !== "assistant") {
    return null;
  }
  if (message.generation_status === "failed" || message.generation_status === "blocked") {
    return null;
  }

  const hasDocCitations = Array.isArray(message.citations) && message.citations.length > 0;
  const webSources = resolveMessageWebSources(message);
  const hasWebSources = webSources.length > 0;
  const usedWebFallback = Boolean(
    message.used_web_fallback === true || message.generation_metadata?.used_web_fallback === true
  );
  const explicitMode = message.source_mode || message.generation_metadata?.source_mode || null;

  if ((hasDocCitations && (hasWebSources || usedWebFallback)) || explicitMode === "hybrid") {
    return "hybrid";
  }
  if (hasWebSources || usedWebFallback || explicitMode === "web") {
    return "web";
  }
  if (hasDocCitations || explicitMode === "document") {
    return "document";
  }
  return null;
}
