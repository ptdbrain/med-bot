import { apiRequest, apiResponse } from "@/lib/api/client";

export interface DocumentRecord {
  doc_id: string;
  title: string;
  source_path: string;
  source_type: string;
  chunks_count: number;
  metadata: Record<string, unknown>;
  // Versioned ingest (absent on older backends).
  document_key?: string;
  revision_id?: string;
  published_at?: string;
  /** Groups that may read it; empty = every key (absent on older backends). */
  groups?: string[];
}

/** Pages published although extraction failed on them (the user chose "publish anyway"). */
export function partialPages(document: DocumentRecord): number[] {
  const partial = document.metadata?.partial_publication as
    { pages?: number[] } | undefined;
  return Array.isArray(partial?.pages) ? partial.pages : [];
}

/**
 * Opens the active revision's original file (looked up by document ID; the backend never takes a path).
 * A plain link cannot carry the access key, so the file is fetched with it and shown from a blob URL.
 * The tab is opened first, inside the click, so popup blockers allow it.
 */
export async function openRawDocument(docId: string, page?: number | null) {
  const tab = window.open("", "_blank");
  try {
    const response = await apiResponse(
      `/documents/${encodeURIComponent(docId)}/raw`,
    );
    const url = URL.createObjectURL(await response.blob());
    const target = page ? `${url}#page=${page}` : url;
    if (tab) tab.location.href = target;
    else window.location.assign(target);
    setTimeout(() => URL.revokeObjectURL(url), 5 * 60_000);
  } catch (error) {
    tab?.close();
    throw error;
  }
}

export interface DocumentsResponse {
  documents: DocumentRecord[];
  total: number;
}

export function getDocuments() {
  return apiRequest<DocumentsResponse>("/documents");
}

export function deleteDocument(docId: string) {
  return apiRequest<{ doc_id: string; deleted: boolean }>(
    `/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
  );
}

/** Restrict a document to groups of keys (admin); an empty list makes it public again. */
export function setDocumentGroups(docId: string, groups: string[]) {
  return apiRequest<DocumentRecord>(
    `/documents/${encodeURIComponent(docId)}/access`,
    {
      method: "PUT",
      body: JSON.stringify({ groups }),
    },
  );
}

/** "k64, Lop-2 ,," -> ["k64", "lop-2"] */
export function parseGroups(value: string): string[] {
  return Array.from(
    new Set(
      value
        .split(",")
        .map((part) => part.trim().toLowerCase())
        .filter(Boolean),
    ),
  );
}
