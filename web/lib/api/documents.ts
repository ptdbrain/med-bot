import { API_BASE_URL, apiRequest } from "@/lib/api/client";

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
}

/** Pages published although extraction failed on them (the user chose "publish anyway"). */
export function partialPages(document: DocumentRecord): number[] {
  const partial = document.metadata?.partial_publication as { pages?: number[] } | undefined;
  return Array.isArray(partial?.pages) ? partial.pages : [];
}

/** The active revision's original file, served by document ID (the backend never takes a path). */
export function rawDocumentUrl(docId: string, page?: number | null) {
  const url = `${API_BASE_URL}/documents/${encodeURIComponent(docId)}/raw`;
  return page ? `${url}#page=${page}` : url;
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
