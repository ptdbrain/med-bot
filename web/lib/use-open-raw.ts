"use client";

import { useCallback, useState } from "react";

import { openRawDocument } from "@/lib/api/documents";

/** Opens an original file with the access key; `error` holds the server's message when it refuses. */
export function useOpenRaw() {
  const [error, setError] = useState<string | null>(null);
  const open = useCallback((docId: string, page?: number | null) => {
    setError(null);
    openRawDocument(docId, page).catch((reason: unknown) =>
      setError(
        reason instanceof Error ? reason.message : "Không mở được tệp gốc.",
      ),
    );
  }, []);
  return { open, error };
}
