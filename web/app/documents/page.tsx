"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  BookOpen,
  ExternalLink,
  FileStack,
  LoaderCircle,
  Search,
  Trash2,
} from "lucide-react";
import { useMemo, useState } from "react";

import {
  deleteDocument,
  getDocuments,
  partialPages,
  type DocumentRecord,
} from "@/lib/api/documents";
import { ingestSampleCorpus } from "@/lib/api/ingest";
import { useAuthSession } from "@/lib/auth/session";
import { useOpenRaw } from "@/lib/use-open-raw";

function DocumentRow({
  document,
  deleting,
  confirmDelete,
  canDelete,
  canOpen,
  onOpen,
  onDelete,
  onCancel,
}: {
  document: DocumentRecord;
  deleting: boolean;
  confirmDelete: boolean;
  canDelete: boolean;
  canOpen: boolean;
  onOpen: () => void;
  onDelete: () => void;
  onCancel: () => void;
}) {
  const missing = partialPages(document);
  return (
    <div className="data-row">
      <div className="document-name">
        <FileStack size={17} aria-hidden="true" />
        <span>
          <strong>{document.title}</strong>
          <small>{document.source_path}</small>
          {missing.length > 0 && (
            <small className="document-warning">
              <AlertTriangle size={13} aria-hidden="true" />
              Xuất bản dù thiếu trang {missing.join(", ")}
            </small>
          )}
        </span>
      </div>
      <span className="type-badge">{document.source_type.toUpperCase()}</span>
      <span>{document.chunks_count}</span>
      <div className="row-actions">
        {confirmDelete ? (
          <>
            <button
              className="button button--danger"
              type="button"
              onClick={onDelete}
              disabled={deleting}
            >
              {deleting ? (
                <LoaderCircle className="spin" size={14} />
              ) : (
                "Xóa"
              )}
            </button>
            <button className="button" type="button" onClick={onCancel}>
              Hủy
            </button>
          </>
        ) : (
          <>
            {canOpen && (
              <button
                className="icon-button"
                type="button"
                onClick={onOpen}
                aria-label={`Mở tệp gốc ${document.title}`}
                title="Mở tệp gốc"
              >
                <ExternalLink size={16} aria-hidden="true" />
              </button>
            )}
            {canDelete && (
              <button
                className="icon-button"
                type="button"
                onClick={onDelete}
                aria-label={`Xóa ${document.title}`}
                title="Xóa tài liệu"
              >
                <Trash2 size={16} />
              </button>
            )}
          </>
        )}
      </div>
    </div>
  );
}

export default function DocumentsPage() {
  const queryClient = useQueryClient();
  const me = useAuthSession((state) => state.me);
  const isAdmin = me?.role === "admin";
  const raw = useOpenRaw();
  const [query, setQuery] = useState("");
  const [pendingDelete, setPendingDelete] = useState<string | null>(null);
  const sample = useMutation({ mutationFn: ingestSampleCorpus });
  const documents = useQuery({
    queryKey: ["documents"],
    queryFn: getDocuments,
    // After queueing the sample corpus, poll until the first documents are published.
    refetchInterval: (query) =>
      sample.isSuccess && !(query.state.data?.total ?? 0) ? 1500 : false,
  });
  const deletion = useMutation({
    mutationFn: deleteDocument,
    onSuccess: async () => {
      setPendingDelete(null);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["documents"] }),
        queryClient.invalidateQueries({ queryKey: ["health"] }),
      ]);
    },
  });

  const filtered = useMemo(() => {
    const term = query.trim().toLocaleLowerCase("vi");
    const rows = documents.data?.documents ?? [];
    if (!term) return rows;
    return rows.filter((document) =>
      [document.title, document.source_path, document.source_type]
        .join(" ")
        .toLocaleLowerCase("vi")
        .includes(term),
    );
  }, [documents.data, query]);

  return (
    <main className="workspace-page">
      <header className="page-header page-header--row">
        <div>
          <div className="eyebrow">Nguồn tri thức</div>
          <h1>Kho tài liệu</h1>
          <p>{documents.data?.total ?? 0} tài liệu được phép dùng làm bằng chứng.</p>
        </div>
        {isAdmin && (
          <a className="button button--primary" href="/ingest">
            Thêm tài liệu
          </a>
        )}
      </header>

      <div className="table-toolbar">
        <label className="search-field">
          <Search size={16} aria-hidden="true" />
          <span className="sr-only">Tìm tài liệu</span>
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Tìm theo tiêu đề, đường dẫn hoặc loại"
          />
        </label>
      </div>

      {raw.error && (
        <div className="inline-error table-error" role="alert">
          <AlertTriangle size={16} />
          {raw.error}
        </div>
      )}

      {deletion.isError && (
        <div className="inline-error table-error" role="alert">
          <AlertTriangle size={16} />
          {deletion.error.message}
        </div>
      )}

      <section className="data-region" aria-label="Danh sách tài liệu">
        <div className="data-header">
          <span>Tài liệu</span>
          <span>Loại</span>
          <span>Chunks</span>
          <span>Thao tác</span>
        </div>

        {documents.isPending ? (
          <div className="table-loading" aria-live="polite">
            <LoaderCircle className="spin" size={20} />
            Đang tải kho tài liệu
          </div>
        ) : documents.isError ? (
          <div className="empty-table">
            <AlertTriangle size={24} aria-hidden="true" />
            <h2>Không tải được kho tài liệu</h2>
            <p>{documents.error.message}</p>
          </div>
        ) : filtered.length === 0 ? (
          <div className="empty-table">
            <FileStack size={24} aria-hidden="true" />
            <h2>{query ? "Không có kết quả phù hợp" : "Kho tài liệu đang trống"}</h2>
            <p>
              {query
                ? "Thử từ khóa khác hoặc xóa bộ lọc hiện tại."
                : isAdmin
                  ? "Ingest tài liệu học tập để bắt đầu truy hồi có dẫn nguồn, hoặc nạp bộ tài liệu mẫu (nội dung giả lập dùng để thử)."
                  : "Quản trị viên chưa nạp tài liệu nào."}
            </p>
            {!query && isAdmin && (
              <div className="empty-actions">
                <button
                  className="button"
                  type="button"
                  onClick={() => sample.mutate()}
                  disabled={sample.isPending || sample.isSuccess}
                >
                  {sample.isPending ? (
                    <LoaderCircle className="spin" size={16} aria-hidden="true" />
                  ) : (
                    <BookOpen size={16} aria-hidden="true" />
                  )}
                  Nạp bộ tài liệu mẫu
                </button>
                <a className="button button--primary" href="/ingest">
                  Thêm tài liệu
                </a>
              </div>
            )}
            {sample.isSuccess && (
              <p role="status">
                Đã xếp {sample.data.jobs.length} tệp mẫu vào hàng đợi; tài liệu sẽ xuất hiện khi xử lý xong.
                Theo dõi tại <a href="/ingest">trang Ingest</a>.
              </p>
            )}
            {sample.isError && (
              <p className="inline-error" role="alert">
                {sample.error.message}
              </p>
            )}
          </div>
        ) : (
          filtered.map((document) => (
            <DocumentRow
              key={document.doc_id}
              document={document}
              confirmDelete={pendingDelete === document.doc_id}
              deleting={
                deletion.isPending && deletion.variables === document.doc_id
              }
              canDelete={isAdmin}
              canOpen={me?.can_download_original ?? false}
              onOpen={() => raw.open(document.doc_id)}
              onDelete={() => {
                if (pendingDelete === document.doc_id) {
                  deletion.mutate(document.doc_id);
                } else {
                  setPendingDelete(document.doc_id);
                }
              }}
              onCancel={() => setPendingDelete(null)}
            />
          ))
        )}
      </section>
    </main>
  );
}
