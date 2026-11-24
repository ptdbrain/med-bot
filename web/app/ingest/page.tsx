"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  CheckCircle2,
  FileText,
  FileUp,
  ImageIcon,
  Link2,
  LoaderCircle,
  Mic2,
  Video,
} from "lucide-react";
import { FormEvent, useCallback, useEffect, useRef, useState } from "react";

import { ExtractionSummary } from "@/features/ingest/extraction-summary";
import { IngestJobPanel, RecentJobs } from "@/features/ingest/ingest-status";
import {
  cancelIngestJob,
  getIngestJob,
  ingestUrl,
  type IngestJob,
  type IngestResult,
  isJobFinished,
  listIngestJobs,
  retryIngestJob,
  submitIngestJob,
} from "@/lib/api/ingest";

type SourceKind = "document" | "url" | "image" | "audio" | "video";

const sourceTypes: Array<{
  kind: SourceKind;
  icon: typeof FileUp;
  title: string;
  description: string;
  accept?: string;
}> = [
  {
    kind: "document",
    icon: FileUp,
    title: "Tệp tài liệu",
    description: "PDF, DOCX, Markdown, HTML hoặc văn bản.",
    accept: ".txt,.md,.pdf,.docx,.html,.htm",
  },
  {
    kind: "url",
    icon: Link2,
    title: "URL công khai",
    description: "Thu thập một trang HTML dùng cho học tập.",
  },
  {
    kind: "image",
    icon: ImageIcon,
    title: "Ảnh học tập",
    description: "OCR và caption ảnh PNG hoặc JPEG.",
    accept: ".png,.jpg,.jpeg",
  },
  {
    kind: "audio",
    icon: Mic2,
    title: "Bài giảng âm thanh",
    description: "Chuyển transcript thành tài liệu có thể tìm kiếm.",
    accept: ".wav,.mp3,.m4a,.ogg",
  },
  {
    kind: "video",
    icon: Video,
    title: "Video bài giảng",
    description: "Trích transcript để đưa nội dung video vào RAG.",
    accept: ".mp4,.mov,.mkv,.webm",
  },
];

export default function IngestPage() {
  const queryClient = useQueryClient();
  const [kind, setKind] = useState<SourceKind>("document");
  const [file, setFile] = useState<File | null>(null);
  const [groups, setGroups] = useState("");
  const [url, setUrl] = useState("");
  const [activeJobId, setActiveJobId] = useState<string | null>(null);

  const refreshLibrary = useCallback(
    () =>
      Promise.all([
        queryClient.invalidateQueries({ queryKey: ["documents"] }),
        queryClient.invalidateQueries({ queryKey: ["health"] }),
      ]),
    [queryClient],
  );

  // URLs stay synchronous (bounded fetch); files go through the job queue.
  const urlIngest = useMutation({
    mutationFn: (): Promise<IngestResult> => ingestUrl(url.trim()),
    onSuccess: refreshLibrary,
  });
  const submission = useMutation({
    mutationFn: () => {
      if (!file || kind === "url")
        throw new Error("Hãy chọn một tệp trước khi ingest.");
      return submitIngestJob(file, kind, { groups });
    },
    onSuccess: async (created) => {
      setActiveJobId(created.job_id);
      await queryClient.invalidateQueries({ queryKey: ["ingest-jobs"] });
    },
  });

  const activeJob = useQuery({
    queryKey: ["ingest-job", activeJobId],
    queryFn: () => getIngestJob(activeJobId!),
    enabled: activeJobId !== null,
    refetchInterval: (query) => {
      const data = query.state.data as IngestJob | undefined;
      return data && isJobFinished(data) ? false : 1000;
    },
  });
  const recentJobs = useQuery({
    queryKey: ["ingest-jobs"],
    queryFn: () => listIngestJobs(8),
    refetchInterval: (query) => {
      const jobs =
        (query.state.data as { jobs: IngestJob[] } | undefined)?.jobs ?? [];
      return jobs.some((job) => !isJobFinished(job)) ? 3000 : false;
    },
  });

  const jobAction = useMutation({
    mutationFn: ({
      action,
      jobId,
    }: {
      action: "cancel" | "retry" | "publish";
      jobId: string;
    }) =>
      action === "cancel"
        ? cancelIngestJob(jobId)
        : retryIngestJob(
            jobId,
            action === "publish" ? { allowPartial: true } : {},
          ),
    onSuccess: async (job) => {
      queryClient.setQueryData(["ingest-job", job.job_id], job);
      await queryClient.invalidateQueries({ queryKey: ["ingest-jobs"] });
    },
  });

  // When the watched job publishes, the library and health counts change.
  const finishedStatus = useRef<string | null>(null);
  const job = activeJob.data;
  useEffect(() => {
    if (
      !job ||
      !isJobFinished(job) ||
      finishedStatus.current === `${job.job_id}:${job.status}`
    )
      return;
    finishedStatus.current = `${job.job_id}:${job.status}`;
    void queryClient.invalidateQueries({ queryKey: ["ingest-jobs"] });
    if (job.status === "completed") void refreshLibrary();
  }, [job, queryClient, refreshLibrary]);

  const selected = sourceTypes.find((source) => source.kind === kind)!;
  const pending = kind === "url" ? urlIngest.isPending : submission.isPending;
  const error = kind === "url" ? urlIngest.error : submission.error;
  const running = job !== undefined && !isJobFinished(job);

  function selectKind(nextKind: SourceKind) {
    setKind(nextKind);
    setFile(null);
    setUrl("");
    urlIngest.reset();
    submission.reset();
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (kind === "url") {
      if (url.trim()) urlIngest.mutate();
      return;
    }
    if (file) submission.mutate();
  }

  const stepActive = [
    true,
    kind === "url"
      ? Boolean(url.trim())
      : Boolean(file) || activeJobId !== null,
    running || job?.status === "completed" || urlIngest.isSuccess,
    job?.status === "completed" || urlIngest.isSuccess,
  ];

  return (
    <main className="workspace-page">
      <header className="page-header">
        <div>
          <div className="eyebrow">Data pipeline</div>
          <h1>Ingest dữ liệu</h1>
          <p>Đưa nguồn học tập vào kho, kèm metadata và chỉ mục truy hồi.</p>
        </div>
      </header>

      <ol className="stepper" aria-label="Quy trình ingest">
        {["Nguồn", "Tệp hoặc URL", "Xử lý", "Lập chỉ mục"].map(
          (step, index) => (
            <li
              key={step}
              className={stepActive[index] ? "stepper__item--active" : ""}
            >
              <span>{index + 1}</span>
              {step}
            </li>
          ),
        )}
      </ol>

      <section className="source-picker" aria-labelledby="source-heading">
        <div className="section-heading">
          <div className="eyebrow">Chọn nguồn</div>
          <h2 id="source-heading">Dữ liệu cần lập chỉ mục</h2>
        </div>
        <div className="source-options">
          {sourceTypes.map(
            ({ kind: sourceKind, icon: Icon, title, description }) => (
              <button
                key={sourceKind}
                className={`source-option ${
                  kind === sourceKind ? "source-option--active" : ""
                }`}
                type="button"
                onClick={() => selectKind(sourceKind)}
                aria-pressed={kind === sourceKind}
              >
                <Icon size={20} aria-hidden="true" />
                <span>
                  <strong>{title}</strong>
                  <small>{description}</small>
                </span>
              </button>
            ),
          )}
        </div>

        <form className="ingest-form" onSubmit={handleSubmit}>
          {kind === "url" ? (
            <label className="field">
              URL công khai
              <input
                type="url"
                value={url}
                onChange={(event) => setUrl(event.target.value)}
                placeholder="https://example.org/guideline"
                required
              />
            </label>
          ) : (
            <label className="file-drop">
              <selected.icon size={22} aria-hidden="true" />
              <span>
                <strong>{file?.name ?? selected.title}</strong>
                <small>
                  {file
                    ? `${(file.size / 1024).toFixed(1)} KB`
                    : `Chọn tệp tối đa 15 MB (${selected.accept})`}
                </small>
              </span>
              <input
                type="file"
                accept={selected.accept}
                onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                required
              />
            </label>
          )}

          {kind !== "url" && (
            <label className="field">
              Nhóm được xem (tùy chọn)
              <input
                type="text"
                value={groups}
                onChange={(event) => setGroups(event.target.value)}
                placeholder="k64, lop-hoa-sinh"
                pattern="[A-Za-z0-9._,\s-]*"
                aria-describedby="groups-hint"
              />
              <small id="groups-hint">
                Để trống: mọi khóa đều xem được. Có nhóm: chỉ khóa thuộc nhóm đó
                và quản trị viên.
              </small>
            </label>
          )}

          <button
            className="button button--primary"
            type="submit"
            disabled={pending || (kind === "url" ? !url.trim() : !file)}
          >
            {pending ? (
              <LoaderCircle className="spin" size={16} aria-hidden="true" />
            ) : (
              <FileText size={16} aria-hidden="true" />
            )}
            {pending
              ? kind === "url"
                ? "Đang xử lý"
                : "Đang tải lên"
              : kind === "url"
                ? "Ingest và lập chỉ mục"
                : "Tải lên và xử lý"}
          </button>
        </form>

        {kind !== "url" && (
          <p className="ingest-hint">
            Tệp được xử lý nền; có thể rời trang và quay lại xem tiến độ trong
            mục Job gần đây.
          </p>
        )}

        {error && (
          <div className="inline-error ingest-feedback" role="alert">
            {error.message}
          </div>
        )}

        {kind === "url" && urlIngest.isSuccess && (
          <div className="ingest-success" aria-live="polite">
            <CheckCircle2 size={19} aria-hidden="true" />
            <div>
              <strong>{urlIngest.data.title}</strong>
              <span>
                {urlIngest.data.chunks_added} chunks,{" "}
                {urlIngest.data.source_type.toUpperCase()}
              </span>
              <code>{urlIngest.data.doc_id}</code>
              {urlIngest.data.extraction && (
                <ExtractionSummary summary={urlIngest.data.extraction} />
              )}
            </div>
          </div>
        )}

        {job && (
          <IngestJobPanel
            job={job}
            busy={jobAction.isPending}
            onCancel={() =>
              jobAction.mutate({ action: "cancel", jobId: job.job_id })
            }
            onRetry={() =>
              jobAction.mutate({ action: "retry", jobId: job.job_id })
            }
            onPublishAnyway={() =>
              jobAction.mutate({ action: "publish", jobId: job.job_id })
            }
          />
        )}
        {activeJob.isError && (
          <div className="inline-error ingest-feedback" role="alert">
            {activeJob.error.message}
          </div>
        )}
        {jobAction.isError && (
          <div className="inline-error ingest-feedback" role="alert">
            {jobAction.error.message}
          </div>
        )}
      </section>

      <RecentJobs
        jobs={recentJobs.data?.jobs ?? []}
        activeId={activeJobId}
        onSelect={setActiveJobId}
      />
    </main>
  );
}
