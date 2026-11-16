"use client";

import { useQuery } from "@tanstack/react-query";
import { KeyRound, LoaderCircle, ServerCrash } from "lucide-react";
import { useState } from "react";

import { getMe } from "@/lib/api/auth";
import { ApiError } from "@/lib/api/client";
import { useAuthSession } from "@/lib/auth/session";

/**
 * Shows the app once the backend accepts the request: immediately when it needs no key, otherwise after a
 * valid key was entered. A backend that cannot be reached is reported as such, never as a wrong key.
 */
export function AccessGate({ children }: { children: React.ReactNode }) {
  const apiKey = useAuthSession((state) => state.apiKey);
  const setApiKey = useAuthSession((state) => state.setApiKey);
  const [draft, setDraft] = useState("");
  const [attempted, setAttempted] = useState(false);
  const me = useQuery({
    queryKey: ["me", apiKey],
    queryFn: getMe,
    retry: false,
  });

  if (me.isSuccess) return <>{children}</>;

  if (me.isPending) {
    return (
      <main className="access-gate" aria-live="polite">
        <div className="access-panel" role="status">
          <LoaderCircle className="spin" size={20} aria-hidden="true" />
          <span>Đang kiểm tra quyền truy cập</span>
        </div>
      </main>
    );
  }

  const refused = me.error instanceof ApiError && me.error.status === 401;
  if (!refused) {
    return (
      <main className="access-gate">
        <div className="access-panel">
          <ServerCrash size={22} aria-hidden="true" />
          <h1>Không thể kết nối</h1>
          <p className="inline-error" role="alert">
            Không thể kết nối tới máy chủ. Hãy thử lại sau ít phút.
          </p>
          <button className="button" type="button" onClick={() => me.refetch()}>
            Thử lại
          </button>
        </div>
      </main>
    );
  }

  return (
    <main className="access-gate">
      <form
        className="access-panel"
        onSubmit={(event) => {
          event.preventDefault();
          const key = draft.trim();
          if (!key) return;
          setAttempted(true);
          setApiKey(key);
        }}
      >
        <KeyRound size={22} aria-hidden="true" />
        <h1>Truy cập MedTutor</h1>
        <p>
          Nhập khóa truy cập do quản trị viên cấp. Khóa chỉ được lưu trong tab này và mất khi bạn đóng tab.
        </p>
        <label className="field">
          <span>Khóa truy cập</span>
          <input
            type="password"
            autoComplete="off"
            spellCheck={false}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
          />
        </label>
        {attempted && !apiKey && (
          <p className="inline-error" role="alert">
            Khóa không hợp lệ hoặc đã bị thu hồi.
          </p>
        )}
        <button className="button button--primary" type="submit">
          Vào hệ thống
        </button>
      </form>
    </main>
  );
}
