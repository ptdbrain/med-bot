"use client";

import {
  BarChart3,
  Database,
  FileStack,
  LogOut,
  Menu,
  MessageSquareText,
  Microscope,
  Settings,
  Upload,
  X,
} from "lucide-react";
import { useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";

import { BackendStatus } from "@/components/backend-status";
import { useAuthSession } from "@/lib/auth/session";

const navigation = [
  { href: "/chat", label: "Chat", icon: MessageSquareText },
  { href: "/agent", label: "Agent học tập", icon: Microscope },
  { href: "/documents", label: "Kho tài liệu", icon: FileStack },
  { href: "/ingest", label: "Ingest dữ liệu", icon: Upload, admin: true },
  { href: "/evaluation", label: "Đánh giá RAG", icon: BarChart3, admin: true },
  { href: "/settings", label: "Cài đặt", icon: Settings },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const queryClient = useQueryClient();
  const me = useAuthSession((state) => state.me);
  const signOut = useAuthSession((state) => state.signOut);
  const isAdmin = me?.role === "admin";
  const links = navigation.filter((item) => !item.admin || isAdmin);

  return (
    <div className="app-frame">
      <aside
        className={`primary-nav ${mobileOpen ? "primary-nav--open" : ""}`}
        aria-label="Điều hướng chính"
      >
        <div className="brand-row">
          <div className="brand-mark" aria-hidden="true">
            <Microscope size={19} />
          </div>
          <div className="brand-copy">
            <strong>MedTutor</strong>
            <span>Research Workspace</span>
          </div>
          <button
            className="icon-button nav-close"
            type="button"
            onClick={() => setMobileOpen(false)}
            aria-label="Đóng điều hướng"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="nav-links">
          {links.map((item) => {
            const Icon = item.icon;
            const active = pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={`nav-link ${active ? "nav-link--active" : ""}`}
                aria-current={active ? "page" : undefined}
                title={item.label}
              >
                <Icon size={18} aria-hidden="true" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="nav-context">
          <div className="context-label">Corpus hiện tại</div>
          <div className="context-value">
            <Database size={15} aria-hidden="true" />
            <span>MedTutor Library</span>
          </div>
          <BackendStatus />
          {me?.auth === "api_key" && (
            <div className="session-row">
              <span title={me.key_id}>
                {me.key_id} · {isAdmin ? "Quản trị" : "Người học"}
              </span>
              <button
                className="icon-button"
                type="button"
                aria-label="Đăng xuất"
                title="Đăng xuất"
                onClick={() => {
                  signOut();
                  queryClient.clear(); // nothing of this session's data stays in memory for the next key
                }}
              >
                <LogOut size={16} aria-hidden="true" />
              </button>
            </div>
          )}
        </div>
      </aside>

      {mobileOpen && (
        <button
          className="nav-scrim"
          type="button"
          aria-label="Đóng điều hướng"
          onClick={() => setMobileOpen(false)}
        />
      )}

      <div className="app-main">
        <header className="mobile-bar">
          <button
            className="icon-button"
            type="button"
            onClick={() => setMobileOpen(true)}
            aria-label="Mở điều hướng"
          >
            <Menu size={19} />
          </button>
          <div className="mobile-brand">
            <Microscope size={18} aria-hidden="true" />
            <span>MedTutor</span>
          </div>
          <BackendStatus compact />
        </header>
        {children}
      </div>
    </div>
  );
}
