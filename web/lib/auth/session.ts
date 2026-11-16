import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";

export interface Me {
  key_id: string;
  role: "user" | "admin";
  auth: "off" | "api_key";
  can_download_original: boolean;
}

interface AuthSession {
  apiKey: string | null;
  me: Me | null;
  setApiKey: (key: string) => void;
  setMe: (me: Me) => void;
  /** The server refused the key (revoked or wrong): forget it so the access form shows again. */
  reject: () => void;
  signOut: () => void;
}

/**
 * The key lives in sessionStorage only: it is gone when the tab closes and is never sent to any
 * origin but the API's. `me` is re-read from the server on every load and is not stored.
 */
export const useAuthSession = create<AuthSession>()(
  persist(
    (set) => ({
      apiKey: null,
      me: null,
      setApiKey: (apiKey) => set({ apiKey }),
      setMe: (me) => set({ me }),
      reject: () => set({ apiKey: null, me: null }),
      signOut: () => set({ apiKey: null, me: null }),
    }),
    {
      name: "medtutor-session",
      storage: createJSONStorage(() => sessionStorage),
      partialize: ({ apiKey }) => ({ apiKey }),
    },
  ),
);
