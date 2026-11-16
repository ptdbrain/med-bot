import { apiRequest } from "@/lib/api/client";
import { useAuthSession, type Me } from "@/lib/auth/session";

/** Who the current key belongs to. Also stores the answer, so the shell can hide pages the role cannot use. */
export async function getMe(): Promise<Me> {
  const me = await apiRequest<Me>("/auth/me");
  useAuthSession.getState().setMe(me);
  return me;
}
