import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { api } from './api';
import type { PhoneInbox } from './types';
import { useCapabilities } from './useCapabilities';

/** What the phone sent. Only re-read while the desktop is looking for the
 * phone; nothing can arrive otherwise. Not for admin: it has no account,
 * so no phone queue. */
export function usePhoneInbox() {
  const { has } = useCapabilities();
  const users = useQuery({ queryKey: ['users'], queryFn: () => api.listUsers() });
  const admin = users.data?.some((u) => u.is_active && u.is_admin) ?? false;
  return useQuery({
    queryKey: ['phoneInbox'],
    queryFn: api.phoneInbox,
    enabled: has('phone_inbox') && !!users.data && !admin,
    retry: false,
    refetchInterval: (q) => (q.state.data?.looking ? 2000 : false),
  });
}

const UNTOUCHED = ['phoneInbox', 'users', 'syncConfig', 'accountMe'];

export function useDecide(onDone?: () => void) {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: api.phoneDecide,
    onSuccess: ({ inbox, added }) => {
      queryClient.setQueryData<PhoneInbox>(['phoneInbox'], inbox);
      // It may have gone into any profile, including the open one.
      if (added) queryClient.invalidateQueries({ predicate: (q) => !UNTOUCHED.includes(String(q.queryKey[0])) });
      onDone?.();
    },
  });
}
