import { QueryClient } from '@tanstack/react-query'

/**
 * App-wide react-query client. A single cache is shared across every route
 * (home features, projects, editor) so data isn't siloed per layout subtree.
 * Retries and window-focus refetches are off — the backend is local and we
 * poll explicitly where freshness matters.
 *
 * `networkMode: 'always'`: the backend is on this computer or on the LAN, so a request must not
 * wait for the internet. That mode turns off the refetch on reconnect, which Remote needs.
 */
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: false,
      refetchOnWindowFocus: false,
      refetchOnReconnect: true,
      networkMode: 'always',
    },
    mutations: { retry: false, networkMode: 'always' },
  },
})
