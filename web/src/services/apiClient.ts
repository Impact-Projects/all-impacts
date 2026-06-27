export class ApiError extends Error {
  public readonly status: number;
  public readonly statusText: string;
  public readonly body: unknown;

  constructor(status: number, statusText: string, body: unknown) {
    super(`API Error ${status}: ${statusText}`);
    this.name = 'ApiError';
    this.status = status;
    this.statusText = statusText;
    this.body = body;
  }
}

export interface RequestInterceptor {
  (config: RequestInit & { url: string }): RequestInit & { url: string };
}

export interface ResponseInterceptor {
  <T>(response: Response, data: T): T | Promise<T>;
}

export interface ApiClientConfig {
  baseUrl: string;
  getToken?: () => string | null;
  requestInterceptors?: RequestInterceptor[];
  responseInterceptors?: ResponseInterceptor[];
}

export class ApiClient {
  private readonly baseUrl: string;
  private readonly getToken: () => string | null;
  private readonly requestInterceptors: RequestInterceptor[];
  private readonly responseInterceptors: ResponseInterceptor[];

  constructor(config: ApiClientConfig) {
    this.baseUrl = config.baseUrl.replace(/\/+$/, '');
    this.getToken = config.getToken ?? (() => null);
    this.requestInterceptors = config.requestInterceptors ?? [];
    this.responseInterceptors = config.responseInterceptors ?? [];
  }

  private buildUrl(path: string, params?: Record<string, string | number | boolean | undefined>): string {
    const url = new URL(`${this.baseUrl}${path.startsWith('/') ? path : `/${path}`}`);
    if (params) {
      Object.entries(params).forEach(([key, value]) => {
        if (value !== undefined && value !== null) {
          url.searchParams.append(key, String(value));
        }
      });
    }
    return url.toString();
  }

  private async request<T>(
    method: string,
    path: string,
    body?: unknown,
    params?: Record<string, string | number | boolean | undefined>,
    signal?: AbortSignal,
    retries = 3,
  ): Promise<T> {
    let url = this.buildUrl(path, params);
    let headers: Record<string, string> = {};

    if (body !== undefined && !(body instanceof FormData)) {
      headers['Content-Type'] = 'application/json';
    }

    const token = this.getToken();
    if (token) {
      headers['Authorization'] = `Bearer ${token}`;
    }

    let config: RequestInit & { url: string } = {
      url,
      method,
      headers,
      body:
        body instanceof FormData
          ? body
          : body !== undefined
            ? JSON.stringify(body)
            : undefined,
      signal,
    };

    for (const interceptor of this.requestInterceptors) {
      config = interceptor(config);
    }

    const lastError = new Error();

    for (let attempt = 0; attempt < retries; attempt++) {
      try {
        const response = await fetch(config.url, {
          method: config.method,
          headers: config.headers as Record<string, string>,
          body: config.body,
          signal: config.signal,
        });

        if (response.status === 204) {
          return undefined as T;
        }

        const contentType = response.headers.get('content-type') ?? '';
        let data: unknown;

        if (contentType.includes('application/json')) {
          data = await response.json();
        } else if (contentType.includes('text/')) {
          data = await response.text();
        } else {
          data = await response.blob();
        }

        if (!response.ok) {
          throw new ApiError(response.status, response.statusText, data);
        }

        let result = data as T;
        for (const interceptor of this.responseInterceptors) {
          result = await interceptor(response, result);
        }

        return result;
      } catch (err) {
        if (err instanceof ApiError) {
          throw err;
        }

        if (signal?.aborted) {
          throw new DOMException('Request aborted', 'AbortError');
        }

        if (attempt === retries - 1) {
          throw err;
        }

        const delay = Math.min(1000 * Math.pow(2, attempt) + Math.random() * 1000, 10000);
        await new Promise((resolve) => setTimeout(resolve, delay));
      }
    }

    throw lastError;
  }

  get<T>(
    path: string,
    params?: Record<string, string | number | boolean | undefined>,
    signal?: AbortSignal,
  ): Promise<T> {
    return this.request<T>('GET', path, undefined, params, signal);
  }

  post<T>(
    path: string,
    body?: unknown,
    params?: Record<string, string | number | boolean | undefined>,
    signal?: AbortSignal,
  ): Promise<T> {
    return this.request<T>('POST', path, body, params, signal);
  }

  put<T>(
    path: string,
    body?: unknown,
    params?: Record<string, string | number | boolean | undefined>,
    signal?: AbortSignal,
  ): Promise<T> {
    return this.request<T>('PUT', path, body, params, signal);
  }

  delete<T>(
    path: string,
    params?: Record<string, string | number | boolean | undefined>,
    signal?: AbortSignal,
  ): Promise<T> {
    return this.request<T>('DELETE', path, undefined, params, signal);
  }

  withAbort(): { client: ApiClient; signal: AbortSignal; abort: () => void } {
    const controller = new AbortController();
    const wrapped = new Proxy(this, {
      get: (target, prop) => {
        if (prop === 'get' || prop === 'post' || prop === 'put' || prop === 'delete') {
          return (path: string, ...args: unknown[]) => {
            const original = target[prop as keyof ApiClient] as (...a: unknown[]) => Promise<unknown>;
            return original.call(target, path, ...args, controller.signal);
          };
        }
        return (target as Record<string | symbol, unknown>)[prop];
      },
    });
    return { client: wrapped as unknown as ApiClient, signal: controller.signal, abort: () => controller.abort() };
  }
}

const defaultClient = new ApiClient({
  baseUrl: 'http://localhost:8080/api/v1',
  getToken: () => {
    try {
      return localStorage.getItem('lmdd_token');
    } catch {
      return null;
    }
  },
});

export { defaultClient as apiClient };
export default ApiClient;
