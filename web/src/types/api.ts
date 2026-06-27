/** Standard API response wrapper for all backend endpoints. */
export interface ApiResponse<T> {
  /** The response payload */
  data: T;
  /** Human-readable error message (present only on failure) */
  error?: string;
  /** Optional informational message (e.g., 'Model loaded successfully') */
  message?: string;
}

/** Paginated API response for list endpoints. */
export interface PaginatedResponse<T> {
  /** Array of items for the current page */
  data: T[];
  /** Total number of items across all pages */
  total: number;
  /** Current page number (1-indexed) */
  page: number;
  /** Maximum items per page */
  pageSize: number;
  /** Total number of pages available */
  totalPages: number;
}

/** Structured error object returned by the API. */
export interface ApiError {
  /** Machine-readable error code (e.g., 'MODEL_NOT_FOUND', 'UNAUTHORIZED') */
  code: string;
  /** Human-readable error description */
  message: string;
  /** Additional error context or validation errors */
  details?: unknown;
}

/** Query parameters for paginated and sorted list requests. */
export interface PaginationParams {
  /** Page number to retrieve (1-indexed, default: 1) */
  page?: number;
  /** Number of items per page (default: backend-configured) */
  pageSize?: number;
  /** Field name to sort results by */
  sortBy?: string;
  /** Sort direction */
  sortOrder?: 'asc' | 'desc';
  /** Free-text search filter applied to relevant fields */
  search?: string;
}
