/**
 * LMDD Web UI — Type Definitions
 *
 * This barrel module re-exports all types from the individual domain modules
 * and defines shared system-wide interfaces.
 */

// ─── Domain type re-exports ────────────────────────────────────────
export * from './models';
export * from './inference';
export * from './training';
export * from './benchmark';
export * from './jobs';
export * from './datasets';
export * from './auth';
export * from './settings';
export * from './api';

// ─── Shared system types ───────────────────────────────────────────

/** Overall health snapshot of the backend system and its resources. */
export interface SystemHealth {
  /** GPU memory currently in use (in bytes) */
  gpuMemoryUsed: number;
  /** Total available GPU memory (in bytes) */
  gpuMemoryTotal: number;
  /** Number of jobs waiting in the execution queue */
  queueDepth: number;
  /** API server uptime in seconds */
  apiUptime: number;
  /** Number of jobs currently executing */
  activeJobs: number;
  /** Number of models currently loaded in memory */
  modelsLoaded: number;
  /** Aggregated system health status */
  status: 'healthy' | 'degraded' | 'error';
}

/** A single entry in the system-wide activity feed. */
export interface ActivityEntry {
  /** Unique activity entry identifier */
  id: string;
  /** Category of activity (e.g., 'model', 'training', 'benchmark', 'system') */
  type: string;
  /** Human-readable activity description */
  message: string;
  /** ISO-8601 timestamp of when the activity occurred */
  timestamp: string;
  /** Optional related resource status at the time of the activity */
  status?: string;
}
