/** Categories of background jobs the system can execute. */
export enum JobType {
  /** Model fine-tuning / training job */
  TRAINING = 'training',
  /** Benchmark evaluation job */
  BENCHMARK = 'benchmark',
  /** Model inference (batch) job */
  INFERENCE = 'inference',
  /** Model loading / unloading job */
  LOADING = 'loading',
  /** User-defined or plugin-defined custom job */
  CUSTOM = 'custom',
}

/** Possible states in a job's lifecycle. */
export enum JobStatus {
  /** Job is queued and waiting to start */
  PENDING = 'pending',
  /** Job is actively executing */
  RUNNING = 'running',
  /** Job finished successfully */
  COMPLETED = 'completed',
  /** Job terminated with an unrecoverable error */
  FAILED = 'failed',
  /** Job was cancelled by a user or system operator */
  CANCELLED = 'cancelled',
  /** Job is queued behind other jobs, awaiting available resources */
  QUEUED = 'queued',
}

/** A generic background job record returned by the job queue API. */
export interface Job {
  /** Unique job identifier */
  id: string;
  /** Category of work this job represents */
  type: JobType;
  /** Current lifecycle status */
  status: JobStatus;
  /** Human-readable display name for the job */
  name: string;
  /** Optional longer description of the job's purpose */
  description?: string;
  /** Execution progress as a fraction from 0 to 1 */
  progress: number;
  /** ISO-8601 timestamp of when the job was created */
  created: string;
  /** ISO-8601 timestamp of when execution began */
  started?: string;
  /** ISO-8601 timestamp of when execution finished */
  completed?: string;
  /** Human-readable duration string (e.g., '3m 12s') */
  duration?: string;
  /** Error message or stack trace if the job failed */
  error?: string;
  /** Arbitrary metadata attached to the job (varies by type) */
  metadata?: Record<string, unknown>;
}

/** A structured log line associated with a specific job. */
export interface JobLogEntry {
  /** ISO-8601 timestamp of the log entry */
  timestamp: string;
  /** Log severity level (e.g., 'INFO', 'WARN', 'ERROR') */
  level: string;
  /** Component or module that emitted the log */
  source: string;
  /** Human-readable log message */
  message: string;
}

/** A metric data point collected during job execution for charting. */
export interface JobMetricsPoint {
  /** ISO-8601 timestamp of data collection */
  timestamp: string;
  /** Metric label / series name (e.g., 'gpu_util', 'loss', 'throughput') */
  label: string;
  /** Numeric value of the metric at this point */
  value: number;
}
