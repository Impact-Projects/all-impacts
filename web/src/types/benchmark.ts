/** Standard benchmark types supported by the evaluation framework. */
export enum BenchmarkType {
  /** Polling-based Object Probing Evaluation for object hallucination */
  POPE = 'pope',
  /** Caption Hallucination Assessment with Image Relevance */
  CHAIR = 'chair',
  /** Multimodal Evaluation (comprehensive suite covering perception, cognition, etc.) */
  MME = 'mme',
  /** User-defined custom benchmark with arbitrary metrics */
  CUSTOM = 'custom',
}

/** Lifecycle status of a benchmark run. */
export enum BenchmarkStatus {
  /** Benchmark is queued and awaiting execution */
  PENDING = 'pending',
  /** Benchmark is actively running */
  RUNNING = 'running',
  /** Benchmark completed successfully */
  COMPLETED = 'completed',
  /** Benchmark terminated with an error */
  FAILED = 'failed',
}

/** A complete benchmark run record with scores and configuration. */
export interface BenchmarkRun {
  /** Unique benchmark run identifier */
  id: string;
  /** Type of benchmark executed */
  type: BenchmarkType;
  /** Human-readable name for this benchmark run */
  name: string;
  /** Foreign key to the model being evaluated */
  modelId: string;
  /** Human-readable model name (denormalized for display) */
  modelName: string;
  /** Current status of the benchmark run */
  status: BenchmarkStatus;
  /** Execution progress as a fraction from 0 to 1 */
  progress: number;
  /** Score results keyed by metric name */
  scores: BenchmarkScores;
  /** Configuration parameters used for this run */
  config: BenchmarkConfig;
  /** ISO-8601 timestamp of when the benchmark started */
  startTime: string;
  /** ISO-8601 timestamp of when the benchmark completed or failed */
  endTime?: string;
  /** Human-readable duration string (e.g., '1m 45s') */
  duration?: string;
}

/** Aggregated score metrics across different evaluation dimensions. */
export interface BenchmarkScores {
  /** Overall accuracy score (0-1) */
  accuracy?: number;
  /** F1 score (harmonic mean of precision and recall) */
  f1Score?: number;
  /** CHAIR metric: ratio of hallucinated objects to total objects (lower is better) */
  chairI?: number;
  /** CHAIR metric: ratio of sentences containing hallucinated objects (lower is better) */
  chairS?: number;
  /** MME metric: existence score */
  existence?: number;
  /** MME metric: count score */
  count?: number;
  /** MME metric: position/spatial reasoning score */
  position?: number;
  /** MME metric: color recognition score */
  color?: number;
  /** Aggregate overall score (methodology depends on benchmark type) */
  overall?: number;
}

/** Configuration parameters for a benchmark evaluation run. */
export interface BenchmarkConfig {
  /** Number of samples to evaluate (subset of the full benchmark) */
  numSamples: number;
  /** Maximum tokens the model may generate per sample */
  maxTokens: number;
  /** Dataset split to evaluate on (e.g., 'val', 'test', 'train') */
  split?: string;
  /** Specific dataset variant to use (e.g., 'coco', 'flickr30k') */
  dataset?: string;
}

/** Payload to initiate a new benchmark evaluation. */
export interface BenchmarkCreateRequest {
  /** Foreign key to the model to evaluate */
  modelId: string;
  /** Type of benchmark to run */
  type: BenchmarkType;
  /** Configuration for the benchmark run */
  config: BenchmarkConfig;
}

/** Result of comparing two or more benchmark runs side by side. */
export interface ComparisonResult {
  /** Unique comparison identifier */
  id: string;
  /** Human-readable label for this comparison */
  name: string;
  /** Benchmark runs included in the comparison */
  runs: BenchmarkRun[];
  /** Per-metric deltas between the first run and each subsequent run */
  delta: Record<string, number>;
}
