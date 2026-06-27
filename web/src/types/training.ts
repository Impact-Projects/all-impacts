import { PluginComponent } from './models';

/** Training strategy / fine-tuning approach. */
export enum TrainingStrategy {
  /** Supervised Fine-Tuning: trains on labeled prompt-response pairs */
  SFT = 'sft',
  /** Direct Preference Optimization: aligns model using preference pairs */
  DPO = 'dpo',
}

/** Current state of a training job. */
export enum TrainingStatus {
  /** Job is queued and awaiting execution */
  PENDING = 'pending',
  /** Job is actively training */
  RUNNING = 'running',
  /** Job completed successfully */
  COMPLETED = 'completed',
  /** Job terminated with an error */
  FAILED = 'failed',
  /** Job was cancelled by the user */
  CANCELLED = 'cancelled',
}

/** Full training job record as returned by the backend API. */
export interface TrainingJob {
  /** Unique training job identifier */
  id: string;
  /** Foreign key to the model being trained */
  modelId: string;
  /** Human-readable name of the model (denormalized for display) */
  modelName: string;
  /** Foreign key to the dataset used for training */
  datasetId: string;
  /** Human-readable name of the dataset (denormalized for display) */
  datasetName: string;
  /** Training strategy employed (SFT or DPO) */
  strategy: TrainingStrategy;
  /** Current job status */
  status: TrainingStatus;
  /** Training progress as a fraction from 0 to 1 */
  progress: number;
  /** Total number of training epochs configured */
  epochs: number;
  /** Current epoch being executed (1-indexed) */
  currentEpoch: number;
  /** Optimizer learning rate */
  learningRate: number;
  /** Rank parameter for LoRA (Low-Rank Adaptation) layers */
  loraRank: number;
  /** Beta parameter for DPO loss (KL-divergence penalty) */
  beta: number;
  /** Current training loss value */
  loss: number;
  /** Current validation loss value (populated when validation split is used) */
  validationLoss?: number;
  /** ISO-8601 timestamp of when training started */
  startTime: string;
  /** ISO-8601 timestamp of when training completed or failed */
  endTime?: string;
  /** Human-readable duration string (e.g., '2h 15m 30s') */
  duration?: string;
  /** Error message if the job failed */
  error?: string;
}

/** Request payload to create a new training job. */
export interface TrainingCreateRequest {
  /** Foreign key to the model to fine-tune */
  modelId: string;
  /** Foreign key to the dataset to train on */
  datasetId: string;
  /** Training strategy (SFT or DPO) */
  strategy: TrainingStrategy;
  /** Optimizer learning rate */
  learningRate: number;
  /** Rank parameter for LoRA layers (controls adapter size) */
  loraRank: number;
  /** Total number of training epochs */
  epochs: number;
  /** Beta parameter for DPO loss. Required when strategy is DPO. */
  beta?: number;
  /** Number of linear warmup steps for the learning rate scheduler */
  warmupSteps?: number;
  /** Fraction of data held out for validation (0-1, e.g., 0.1 = 10%) */
  validationSplit?: number;
}

/** A single data point on the training or validation loss curve. */
export interface LossPoint {
  /** Global training step number */
  step: number;
  /** Epoch number at which this point was recorded */
  epoch: number;
  /** Training loss value at this step */
  loss: number;
  /** Validation loss value at this step (if computed) */
  validationLoss?: number;
}

/** A structured log entry emitted during training. */
export interface LogEntry {
  /** ISO-8601 timestamp of the log entry */
  timestamp: string;
  /** Log severity level (e.g., 'INFO', 'WARN', 'ERROR', 'DEBUG') */
  level: string;
  /** Human-readable log message */
  message: string;
}
