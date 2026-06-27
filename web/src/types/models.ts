/** Enumeration of supported multimodal model architectures. */
export enum ModelArchitecture {
  /** LLaVA 1.5: Large Language and Vision Assistant, version 1.5 */
  LLAVA_1_5 = 'llava_1_5',
  /** Qwen2.5 Omni: Tongyi Qianwen series omni-modal model */
  QWEN2_5_OMNI = 'qwen2_5_omni',
  /** Video-LLaMA2: Video understanding with LLaMA-2 backbone */
  VIDEO_LLAMA2 = 'video_llama2',
  /** Idefics2: HuggingFace multimodal model based on Mistral */
  IDEFICS2 = 'idefics2',
  /** InternVL: Open-source vision-language foundation model */
  INTERNVL = 'internvl',
  /** Phi-3 Vision: Microsoft small language model with vision capabilities */
  PHI_3_VISION = 'phi_3_vision',
  /** LLaMA 3.2 Vision: Meta's LLaMA 3.2 with vision support */
  LLAMA_3_2_VISION = 'llama_3_2_vision',
}

/** Supported quantization schemes for model weight compression. */
export enum ModelQuantization {
  /** 4-bit quantization using GPTQ/AWQ-style techniques */
  FOUR_BIT = '4bit',
  /** 8-bit quantization for reduced memory footprint */
  EIGHT_BIT = '8bit',
  /** Full precision 16-bit floating point (bfloat16 or float16) */
  FP16 = 'fp16',
  /** NormalFloat 4-bit quantization used in QLoRA */
  NF4 = 'nf4',
  /** Additive Quantization of Language Models (AQLM) */
  AQLM = 'aqlm',
}

/** Represents the runtime status of a loaded model. */
export enum ModelStatus {
  /** Model is fully loaded and ready for inference */
  READY = 'ready',
  /** Model is currently being loaded into memory */
  LOADING = 'loading',
  /** Model encountered an error during load or inference */
  ERROR = 'error',
  /** Model is not loaded in memory */
  UNLOADED = 'unloaded',
}

/** Plugin components that can be attached to a model pipeline. */
export enum PluginComponent {
  /** Multi-modal Attention Decoder for cross-modal feature fusion */
  MAD = 'mad',
  /** Attention Routing Agent for dynamic head selection */
  ARA = 'ara',
  /** Local Interpretable Model-agnostic Explanations integration */
  LIME = 'lime',
  /** Integrated Residual Attention for interpretability */
  IRIS = 'iris',
  /** Audio-Visual Cross-modal Retriever */
  AVCR = 'avcr',
}

/** Core model definition as stored in the backend catalog. */
export interface ModelDefinition {
  /** Unique identifier for the model */
  id: string;
  /** Human-readable display name */
  name: string;
  /** Underlying model architecture */
  architecture: ModelArchitecture;
  /** Weight quantization scheme applied to the model */
  quantization: ModelQuantization;
  /** Current loading or runtime status */
  status: ModelStatus;
  /** Plugin components currently attached or available for this model */
  components: PluginComponent[];
  /** ISO-8601 timestamp of when the model record was created */
  createdAt: string;
  /** ISO-8601 timestamp of the last update to the model record */
  updatedAt: string;
  /** Optional free-text description of the model's purpose or notes */
  description?: string;
  /** Backend model identifier used for loading (e.g., HuggingFace repo ID) */
  modelId?: string;
  /** Device on which the model is loaded (e.g., 'cuda:0', 'cpu') */
  device?: string;
  /** Current GPU/CPU memory usage in bytes */
  memoryUsage?: number;
  /** Number of checkpoints saved for this model */
  checkpointCount?: number;
}

/** Full model details including runtime state and historical data. */
export interface ModelDetail extends ModelDefinition {
  /** Arbitrary configuration key-value pairs passed at load time */
  config: Record<string, unknown>;
  /** Saved model checkpoints ordered by creation time */
  checkpoints: Checkpoint[];
  /** History of fine-tuning jobs run against this model */
  finetuningHistory: FinetuningJobSummary[];
  /** Cached results from previously executed benchmarks */
  benchmarkResults: BenchmarkResult[];
}

/** A saved checkpoint capturing model weights at a training step. */
export interface Checkpoint {
  /** Unique checkpoint identifier */
  id: string;
  /** Foreign key to the parent model */
  modelId: string;
  /** Human-readable name for the checkpoint (e.g., 'epoch-3-step-1500') */
  name: string;
  /** Epoch number at which the checkpoint was taken */
  epoch: number;
  /** Global training step at which the checkpoint was taken */
  step: number;
  /** Key-value metrics recorded at checkpoint time (loss, accuracy, etc.) */
  metrics: Record<string, number>;
  /** ISO-8601 timestamp of checkpoint creation */
  createdAt: string;
  /** Size of the checkpoint file in bytes */
  fileSize: number;
  /** Filesystem path or object-store key to the checkpoint blob */
  path: string;
}

/** Summary of a fine-tuning job for display in model detail views. */
export interface FinetuningJobSummary {
  /** Unique fine-tuning job identifier */
  id: string;
  /** Foreign key to the model being fine-tuned */
  modelId: string;
  /** Training strategy used (SFT or DPO) */
  strategy: string;
  /** Current state of the fine-tuning job */
  status: string;
  /** Training progress as a value between 0 and 1 */
  progress: number;
  /** Total number of training epochs configured */
  epochs: number;
  /** ISO-8601 timestamp when the job was created */
  createdAt: string;
}

/** Result payload returned after a benchmark run completes. */
export interface BenchmarkResult {
  /** Unique benchmark run identifier */
  id: string;
  /** Foreign key to the tested model */
  modelId: string;
  /** Type or name of the benchmark executed */
  benchmarkType: string;
  /** Overall score achieved (0-1 or 0-100 depending on benchmark) */
  score: number;
  /** Breakdown of per-metric scores */
  metrics: Record<string, number>;
  /** ISO-8601 timestamp of when the benchmark completed */
  completedAt: string;
  /** Duration of the benchmark run in human-readable format */
  duration: string;
}
