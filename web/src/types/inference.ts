import { PluginComponent } from './models';

/** Payload sent to the inference endpoint to generate a response. */
export interface InferenceRequest {
  /** Unique identifier of the model to run inference against */
  modelId: string;
  /** Input text prompt to feed into the model */
  prompt: string;
  /** Optional base64-encoded image or URL to an image for multimodal input */
  image?: string;
  /** Maximum number of tokens to generate (default: model-specific) */
  maxTokens?: number;
  /** Sampling temperature; higher values produce more random outputs (0-2) */
  temperature?: number;
  /** Nucleus sampling threshold; cumulative probability cutoff (0-1) */
  topP?: number;
  /** Plugin components to activate during this inference run */
  components?: PluginComponent[];
  /** If true, tokens are streamed back via Server-Sent Events */
  stream?: boolean;
}

/** Complete response returned from a non-streaming inference request. */
export interface InferenceResponse {
  /** Unique identifier for this inference generation */
  id: string;
  /** Foreign key to the model that produced the response */
  modelId: string;
  /** Generated output text */
  text: string;
  /** Number of tokens consumed (prompt + generated) */
  tokens: number;
  /** Performance timing measurements for the inference */
  timing: TokenTiming;
  /** MAD plugin weight attribution for vision vs. text modalities */
  madWeights?: MadWeights;
  /** Attention map data from interpretability plugins (ARA/IRIS) */
  attentionData?: AttentionData;
  /** Plugin components that were active during this inference */
  components: PluginComponent[];
}

/** Token timing and throughput information for an inference request. */
export interface TokenTiming {
  /** Total inference time in milliseconds */
  totalMs: number;
  /** Generated tokens per second (throughput) */
  tokensPerSecond: number;
  /** Number of tokens in the input prompt */
  promptTokens: number;
  /** Number of tokens generated in the output */
  generatedTokens: number;
}

/** Weight attribution scores from the MAD (Multi-modal Attention Decoder) plugin. */
export interface MadWeights {
  /** Attention weight allocated to vision modality (0-1) */
  vision: number;
  /** Attention weight allocated to text modality (0-1) */
  text: number;
  /** Attention weight allocated to combined vision+text tokens (0-1) */
  both: number;
}

/** Attention map structure returned by interpretability plugins. */
export interface AttentionData {
  /** Per-layer attention matrices */
  layers: AttentionLayer[];
  /** Tokenized input tokens corresponding to attention indices */
  tokens: string[];
  /** Indices of image tokens within the token sequence */
  imageTokens: number[];
}

/** Attention weights for a single transformer layer. */
export interface AttentionLayer {
  /** Zero-based index of the transformer layer */
  layerIndex: number;
  /** Attention head matrices: outer array over heads, inner over token positions */
  heads: number[][];
  /** Attention probabilities aggregated across all heads (mean) */
  aggregated: number[];
}

/** A single chunk delivered via streaming inference (Server-Sent Events). */
export interface StreamChunk {
  /** The token text generated in this chunk */
  token: string;
  /** Whether this is the final chunk in the stream */
  finished: boolean;
  /** Complete accumulated text up to this chunk (present on final chunk) */
  fullText?: string;
}
