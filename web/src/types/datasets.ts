/** A registered dataset available for training and evaluation. */
export interface Dataset {
  /** Unique dataset identifier */
  id: string;
  /** Human-readable display name */
  name: string;
  /** Free-text description of the dataset's origin, content, and intended use */
  description?: string;
  /** File format of the dataset (e.g., 'jsonl', 'csv', 'parquet', 'arrow') */
  format: string;
  /** Total size of the dataset on disk in bytes */
  size: number;
  /** Number of samples / examples in the dataset */
  samples: number;
  /** ISO-8601 timestamp of when the dataset was registered */
  createdAt: string;
  /** ISO-8601 timestamp of the last modification */
  updatedAt: string;
  /** Filesystem path or object-store URI to the dataset location */
  path: string;
  /** Schema fields present in each dataset sample */
  fields: DatasetField[];
}

/** Describes a single field within a dataset's schema. */
export interface DatasetField {
  /** Field name as it appears in the data (e.g., 'image', 'text', 'label') */
  name: string;
  /** Data type of the field (e.g., 'string', 'image', 'number', 'boolean') */
  type: string;
  /** Human-readable description of what this field represents */
  description?: string;
  /** Training argument or model input this field maps to (e.g., 'prompt', 'images', 'chosen') */
  mappedTo?: string;
}
