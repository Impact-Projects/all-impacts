/** Supported color theme options for the application UI. */
export type ThemeMode = 'light' | 'dark';

/** Global application settings persisted to local storage or backend. */
export interface AppSettings {
  /** Active UI theme mode */
  theme: ThemeMode;
  /** Default model identifier auto-selected for inference and benchmarking */
  defaultModel?: string;
  /** Default benchmark type or preset auto-selected on benchmark page */
  defaultBenchmark?: string;
  /** UI language code (e.g., 'en', 'zh', 'ja') */
  language: string;
  /** Master toggle for browser or in-app push notifications */
  notificationsEnabled: boolean;
}

/** Filesystem storage configuration for model assets and datasets. */
export interface StorageConfig {
  /** Absolute path to the directory where datasets are stored */
  datasetPath: string;
  /** Absolute path to the directory where cache files are stored */
  cachePath: string;
  /** Maximum size of the cache directory in bytes before cleanup is triggered */
  maxCacheSize: number;
  /** If true, cache cleanup runs automatically when maxCacheSize is exceeded */
  autoCleanup: boolean;
}
