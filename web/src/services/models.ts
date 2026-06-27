import { apiClient, ApiClient } from './apiClient';

export interface PaginationParams {
  limit?: number;
  offset?: number;
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface ModelDefinition {
  id: string;
  name: string;
  architecture: string;
  status: 'loaded' | 'unloaded' | 'loading' | 'error';
  sizeBytes: number;
  parameterCount: number;
  createdAt: string;
  updatedAt: string;
}

export interface ModelDetail extends ModelDefinition {
  description: string;
  framework: string;
  precision: string;
  contextLength: number;
  license?: string;
  tags: string[];
  metrics: {
    throughputTokensPerSec: number;
    memoryUsageMb: number;
    latencyMs: number;
  };
}

export interface ModelCreateRequest {
  name: string;
  architecture: string;
  sourcePath: string;
  precision?: string;
  contextLength?: number;
  tags?: string[];
  description?: string;
}

export interface ModelServiceInterface {
  list(params?: PaginationParams): Promise<PaginatedResponse<ModelDefinition>>;
  get(id: string): Promise<ModelDetail>;
  create(data: ModelCreateRequest): Promise<ModelDefinition>;
  remove(id: string): Promise<void>;
  loadModel(data: ModelCreateRequest): Promise<ModelDefinition>;
  unloadModel(id: string): Promise<void>;
  getByArchitecture(arch: string): Promise<ModelDefinition[]>;
  search(query: string): Promise<ModelDefinition[]>;
}

export class ModelService implements ModelServiceInterface {
  private client: ApiClient;
  private basePath = '/models';

  constructor(client?: ApiClient) {
    this.client = client ?? apiClient;
  }

  list(params?: PaginationParams): Promise<PaginatedResponse<ModelDefinition>> {
    return this.client.get<PaginatedResponse<ModelDefinition>>(this.basePath, params as Record<string, string | number | boolean | undefined>);
  }

  get(id: string): Promise<ModelDetail> {
    return this.client.get<ModelDetail>(`${this.basePath}/${id}`);
  }

  create(data: ModelCreateRequest): Promise<ModelDefinition> {
    return this.client.post<ModelDefinition>(this.basePath, data);
  }

  remove(id: string): Promise<void> {
    return this.client.delete<void>(`${this.basePath}/${id}`);
  }

  loadModel(data: ModelCreateRequest): Promise<ModelDefinition> {
    return this.client.post<ModelDefinition>(`${this.basePath}/load`, data);
  }

  unloadModel(id: string): Promise<void> {
    return this.client.post<void>(`${this.basePath}/${id}/unload`);
  }

  getByArchitecture(arch: string): Promise<ModelDefinition[]> {
    return this.client.get<ModelDefinition[]>(this.basePath, { architecture: arch });
  }

  search(query: string): Promise<ModelDefinition[]> {
    return this.client.get<ModelDefinition[]>(`${this.basePath}/search`, { q: query });
  }
}

const createMockModelDefinitions = (): ModelDefinition[] => [
  {
    id: 'mod-001',
    name: 'LLaMA-3-8B',
    architecture: 'llama',
    status: 'loaded',
    sizeBytes: 16_000_000_000,
    parameterCount: 8_000_000_000,
    createdAt: '2025-12-01T10:00:00Z',
    updatedAt: '2025-12-15T14:30:00Z',
  },
  {
    id: 'mod-002',
    name: 'Mistral-7B-v0.3',
    architecture: 'mistral',
    status: 'loaded',
    sizeBytes: 14_500_000_000,
    parameterCount: 7_000_000_000,
    createdAt: '2025-11-20T08:00:00Z',
    updatedAt: '2025-12-14T12:00:00Z',
  },
  {
    id: 'mod-003',
    name: 'CodeLlama-34B',
    architecture: 'llama',
    status: 'unloaded',
    sizeBytes: 68_000_000_000,
    parameterCount: 34_000_000_000,
    createdAt: '2025-10-15T16:00:00Z',
    updatedAt: '2025-12-10T09:00:00Z',
  },
  {
    id: 'mod-004',
    name: 'Falcon-180B',
    architecture: 'falcon',
    status: 'error',
    sizeBytes: 360_000_000_000,
    parameterCount: 180_000_000_000,
    createdAt: '2025-09-01T07:00:00Z',
    updatedAt: '2025-12-13T11:00:00Z',
  },
  {
    id: 'mod-005',
    name: 'BERT-Base-Uncased',
    architecture: 'bert',
    status: 'loaded',
    sizeBytes: 440_000_000,
    parameterCount: 110_000_000,
    createdAt: '2025-08-10T12:00:00Z',
    updatedAt: '2025-12-16T08:00:00Z',
  },
];

const createMockModelDetail = (id: string): ModelDetail => {
  const base = createMockModelDefinitions().find((m) => m.id === id) ?? createMockModelDefinitions()[0];
  return {
    ...base,
    description: `A ${base.architecture}-based language model optimized for inference.`,
    framework: 'PyTorch',
    precision: 'float16',
    contextLength: 8192,
    tags: ['transformer', base.architecture, 'text-generation'],
    metrics: {
      throughputTokensPerSec: base.architecture === 'falcon' ? 12.5 : base.architecture === 'bert' ? 850 : 45.2,
      memoryUsageMb: base.sizeBytes / (1024 * 1024),
      latencyMs: base.architecture === 'falcon' ? 3200 : base.architecture === 'bert' ? 8 : 120,
    },
  };
};

export class MockModelService implements ModelServiceInterface {
  private models: ModelDefinition[] = createMockModelDefinitions();

  async list(params?: PaginationParams): Promise<PaginatedResponse<ModelDefinition>> {
    const limit = params?.limit ?? 10;
    const offset = params?.offset ?? 0;
    const items = this.models.slice(offset, offset + limit);
    return { items, total: this.models.length, limit, offset };
  }

  async get(id: string): Promise<ModelDetail> {
    const found = this.models.find((m) => m.id === id);
    if (!found) throw new Error(`Model ${id} not found`);
    return createMockModelDetail(id);
  }

  async create(data: ModelCreateRequest): Promise<ModelDefinition> {
    const model: ModelDefinition = {
      id: `mod-${String(this.models.length + 1).padStart(3, '0')}`,
      name: data.name,
      architecture: data.architecture,
      status: 'unloaded',
      sizeBytes: 0,
      parameterCount: 0,
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    this.models.push(model);
    return model;
  }

  async remove(id: string): Promise<void> {
    this.models = this.models.filter((m) => m.id !== id);
  }

  async loadModel(data: ModelCreateRequest): Promise<ModelDefinition> {
    const model = await this.create(data);
    model.status = 'loaded';
    return model;
  }

  async unloadModel(id: string): Promise<void> {
    const model = this.models.find((m) => m.id === id);
    if (model) model.status = 'unloaded';
  }

  async getByArchitecture(arch: string): Promise<ModelDefinition[]> {
    return this.models.filter((m) => m.architecture === arch);
  }

  async search(query: string): Promise<ModelDefinition[]> {
    const q = query.toLowerCase();
    return this.models.filter((m) => m.name.toLowerCase().includes(q) || m.architecture.toLowerCase().includes(q));
  }
}
