const STATUS_COLORS: Record<string, string> = {
  running: 'var(--color-running)',
  completed: 'var(--color-completed)',
  failed: 'var(--color-failed)',
  error: 'var(--color-error)',
  warning: 'var(--color-warning)',
  pending: 'var(--color-pending)',
  queued: 'var(--color-queued)',
  cancelled: 'var(--color-cancelled)',
  idle: 'var(--color-idle)',
  success: 'var(--color-success)',
};

const BENCHMARK_COLORS: Record<string, string> = {
  throughput: 'var(--color-throughput)',
  latency: 'var(--color-latency)',
  memory: 'var(--color-memory)',
  cpu: 'var(--color-cpu)',
  accuracy: 'var(--color-accuracy)',
  perplexity: 'var(--color-perplexity)',
  default: 'var(--color-benchmark-default)',
};

export function getStatusColor(status: string): string {
  return STATUS_COLORS[status.toLowerCase()] ?? 'var(--color-unknown)';
}

export function getBenchmarkColor(type: string): string {
  return BENCHMARK_COLORS[type.toLowerCase()] ?? BENCHMARK_COLORS.default;
}

export function hexToRgb(hex: string): { r: number; g: number; b: number } | null {
  const sanitized = hex.replace('#', '');
  if (sanitized.length !== 6 && sanitized.length !== 3) return null;

  const fullHex = sanitized.length === 3
    ? sanitized.split('').map(c => c + c).join('')
    : sanitized;

  const num = parseInt(fullHex, 16);
  if (isNaN(num)) return null;

  return {
    r: (num >> 16) & 255,
    g: (num >> 8) & 255,
    b: num & 255,
  };
}

export function rgbToHex(r: number, g: number, b: number): string {
  const clamp = (v: number) => Math.min(255, Math.max(0, Math.round(v)));
  const toHex = (v: number) => clamp(v).toString(16).padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

export function hexToRgba(hex: string, alpha: number): string {
  const rgb = hexToRgb(hex);
  if (!rgb) return 'transparent';
  const a = Math.min(1, Math.max(0, alpha));
  return `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${a})`;
}

export function lighten(hex: string, percent: number): string {
  const rgb = hexToRgb(hex);
  if (!rgb) return hex;
  const p = Math.min(100, Math.max(0, percent)) / 100;
  return rgbToHex(
    rgb.r + (255 - rgb.r) * p,
    rgb.g + (255 - rgb.g) * p,
    rgb.b + (255 - rgb.b) * p
  );
}

export function darken(hex: string, percent: number): string {
  const rgb = hexToRgb(hex);
  if (!rgb) return hex;
  const p = Math.min(100, Math.max(0, percent)) / 100;
  return rgbToHex(
    rgb.r * (1 - p),
    rgb.g * (1 - p),
    rgb.b * (1 - p)
  );
}

export function getContrastColor(hex: string): string {
  const rgb = hexToRgb(hex);
  if (!rgb) return '#000000';
  const luminance = (0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b) / 255;
  return luminance > 0.5 ? '#000000' : '#ffffff';
}

export function blendColors(color1: string, color2: string, ratio: number): string {
  const c1 = hexToRgb(color1);
  const c2 = hexToRgb(color2);
  if (!c1 || !c2) return color1;
  const r = Math.min(1, Math.max(0, ratio));
  return rgbToHex(
    c1.r + (c2.r - c1.r) * r,
    c1.g + (c2.g - c1.g) * r,
    c1.b + (c2.b - c1.b) * r
  );
}

const CHART_PALETTE = [
  '#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f',
  '#edc948', '#b07aa1', '#ff9da7', '#9c755f', '#bab0ac',
  '#86bcc6', '#d4a6c8', '#a0cbe8', '#f1ce63', '#8cd17d',
];

export function generateChartColors(count: number): string[] {
  if (count <= 0) return [];
  if (count <= CHART_PALETTE.length) return CHART_PALETTE.slice(0, count);

  const colors: string[] = [];
  for (let i = 0; i < count; i++) {
    const hue = (i * 360) / count;
    colors.push(hslToHex(hue, 55 + (i % 3) * 10, 50 + (i % 2) * 10));
  }
  return colors;
}

function hslToHex(h: number, s: number, l: number): string {
  h = ((h % 360) + 360) % 360;
  s = Math.min(100, Math.max(0, s)) / 100;
  l = Math.min(100, Math.max(0, l)) / 100;

  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let r = 0, g = 0, b = 0;

  if (h < 60) { r = c; g = x; }
  else if (h < 120) { r = x; g = c; }
  else if (h < 180) { g = c; b = x; }
  else if (h < 240) { g = x; b = c; }
  else if (h < 300) { r = x; b = c; }
  else { r = c; b = x; }

  return rgbToHex(
    (r + m) * 255,
    (g + m) * 255,
    (b + m) * 255
  );
}
