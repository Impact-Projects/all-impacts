export interface RadarDataPoint {
  label: string;
  values: { label: string; value: number }[];
}

export interface LineDataPoint {
  step: number;
  value: number;
}

export interface MetricDataItem {
  name: string;
  value: number;
  unit: string;
  benchmark: string;
}

export const ChartColors = [
  '#4e79a7',
  '#f28e2b',
  '#e15759',
  '#76b7b2',
  '#59a14f',
];

export function generateRadarData(
  labels: string[],
  datasets: { label: string; values: number[] }[]
): RadarDataPoint[] {
  return labels.map((label, idx) => ({
    label,
    values: datasets.map(ds => ({
      label: ds.label,
      value: ds.values[idx] ?? 0,
    })),
  }));
}

export function generateLineData(lossPoints: { step: number; value: number }[]): LineDataPoint[] {
  return lossPoints
    .filter(p => p.step >= 0 && isFinite(p.value))
    .sort((a, b) => a.step - b.step)
    .map(p => ({ step: p.step, value: p.value }));
}

export function generateMetricData(benchmarks: {
  name: string;
  metrics: { name: string; value: number; unit: string }[];
}[]): MetricDataItem[] {
  const result: MetricDataItem[] = [];

  for (const benchmark of benchmarks) {
    for (const metric of benchmark.metrics) {
      result.push({
        name: metric.name,
        value: metric.value,
        unit: metric.unit,
        benchmark: benchmark.name,
      });
    }
  }

  return result;
}

export function normalizeData(values: number[]): number[] {
  if (values.length === 0) return [];
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min;

  if (range === 0) return values.map(() => 1);

  return values.map(v => (v - min) / range);
}

export function calculateAxisBounds(
  values: number[],
  ticks: number = 5
): { min: number; max: number; step: number; ticks: number[] } {
  if (values.length === 0) {
    const tickList = Array.from({ length: ticks }, (_, i) => i);
    return { min: 0, max: ticks - 1, step: 1, ticks: tickList };
  }

  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const range = rawMax - rawMin;

  if (range === 0) {
    const tickList = Array.from({ length: ticks }, (_, i) => rawMin);
    return { min: rawMin, max: rawMax, step: 0, ticks: tickList };
  }

  const roughStep = range / (ticks - 1);
  const magnitude = Math.pow(10, Math.floor(Math.log10(roughStep)));
  const residual = roughStep / magnitude;
  let niceStep: number;

  if (residual <= 1.5) niceStep = 1 * magnitude;
  else if (residual <= 3.5) niceStep = 2 * magnitude;
  else if (residual <= 7.5) niceStep = 5 * magnitude;
  else niceStep = 10 * magnitude;

  const niceMin = Math.floor(rawMin / niceStep) * niceStep;
  const niceMax = Math.ceil(rawMax / niceStep) * niceStep;

  const tickValues: number[] = [];
  for (let v = niceMin; v <= niceMax + niceStep * 0.001; v += niceStep) {
    tickValues.push(Math.round(v * 1e10) / 1e10);
  }

  return {
    min: tickValues[0],
    max: tickValues[tickValues.length - 1],
    step: niceStep,
    ticks: tickValues,
  };
}
