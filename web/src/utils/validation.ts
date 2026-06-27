export interface ValidationResult {
  valid: boolean;
  errors: Record<string, string>;
}

export type ValidationRule<T> = (value: T, allValues?: Partial<T>) => string | null;

export type ValidationRules<T> = Partial<Record<keyof T, ValidationRule<T>[]>>;

const EMAIL_REGEX = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

const URL_REGEX = /^(https?:\/\/)?([\w-]+\.)+[\w-]+(\/[\w\-./?%&=]*)?$/i;

const MODEL_ID_REGEX = /^[a-zA-Z0-9_-]+$/;

export function isValidEmail(email: string): boolean {
  return EMAIL_REGEX.test(email);
}

export function isValidUrl(url: string): boolean {
  if (!url) return false;
  try {
    new URL(url.startsWith('http') ? url : `https://${url}`);
    return URL_REGEX.test(url);
  } catch {
    return false;
  }
}

export function isValidModelId(id: string): boolean {
  if (!id || id.length > 128) return false;
  return MODEL_ID_REGEX.test(id);
}

export function isValidPort(port: number): boolean {
  return Number.isInteger(port) && port >= 1 && port <= 65535;
}

export function isPositiveNumber(value: number): boolean {
  return typeof value === 'number' && isFinite(value) && value > 0;
}

export function isInRange(value: number, min: number, max: number): boolean {
  return typeof value === 'number' && isFinite(value) && value >= min && value <= max;
}

export function validateRequired(value: unknown, fieldName: string): string | null {
  if (value === null || value === undefined) return `${fieldName} is required`;
  if (typeof value === 'string' && value.trim().length === 0) return `${fieldName} is required`;
  if (Array.isArray(value) && value.length === 0) return `${fieldName} is required`;
  return null;
}

export function validateMinLength(value: string, min: number, fieldName: string): string | null {
  if (value.length < min) return `${fieldName} must be at least ${min} characters`;
  return null;
}

export function validateMaxLength(value: string, max: number, fieldName: string): string | null {
  if (value.length > max) return `${fieldName} must be no more than ${max} characters`;
  return null;
}

export function validateForm<T extends Record<string, unknown>>(
  data: T,
  rules: ValidationRules<T>
): ValidationResult {
  const errors: Record<string, string> = {};

  for (const [field, fieldRules] of Object.entries(rules)) {
    if (!fieldRules) continue;

    for (const rule of fieldRules) {
      const error = rule(data[field], data);
      if (error !== null) {
        errors[field] = error;
        break;
      }
    }
  }

  return {
    valid: Object.keys(errors).length === 0,
    errors,
  };
}
