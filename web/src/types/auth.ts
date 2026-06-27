/** Privilege levels within the application. */
export enum UserRole {
  /** System administrator with full access to all features and settings */
  ADMIN = 'admin',
  /** Editor with permission to create and modify resources */
  EDITOR = 'editor',
  /** Read-only access to dashboards and results */
  VIEWER = 'viewer',
}

/** Authenticated user profile information. */
export interface User {
  /** Unique user identifier */
  id: string;
  /** User's full display name */
  name: string;
  /** User's email address (used for login and notifications) */
  email: string;
  /** URL or data-URI for the user's avatar image */
  avatar?: string;
  /** Role assigned to this user governing permissions */
  role: UserRole;
  /** ISO-8601 timestamp of account creation */
  createdAt: string;
}

/** Credentials payload for user login. */
export interface LoginRequest {
  /** Registered email address */
  email: string;
  /** Account password */
  password: string;
}

 /** Successful authentication response containing session token and user info. */
export interface LoginResponse {
  /** JWT or opaque session token for subsequent API requests */
  token: string;
  /** Authenticated user profile */
  user: User;
}

/** Represents an API key used for programmatic access. */
export interface ApiKey {
  /** Unique API key identifier */
  id: string;
  /** Human-readable label to identify the key's purpose */
  name: string;
  /** The full API key value (only shown on creation) */
  key: string;
  /** First few characters of the key for display masking (e.g., 'sk-abc...') */
  prefix: string;
  /** ISO-8601 timestamp of when the key was generated */
  createdAt: string;
  /** ISO-8601 timestamp of when the key was last used */
  lastUsed?: string;
  /** Role assigned to operations performed with this key */
  role: UserRole;
}

/** Summary of a team member for workspace collaboration views. */
export interface TeamMember {
  /** Unique member identifier */
  id: string;
  /** Member's display name */
  name: string;
  /** Member's email address */
  email: string;
  /** Role assigned within the workspace */
  role: UserRole;
  /** Membership status (e.g., 'active', 'invited', 'deactivated') */
  status: string;
  /** ISO-8601 timestamp of when the member joined the workspace */
  joinedAt: string;
}
