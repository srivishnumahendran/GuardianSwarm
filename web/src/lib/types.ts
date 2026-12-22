export type Algorithm = 'ippo' | 'mappo' | 'mansac';
export interface RunSummary {
  id: string; title: string; algorithm: Algorithm; seed: number; status: string; family: 'curriculum-250k' | 'warm-start-12k';
  source: string; steps: number; updates: number; episodes: number; seconds: number; best_validation: number; best_step: number;
  validation_episodes: number; python: string; torch: string; gpu: string; shaping_scale: number; curriculum: boolean; warm_start: boolean;
}
export type Columns = Record<string, (number | string | null)[]>;
export interface Config { env: Record<string, unknown>; train: Record<string, unknown> }
export interface RunDetail { summary: RunSummary; config: Config; bucket: number; updates: Columns; episodes_data: Columns; validation: Columns }
export interface Network { name: string; copies: number; layers: number[] }
export interface Model {
  id: string; file: string; title: string; status: 'supported' | 'archived'; algorithm: Algorithm | null; version: string | null;
  step: number | null; seed: number | null; variant: string | null; bytes: number; sha256: string; parameters: number; networks: Network[];
  observation_dim: number; action_dim: number; schema_version: number | null; best_validation: number | null; run: string | null;
  selection: string | null; notes: string; recipe: string; original_sha256?: string; observation_signature?: string; identical_to: string[];
}
export interface Stat { mean: number | null; half: number | null; n: number }
export interface Cell { policy: string; scenario: string; metrics: Record<string, Stat> }
export interface Historical {
  id: string; mode: 'learned' | 'hybrid'; episodes: number; captures: number; intruders: number; rate: number; seed_start: number;
  weighted_protection: number; safety_per_episode: number; algorithm: Algorithm; family: string;
}
export interface Evaluation {
  episodes_per_cell: number; seed_start: number; total_episodes: number; policies: string[]; scenarios: string[]; metrics: string[];
  cells: Cell[]; historical: Historical[];
}
export interface ReplayInfo {
  id: string; policy: string; scenario: string; seed: number; weather: string; frames: number; seconds: number; bytes: number; events: number;
  interception_rate: number; breach_rate: number; unresolved_rate: number; intruder_failure_rate: number; weighted_protection_score: number; defender_failures: number;
}
export interface ReplayEvent { step: number; event: string; intruder?: number; asset?: number; drone?: number; reasons?: string[] }
export interface Replay {
  id: string; policy: string; scenario: string; seed: number; checkpoint_sha256: string | null; stride: number; dt: number; weather: string;
  sensor_range: number; asset_values: number[]; status: string[]; config: Record<string, unknown>; metrics: Record<string, number | string | null>;
  events: ReplayEvent[];
  track: {
    step: number[]; pos: number[][]; vel: number[][]; alive: number[]; ret: number[][]; nearest: (number | null)[][]; safety: number[]; wind: number[][];
  };
}
export interface Box { name: string; xy: [number, number]; size: [number, number, number]; poi?: boolean }
export interface Environment {
  bounds: { x: number; y: number; z: [number, number] }; physics_hz: number; control_hz: number; decision_hz: number; max_seconds: number;
  capture_radius: number; target_radius: number; assets: Box[]; buildings: Box[]; roads: Box[];
}
export interface LabScore { collected: number; collected_sd: number; steps: number; collisions: number; cleared: number; episodes: number; agents: number }
export interface LabResult { method: string; seed: number; env_steps: number; seconds: number; curve: ({ step: number } & LabScore & Record<string, number>)[]; evaluation: LabScore[]; evaluation_sampled?: LabScore[] }
export interface Lab { hyper: Record<string, number>; results: LabResult[] }
export interface Provenance { package_created: string; checkpoints: number; archived_checkpoints: number; data_files: Record<string, string> }
export interface Health { status: string; version: string; revision: string; uptime_seconds: number }
export interface ReproScore { interceptions: number; weighted_protection: number; safety_interventions: number }
export interface Reproduction {
  episodes: { policy: string; seed: number; match: boolean; recorded: ReproScore; reproduced: ReproScore }[];
  validation: { policy: string; episodes: number; recorded: number; reproduced: number }[];
}
