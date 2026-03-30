const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface ForecastCell {
  lat: number;
  lon: number;
  wstar_ms: number;
  climb_rate_kt: number;
  bl_top_ft: number;
  wind_speed_kt: number;
  wind_dir_deg: number;
  cu_flag: boolean;
  od_risk: boolean;
  quality_score: number;
}

export interface ForecastResponse {
  date: string;
  model_run: string;
  peak_hour_utc: number;
  soaring_window_start_utc: number | null;
  soaring_window_end_utc: number | null;
  grid_cells: number;
  cells: ForecastCell[];
}

export interface TaskLeg {
  from: string;
  to: string;
  distance_km: number;
  bearing_deg: number;
  time_min: number;
  thermal_kt: number;
  headwind_kt: number;
  mc_kt: number;
  xc_speed_kmh: number;
}

export interface TaskRecommendation {
  rank: number;
  task_type: string;
  is_fai: boolean;
  turnpoints: string[];
  total_distance_km: number;
  expected_speed_kmh: number;
  expected_duration_min: number;
  olc_points: number;
  start_time_utc: string;
  legs: TaskLeg[];
}

export interface TaskResponse {
  date: string;
  model_run: string;
  home_field: string;
  task_type: string;
  turnpoints_evaluated: number;
  tasks: TaskRecommendation[];
}

export interface TurnpointData {
  name: string;
  code: string;
  lat: number;
  lon: number;
  elevation_ft: number;
  distance_nm: number;
  bearing_deg: number;
  is_control_point: boolean;
  control_number: number | null;
  runway_dir: number | null;
  runway_length_ft: number | null;
  landability: string;
  frequency: string | null;
}

export interface TurnpointResponse {
  count: number;
  turnpoints: TurnpointData[];
}

export interface AirspaceFeature {
  type: "Feature";
  properties: {
    name: string;
    class: string;
    floor_ft: number;
    ceiling_ft: number;
    radius_nm: number;
  };
  geometry: {
    type: "Polygon";
    coordinates: number[][][];
  };
}

export interface AirspaceResponse {
  type: "FeatureCollection";
  features: AirspaceFeature[];
}

async function fetchApi<T>(path: string): Promise<T> {
  const res = await fetch(`${API_URL}${path}`);
  if (!res.ok) {
    throw new Error(`API error ${res.status}: ${res.statusText}`);
  }
  return res.json();
}

export function fetchForecast(date?: string, modelRun?: string) {
  const params = new URLSearchParams();
  if (date) params.set("date", date);
  if (modelRun) params.set("model_run", modelRun);
  const qs = params.toString();
  return fetchApi<ForecastResponse>(`/api/forecast${qs ? `?${qs}` : ""}`);
}

export function fetchTask(date?: string, taskType?: string) {
  const params = new URLSearchParams();
  if (date) params.set("date", date);
  if (taskType) params.set("task_type", taskType);
  const qs = params.toString();
  return fetchApi<TaskResponse>(`/api/task${qs ? `?${qs}` : ""}`);
}

export function fetchTurnpoints(bbox?: string) {
  const params = new URLSearchParams();
  if (bbox) params.set("bbox", bbox);
  const qs = params.toString();
  return fetchApi<TurnpointResponse>(`/api/turnpoints${qs ? `?${qs}` : ""}`);
}

export function fetchAirspace() {
  return fetchApi<AirspaceResponse>("/api/airspace");
}

export interface LandableField {
  name: string;
  lat: number;
  lon: number;
  dist_km: number;
}

export interface RouteProfilePoint {
  dist_km: number;
  lat: number;
  lon: number;
  climb_kt: number;
  bl_top_ft: number;
  terrain_ft: number;
  wind_speed_kt: number;
  quality: number;
  landables: LandableField[];
}

export interface RouteProfileHour {
  hour_utc: number;
  points: RouteProfilePoint[];
}

export interface RouteProfileResponse {
  total_distance_km: number;
  turnpoint_distances_km: number[];
  turnpoint_names: string[];
  hours: RouteProfileHour[];
}

export function fetchRouteProfile(
  turnpoints: string[],
  homeLat?: number,
  homeLon?: number,
  date?: string,
  modelRun?: string,
) {
  const params = new URLSearchParams();
  params.set("turnpoints", turnpoints.join(","));
  if (homeLat != null) params.set("home_lat", String(homeLat));
  if (homeLon != null) params.set("home_lon", String(homeLon));
  if (date) params.set("date", date);
  if (modelRun) params.set("model_run", modelRun);
  return fetchApi<RouteProfileResponse>(`/api/task/profile?${params.toString()}`);
}
