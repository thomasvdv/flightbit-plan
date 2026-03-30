"use client";

import type { ForecastResponse, TaskRecommendation } from "@/lib/api";

function utcHourToEdt(utcHour: number): string {
  const edt = ((utcHour - 4) % 24 + 24) % 24;
  const period = edt >= 12 ? "pm" : "am";
  const h = edt > 12 ? edt - 12 : edt === 0 ? 12 : edt;
  return `${h}${period} EDT`;
}

function utcStringToEdt(utcStr: string): string {
  const cleaned = utcStr.replace(/z$/i, "");
  const parts = cleaned.split(":");
  const hour = parseInt(parts[0], 10);
  const min = parts[1] ? parseInt(parts[1], 10) : 0;
  const edtHour = ((hour - 4) % 24 + 24) % 24;
  const period = edtHour >= 12 ? "pm" : "am";
  const h = edtHour > 12 ? edtHour - 12 : edtHour === 0 ? 12 : edtHour;
  return min > 0 ? `${h}:${String(min).padStart(2, "0")}${period} EDT` : `${h}${period} EDT`;
}

interface ForecastPanelProps {
  forecast: ForecastResponse | null;
  task: TaskRecommendation | null;
  loading: boolean;
  loadingStage?: string;
  error: string | null;
  homeName: string;
}

export default function ForecastPanel({
  forecast,
  task,
  loading,
  loadingStage,
  error,
  homeName,
}: ForecastPanelProps) {
  return (
    <div className="h-full bg-gray-950 border-l border-gray-800 overflow-y-auto p-5 space-y-5">
      <div>
        <h1 className="text-lg font-bold text-white tracking-tight">Flightbit Top Cover</h1>
        <p className="text-xs text-gray-500 mt-0.5">ASG-29 18m | {homeName}</p>
      </div>

      {loading && (
        <div className="text-sm text-blue-400 animate-pulse">
          {loadingStage || "Loading..."}
        </div>
      )}

      {error && (
        <div className="text-sm text-red-400 bg-red-950/50 border border-red-900/50 p-2.5 rounded-lg">
          {error}
        </div>
      )}

      {/* Forecast summary */}
      {forecast && (
        <div className="space-y-2">
          <h2 className="text-[11px] font-semibold text-gray-500 uppercase tracking-widest">
            Soaring Forecast
          </h2>
          <div className="bg-gray-900/80 rounded-lg p-3 text-sm space-y-1.5">
            <div className="flex justify-between gap-2">
              <span className="text-gray-500">Date</span>
              <span className="font-medium text-gray-200">{forecast.date}</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-gray-500">Model run</span>
              <span className="font-medium text-gray-200">{forecast.model_run}</span>
            </div>
            <div className="flex justify-between gap-2">
              <span className="text-gray-500">Peak hour</span>
              <span className="font-medium text-gray-200">
                {utcHourToEdt(forecast.peak_hour_utc)}
              </span>
            </div>
            {forecast.soaring_window_start_utc != null && (
              <div className="flex justify-between gap-2">
                <span className="text-gray-500">Soaring window</span>
                <span className="font-medium text-gray-200">
                  {utcHourToEdt(forecast.soaring_window_start_utc)} –{" "}
                  {utcHourToEdt(forecast.soaring_window_end_utc!)}
                </span>
              </div>
            )}
            <div className="flex justify-between gap-2">
              <span className="text-gray-500">Grid cells</span>
              <span className="font-medium text-gray-200">{forecast.grid_cells.toLocaleString()}</span>
            </div>
          </div>
        </div>
      )}

      {/* Task recommendation */}
      {task && (
        <div className="space-y-2">
          <h2 className="text-[11px] font-semibold text-gray-500 uppercase tracking-widest">
            Recommended Task
          </h2>
          <div className="bg-gray-900/80 rounded-lg p-3 text-sm space-y-3">
            <div className="flex items-start gap-2">
              <span className="bg-blue-600 text-white text-[10px] font-bold px-1.5 py-0.5 rounded shrink-0 mt-0.5">
                #{task.rank}
              </span>
              <span className="font-medium text-gray-100 break-words min-w-0 leading-snug">
                {homeName} → {task.turnpoints.join(" → ")} → {homeName}
              </span>
            </div>
            <div className="flex items-center gap-2">
              {task.is_fai ? (
                <span className="text-[10px] bg-emerald-900/60 text-emerald-400 px-2 py-0.5 rounded-full border border-emerald-800/50">
                  FAI Triangle ×1.4
                </span>
              ) : (
                <span className="text-[10px] bg-gray-800 text-gray-400 px-2 py-0.5 rounded-full border border-gray-700/50">
                  Triangle ×1.2
                </span>
              )}
              <span className="text-sm font-bold text-blue-400">
                {task.olc_points.toFixed(0)} OLC pts
              </span>
            </div>
            <div className="grid grid-cols-2 gap-x-4 gap-y-1.5">
              <div className="flex justify-between gap-2">
                <span className="text-gray-500">Distance</span>
                <span className="font-medium text-gray-200 whitespace-nowrap tabular-nums">
                  {task.total_distance_km.toFixed(0)} km
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-gray-500">Speed</span>
                <span className="font-medium text-gray-200 whitespace-nowrap tabular-nums">
                  {task.expected_speed_kmh.toFixed(0)} km/h
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-gray-500">Duration</span>
                <span className="font-medium text-gray-200 whitespace-nowrap tabular-nums">
                  {Math.floor(task.expected_duration_min / 60)}h{" "}
                  {Math.round(task.expected_duration_min % 60)}m
                </span>
              </div>
              <div className="flex justify-between gap-2">
                <span className="text-gray-500">Start</span>
                <span className="font-medium text-gray-200 whitespace-nowrap">{utcStringToEdt(task.start_time_utc)}</span>
              </div>
            </div>
          </div>

          {/* Leg breakdown */}
          <div className="space-y-1.5">
            <h3 className="text-[11px] font-semibold text-gray-500 uppercase tracking-widest">
              Legs
            </h3>
            <table className="w-full text-xs table-fixed">
              <colgroup>
                <col className="w-[45%]" />
                <col className="w-[18%]" />
                <col className="w-[17%]" />
                <col className="w-[20%]" />
              </colgroup>
              <thead className="text-gray-500">
                <tr>
                  <th className="text-left font-medium pb-1.5">Leg</th>
                  <th className="text-right font-medium pb-1.5">Dist</th>
                  <th className="text-right font-medium pb-1.5">MC</th>
                  <th className="text-right font-medium pb-1.5">XC</th>
                </tr>
              </thead>
              <tbody className="text-gray-300">
                {task.legs.filter((leg) => leg.from !== leg.to).map((leg, i) => (
                  <tr key={i} className="border-t border-gray-800/60">
                    <td className="py-1.5 truncate" title={`${leg.from} → ${leg.to}`}>
                      {leg.from} → {leg.to}
                    </td>
                    <td className="text-right whitespace-nowrap tabular-nums">{leg.distance_km.toFixed(0)} km</td>
                    <td className="text-right whitespace-nowrap tabular-nums">{leg.mc_kt.toFixed(1)} kt</td>
                    <td className="text-right whitespace-nowrap tabular-nums">{leg.xc_speed_kmh.toFixed(0)} km/h</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {!loading && !task && !error && !forecast && (
        <div className="text-sm text-gray-600 italic">
          Select a date and click &ldquo;Load Forecast&rdquo; to begin.
        </div>
      )}

      {!loading && !task && !error && forecast && (
        <div className="text-sm text-amber-400/80 bg-amber-950/30 border border-amber-900/30 p-2.5 rounded-lg">
          No viable tasks found. The soaring window may have passed or conditions are too weak.
        </div>
      )}
    </div>
  );
}
