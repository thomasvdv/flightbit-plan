"use client";

import { useEffect, useMemo, useState } from "react";
import dynamic from "next/dynamic";
import ForecastPanel from "@/components/ForecastPanel";
import RouteProfile from "@/components/RouteProfile";
import type {
  ForecastResponse,
  TaskRecommendation,
  TurnpointData,
  AirspaceResponse,
  ForecastCell,
  LandableField,
  RouteProfileResponse,
} from "@/lib/api";
import {
  fetchForecast,
  fetchTurnpoints,
  fetchAirspace,
  fetchRouteProfile,
} from "@/lib/api";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

// Default home: Sterling, MA
const DEFAULT_HOME: [number, number] = [-71.7938, 42.4262];

// Dynamic import for mapbox (needs window/DOM)
const TaskMap = dynamic(() => import("@/components/TaskMap"), { ssr: false });

export default function Home() {
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [cells, setCells] = useState<ForecastCell[]>([]);
  const [task, setTask] = useState<TaskRecommendation | null>(null);
  const [turnpoints, setTurnpoints] = useState<TurnpointData[]>([]);
  const [airspace, setAirspace] = useState<AirspaceResponse | null>(null);
  const [routeProfile, setRouteProfile] = useState<RouteProfileResponse | null>(null);
  const [profileHour, setProfileHour] = useState<number | undefined>(undefined);
  const [homePosition, setHomePosition] = useState<[number, number]>(DEFAULT_HOME);
  const [selectedDate, setSelectedDate] = useState(() => new Date().toISOString().slice(0, 10));
  const [modelRun, setModelRun] = useState("12z");
  const [hoverPoint, setHoverPoint] = useState<{
    lat: number; lon: number;
    landables: LandableField[];
  } | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingStage, setLoadingStage] = useState("");
  const [error, setError] = useState<string | null>(null);

  // Load static data (turnpoints + airspace) on mount.
  // Retries once after 2s if backend isn't up yet.
  useEffect(() => {
    const loadStatic = async (retries = 1) => {
      try {
        const [tpData, asData] = await Promise.all([
          fetchTurnpoints(),
          fetchAirspace(),
        ]);
        setTurnpoints(tpData.turnpoints);
        setAirspace(asData);
      } catch (e) {
        if (retries > 0) {
          setTimeout(() => loadStatic(retries - 1), 2000);
        } else {
          console.warn("Failed to load turnpoints/airspace:", e);
        }
      }
    };
    loadStatic();
  }, []);

  // Derive home name from snapped position — find matching turnpoint
  const homeName = useMemo(() => {
    const tp = turnpoints.find(
      (t) => Math.abs(t.lat - homePosition[1]) < 0.001 && Math.abs(t.lon - homePosition[0]) < 0.001,
    );
    return tp ? tp.name : "Sterling";
  }, [turnpoints, homePosition]);

  // Stream forecast fetch, then stream task optimization — both via SSE
  const loadForecast = async () => {
    setLoading(true);
    setLoadingStage("Connecting to HRRR...");
    setError(null);
    setTask(null);

    // Phase 1: Stream forecast fetch progress
    try {
      await new Promise<void>((resolve, reject) => {
        const forecastParams = new URLSearchParams({
          date: selectedDate,
          model_run: modelRun,
        });
        const fes = new EventSource(`${API_URL}/api/forecast/stream?${forecastParams}`);

        fes.addEventListener("progress", (e) => {
          const d = JSON.parse(e.data);
          setLoadingStage(
            `Downloading HRRR: ${d.completed}/${d.total} forecast hours`
          );
        });

        fes.addEventListener("done", (e) => {
          const d = JSON.parse(e.data);
          setForecast(d.data);
          setCells(d.data.cells);
          fes.close();
          resolve();
        });

        fes.addEventListener("error", (e) => {
          const me = e as MessageEvent;
          if (me.data) {
            try {
              const d = JSON.parse(me.data);
              reject(new Error(d.error));
            } catch {
              reject(new Error("Forecast fetch failed"));
            }
          } else if (fes.readyState === EventSource.CLOSED) {
            reject(new Error("Forecast connection closed"));
          }
          fes.close();
        });
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load forecast");
      setLoading(false);
      setLoadingStage("");
      return;
    }

    // Phase 2: Stream task optimization
    setLoadingStage("Optimizing: 0%");
    const taskParams = new URLSearchParams({
      date: selectedDate,
      model_run: modelRun,
      home_lat: String(homePosition[1]),
      home_lon: String(homePosition[0]),
      home_name: homeName,
    });
    const es = new EventSource(`${API_URL}/api/task/stream?${taskParams}`);

    es.addEventListener("progress", (e) => {
      const d = JSON.parse(e.data);
      setLoadingStage(
        `Optimizing: ${d.pct}% — ${d.feasible} tasks found${
          d.best_olc_points ? `, best ${d.best_olc_points} OLC pts` : ""
        }`
      );
    });

    es.addEventListener("new_best", (e) => {
      const d = JSON.parse(e.data);
      const newTask = { ...d.task, rank: 1 };
      setTask(newTask);
      const pts = d.task.olc_points;
      setLoadingStage(
        `Optimizing — best so far: ${Math.round(pts)} OLC pts (${Math.round(d.task.total_distance_km)} km)`
      );
      // Fetch route profile immediately so cross-section appears during optimization
      fetchRouteProfile(newTask.turnpoints, homePosition[1], homePosition[0], selectedDate, modelRun)
        .then(setRouteProfile)
        .catch(() => {});
    });

    es.addEventListener("done", (e) => {
      const d = JSON.parse(e.data);
      if (d.tasks?.length > 0) {
        const bestTask = d.tasks[0];
        setTask(bestTask);
        // Fetch route profile for the chart
        fetchRouteProfile(bestTask.turnpoints, homePosition[1], homePosition[0], selectedDate, modelRun)
          .then(setRouteProfile)
          .catch((err) => console.warn("Route profile fetch failed:", err));
      }
      es.close();
      setLoading(false);
      setLoadingStage("");
    });

    es.addEventListener("error", (e) => {
      if (es.readyState === EventSource.CLOSED) return;
      // Check if it's a custom error event with data
      const me = e as MessageEvent;
      if (me.data) {
        try {
          const d = JSON.parse(me.data);
          setError(d.error || "Task optimization failed");
        } catch {
          setError("Task optimization failed");
        }
      } else {
        setError("Connection to task optimizer lost");
      }
      es.close();
      setLoading(false);
      setLoadingStage("");
    });
  };

  return (
    <div className="h-screen flex flex-col">
      {/* Header */}
      <header className="bg-gray-950 text-white px-5 py-2.5 flex items-center justify-between shrink-0 border-b border-gray-800/60">
        <div className="flex items-center gap-3">
          <h1 className="text-base font-bold tracking-tight text-white">Flightbit</h1>
          <span className="text-[11px] text-gray-500 tracking-wide uppercase">
            Soaring Task Planner
          </span>
        </div>
        <div className="flex items-center gap-2">
          <input
            type="date"
            value={selectedDate}
            onChange={(e) => setSelectedDate(e.target.value)}
            className="bg-gray-900 text-gray-200 text-sm px-2.5 py-1.5 rounded-lg border border-gray-700/60 focus:border-blue-500 focus:outline-none hover:border-gray-600 transition-colors"
          />
          <select
            value={modelRun}
            onChange={(e) => setModelRun(e.target.value)}
            className="bg-gray-900 text-gray-200 text-sm px-2.5 py-1.5 rounded-lg border border-gray-700/60 focus:border-blue-500 focus:outline-none hover:border-gray-600 transition-colors"
          >
            <option value="00z">8pm EDT</option>
            <option value="06z">2am EDT</option>
            <option value="12z">8am EDT</option>
            <option value="18z">2pm EDT</option>
          </select>
          <button
            onClick={loadForecast}
            disabled={loading}
            className="bg-blue-600 hover:bg-blue-500 disabled:bg-blue-600/40 disabled:text-white/60 text-white text-sm font-medium px-5 py-1.5 rounded-lg transition-colors"
          >
            {loading ? "Loading..." : "Load Forecast"}
          </button>
        </div>
      </header>

      {/* Main content: map + panel + chart */}
      <div className="flex flex-col flex-1 overflow-hidden">
        <div className="flex flex-1 overflow-hidden">
          {/* Map */}
          <div className="flex-1 min-w-0">
            <TaskMap
              forecastCells={cells}
              task={task}
              turnpoints={turnpoints}
              airspace={airspace}
              homePosition={homePosition}
              onHomeChange={setHomePosition}
              hoverPoint={hoverPoint}
            />
          </div>

          {/* Side panel */}
          <div className="hidden md:block w-[380px] shrink-0">
            <ForecastPanel
              forecast={forecast}
              task={task}
              loading={loading}
              loadingStage={loadingStage}
              error={error}
              homeName={homeName}
            />
          </div>
        </div>

        {/* Route cross-section chart */}
        {routeProfile && task && (
          <div className="shrink-0">
            <RouteProfile
              profile={routeProfile}
              task={task}
              onHover={setHoverPoint}
            />
          </div>
        )}
      </div>
    </div>
  );
}
