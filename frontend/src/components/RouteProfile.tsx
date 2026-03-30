"use client";

import { useCallback, useEffect, useRef } from "react";
import type { LandableField, RouteProfileResponse, TaskRecommendation } from "@/lib/api";

function utcToEdt(utcHr: number): string {
  const edt = ((utcHr - 4) % 24 + 24) % 24;
  const h = Math.floor(edt);
  const m = Math.round((edt - h) * 60);
  const period = h >= 12 ? "pm" : "am";
  const hr = h > 12 ? h - 12 : h === 0 ? 12 : h;
  return m > 0 ? `${hr}:${String(m).padStart(2, "0")}${period}` : `${hr}${period}`;
}

/** Parse task start_time_utc like "14:00z" to decimal hours. */
function parseUtcTime(s: string): number {
  const cleaned = s.replace(/z$/i, "");
  const [h, m] = cleaned.split(":").map(Number);
  return h + (m || 0) / 60;
}

/** Thermal strength color (climb_kt → rgba). */
function thermalColor(kt: number): string {
  if (kt <= 0) return "rgba(30,40,60,0.95)";
  if (kt < 1) return "rgba(50,80,140,0.85)";
  if (kt < 2) return "rgba(40,140,100,0.85)";
  if (kt < 3) return "rgba(120,180,40,0.85)";
  if (kt < 4) return "rgba(220,160,20,0.85)";
  if (kt < 6) return "rgba(220,100,20,0.85)";
  return "rgba(200,40,30,0.85)";
}

/** Interpolate a value between two hourly data sets based on fractional hour. */
function lerpHourly(
  profile: RouteProfileResponse,
  pointIdx: number,
  timeUtc: number,
  field: "climb_kt" | "bl_top_ft" | "wind_speed_kt" | "quality",
): number {
  const hours = profile.hours;
  if (hours.length === 0) return 0;

  // Clamp to available range
  if (timeUtc <= hours[0].hour_utc) return hours[0].points[pointIdx]?.[field] ?? 0;
  if (timeUtc >= hours[hours.length - 1].hour_utc)
    return hours[hours.length - 1].points[pointIdx]?.[field] ?? 0;

  // Find bracketing hours
  for (let i = 0; i < hours.length - 1; i++) {
    if (timeUtc >= hours[i].hour_utc && timeUtc <= hours[i + 1].hour_utc) {
      const t =
        (timeUtc - hours[i].hour_utc) /
        (hours[i + 1].hour_utc - hours[i].hour_utc);
      const v0 = hours[i].points[pointIdx]?.[field] ?? 0;
      const v1 = hours[i + 1].points[pointIdx]?.[field] ?? 0;
      return v0 + t * (v1 - v0);
    }
  }
  return hours[hours.length - 1].points[pointIdx]?.[field] ?? 0;
}

interface Props {
  profile: RouteProfileResponse;
  task: TaskRecommendation;
  onHover?: (point: { lat: number; lon: number; landables: LandableField[] } | null) => void;
}

export default function RouteProfile({ profile, task, onHover }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // Store layout info for mouse interaction
  const layoutRef = useRef<{
    startUtc: number;
    endUtc: number;
    marginLeft: number;
    plotW: number;
    cumDist: number[];
    cumTime: number[];
  } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !profile.hours.length || !task.legs.length) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    const W = rect.width;
    const H = rect.height;
    const MARGIN = { top: 10, right: 16, bottom: 36, left: 50 };
    const plotW = W - MARGIN.left - MARGIN.right;
    const plotH = H - MARGIN.top - MARGIN.bottom;

    // Task timing: build distance → passage time mapping
    const startUtc = parseUtcTime(task.start_time_utc);
    const cumDist: number[] = [0];
    const cumTime: number[] = [startUtc]; // decimal hours UTC
    for (const leg of task.legs) {
      cumDist.push(cumDist[cumDist.length - 1] + leg.distance_km);
      cumTime.push(cumTime[cumTime.length - 1] + leg.time_min / 60);
    }
    const totalDist = profile.total_distance_km;
    const taskEndUtc = cumTime[cumTime.length - 1];

    // Passage time for a given distance along route
    function passageTimeUtc(dist: number): number {
      for (let i = 0; i < cumDist.length - 1; i++) {
        if (dist <= cumDist[i + 1]) {
          const frac =
            cumDist[i + 1] - cumDist[i] > 0
              ? (dist - cumDist[i]) / (cumDist[i + 1] - cumDist[i])
              : 0;
          return cumTime[i] + frac * (cumTime[i + 1] - cumTime[i]);
        }
      }
      return taskEndUtc;
    }

    // Axes
    const maxAlt = Math.max(
      ...profile.hours.flatMap((h) => h.points.map((p) => p.bl_top_ft)),
      3000,
    );
    const altCeil = Math.ceil(maxAlt / 2000) * 2000 + 1000;

    const xScale = (utcHr: number) =>
      MARGIN.left + ((utcHr - startUtc) / (taskEndUtc - startUtc)) * plotW;
    const yScale = (ft: number) =>
      MARGIN.top + plotH - (ft / altCeil) * plotH;

    // Clear
    ctx.fillStyle = "#0a0d14";
    ctx.fillRect(0, 0, W, H);

    // Draw thermal cross-section: for each sample point, draw a vertical
    // colored column at its passage time, from ground to BL top.
    const points = profile.hours[0]?.points ?? [];
    const nPts = points.length;

    for (let i = 0; i < nPts - 1; i++) {
      const dist = points[i].dist_km;
      const distNext = points[i + 1].dist_km;
      const tUtc = passageTimeUtc(dist);
      const tUtcNext = passageTimeUtc(distNext);

      const climb = lerpHourly(profile, i, tUtc, "climb_kt");
      const blTop = lerpHourly(profile, i, tUtc, "bl_top_ft");

      const x1 = xScale(tUtc);
      const x2 = xScale(tUtcNext);
      const barW = Math.max(x2 - x1, 1);

      // Thermal fill from ground to BL top
      const yTop = yScale(blTop);
      const yBot = yScale(0);
      const gradient = ctx.createLinearGradient(0, yTop, 0, yBot);
      gradient.addColorStop(0, thermalColor(climb));
      gradient.addColorStop(1, thermalColor(climb * 0.3));
      ctx.fillStyle = gradient;
      ctx.fillRect(x1, yTop, barW, yBot - yTop);
    }

    // Terrain profile — filled polygon along the bottom
    const terrainGrad = ctx.createLinearGradient(0, yScale(0), 0, yScale(altCeil * 0.3));
    terrainGrad.addColorStop(0, "rgba(60,50,35,0.95)");
    terrainGrad.addColorStop(1, "rgba(45,55,35,0.90)");
    ctx.fillStyle = terrainGrad;
    ctx.beginPath();
    // Start at bottom-left
    ctx.moveTo(xScale(startUtc), yScale(0));
    for (let i = 0; i < nPts; i++) {
      const tUtc = passageTimeUtc(points[i].dist_km);
      const terrFt = points[i].terrain_ft ?? 0;
      ctx.lineTo(xScale(tUtc), yScale(terrFt));
    }
    // Close along the bottom
    ctx.lineTo(xScale(taskEndUtc), yScale(0));
    ctx.closePath();
    ctx.fill();

    // Terrain outline
    ctx.strokeStyle = "rgba(120,110,80,0.7)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < nPts; i++) {
      const tUtc = passageTimeUtc(points[i].dist_km);
      const terrFt = points[i].terrain_ft ?? 0;
      const x = xScale(tUtc);
      const y = yScale(terrFt);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // BL top line at passage time
    ctx.strokeStyle = "#000";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let i = 0; i < nPts; i++) {
      const tUtc = passageTimeUtc(points[i].dist_km);
      const blTop = lerpHourly(profile, i, tUtc, "bl_top_ft");
      const x = xScale(tUtc);
      const y = yScale(blTop);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    // White accent on top
    ctx.strokeStyle = "rgba(255,255,255,0.6)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < nPts; i++) {
      const tUtc = passageTimeUtc(points[i].dist_km);
      const blTop = lerpHourly(profile, i, tUtc, "bl_top_ft");
      const x = xScale(tUtc);
      const y = yScale(blTop);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Turnpoint markers (vertical dashed lines at estimated passage time)
    ctx.strokeStyle = "rgba(255,255,255,0.5)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    for (let i = 1; i < profile.turnpoint_names.length - 1; i++) {
      const tpTime = passageTimeUtc(profile.turnpoint_distances_km[i]);
      const x = xScale(tpTime);
      ctx.beginPath();
      ctx.moveTo(x, MARGIN.top);
      ctx.lineTo(x, MARGIN.top + plotH);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Turnpoint labels
    ctx.fillStyle = "rgba(255,255,255,0.8)";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    for (let i = 0; i < profile.turnpoint_names.length; i++) {
      const tpTime = passageTimeUtc(profile.turnpoint_distances_km[i]);
      const x = xScale(tpTime);
      const name = profile.turnpoint_names[i];
      // Shorten long names
      const label = name.length > 14 ? name.slice(0, 12) + "…" : name;
      if (i > 0 && i < profile.turnpoint_names.length - 1) {
        ctx.fillText(label, x, MARGIN.top + plotH + 30);
      }
    }

    // Y-axis (altitude)
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "right";
    for (let ft = 0; ft <= altCeil; ft += 2000) {
      const y = yScale(ft);
      ctx.fillText(`${(ft / 1000).toFixed(0)}k ft`, MARGIN.left - 6, y + 3);
      ctx.strokeStyle = "rgba(255,255,255,0.08)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(MARGIN.left, y);
      ctx.lineTo(MARGIN.left + plotW, y);
      ctx.stroke();
    }

    // X-axis (time EDT)
    ctx.textAlign = "center";
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.font = "10px system-ui, sans-serif";
    // Tick every 30 min
    const step = 0.5;
    for (
      let t = Math.ceil(startUtc / step) * step;
      t <= taskEndUtc;
      t += step
    ) {
      const x = xScale(t);
      ctx.fillText(utcToEdt(t), x, MARGIN.top + plotH + 14);
      ctx.strokeStyle = "rgba(255,255,255,0.06)";
      ctx.beginPath();
      ctx.moveTo(x, MARGIN.top);
      ctx.lineTo(x, MARGIN.top + plotH);
      ctx.stroke();
    }

    // Legend
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "left";
    const items = [
      { color: thermalColor(0.5), label: "<1 kt" },
      { color: thermalColor(1.5), label: "1-2" },
      { color: thermalColor(2.5), label: "2-3" },
      { color: thermalColor(3.5), label: "3-4" },
      { color: thermalColor(5), label: "4-6" },
      { color: thermalColor(7), label: "6+" },
    ];
    let lx = MARGIN.left;
    ctx.fillStyle = "rgba(255,255,255,0.4)";
    ctx.fillText("Climb:", lx, MARGIN.top + plotH + 30);
    lx += 38;
    for (const item of items) {
      ctx.fillStyle = item.color;
      ctx.fillRect(lx, MARGIN.top + plotH + 21, 12, 10);
      ctx.fillStyle = "rgba(255,255,255,0.5)";
      ctx.fillText(item.label, lx + 15, MARGIN.top + plotH + 30);
      lx += 42;
    }
    ctx.fillStyle = "rgba(255,255,255,0.4)";
    ctx.fillText("— BL Top", lx + 10, MARGIN.top + plotH + 30);

    // Store layout for mouse interaction
    layoutRef.current = {
      startUtc, endUtc: taskEndUtc,
      marginLeft: MARGIN.left, plotW,
      cumDist, cumTime,
    };
  }, [profile, task]);

  // Mouse hover handler — find nearest sample point and report position + landables
  const handleMouseMove = useCallback(
    (e: React.MouseEvent<HTMLCanvasElement>) => {
      if (!onHover || !layoutRef.current) return;
      const layout = layoutRef.current;
      const rect = e.currentTarget.getBoundingClientRect();
      const mx = e.clientX - rect.left;

      // Map mouse X → time UTC
      const frac = (mx - layout.marginLeft) / layout.plotW;
      if (frac < 0 || frac > 1) { onHover(null); return; }
      const timeUtc = layout.startUtc + frac * (layout.endUtc - layout.startUtc);

      // Time → distance along route
      let dist = 0;
      for (let i = 0; i < layout.cumTime.length - 1; i++) {
        if (timeUtc <= layout.cumTime[i + 1]) {
          const tf = layout.cumTime[i + 1] - layout.cumTime[i];
          const f = tf > 0 ? (timeUtc - layout.cumTime[i]) / tf : 0;
          dist = layout.cumDist[i] + f * (layout.cumDist[i + 1] - layout.cumDist[i]);
          break;
        }
        dist = layout.cumDist[layout.cumDist.length - 1];
      }

      // Find nearest sample point by distance
      const points = profile.hours[0]?.points ?? [];
      let bestIdx = 0;
      let bestDiff = Infinity;
      for (let i = 0; i < points.length; i++) {
        const d = Math.abs(points[i].dist_km - dist);
        if (d < bestDiff) { bestDiff = d; bestIdx = i; }
      }

      const pt = points[bestIdx];
      if (pt?.lat != null && pt?.lon != null) {
        // Get landables from the hour closest to the hover time
        const hourIdx = profile.hours.reduce((best, h, i) =>
          Math.abs(h.hour_utc - timeUtc) < Math.abs(profile.hours[best].hour_utc - timeUtc) ? i : best, 0);
        const landables = profile.hours[hourIdx]?.points[bestIdx]?.landables ?? [];
        onHover({ lat: pt.lat, lon: pt.lon, landables });
      }
    },
    [onHover, profile],
  );

  const handleMouseLeave = useCallback(() => {
    onHover?.(null);
  }, [onHover]);

  return (
    <canvas
      ref={canvasRef}
      className="w-full bg-gray-950 cursor-crosshair border-t border-gray-800/60"
      style={{ height: 200 }}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
    />
  );
}
