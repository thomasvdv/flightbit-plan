"use client";

import { useEffect, useRef, useState } from "react";
import mapboxgl from "mapbox-gl";
import "mapbox-gl/dist/mapbox-gl.css";
import type {
  ForecastCell,
  LandableField,
  TaskRecommendation,
  TurnpointData,
  AirspaceResponse,
} from "@/lib/api";

const MAPBOX_TOKEN = process.env.NEXT_PUBLIC_MAPBOX_TOKEN || "";

/** Map quality score (0–10) to an RGBA color for the thermal overlay canvas. */
function qualityToRgba(q: number): [number, number, number, number] {
  if (q <= 0.5) return [0, 0, 0, 0];
  // Color stops: blue(1) → green(3) → yellow(5) → orange(7) → red(9)
  const stops: [number, number, number, number, number][] = [
    //  q,    R,   G,   B,   A
    [0.5,   0,   0,   0,   0],
    [1,    59, 130, 246, 120],
    [3,    34, 197,  94, 150],
    [5,   234, 179,   8, 165],
    [7,   249, 115,  22, 180],
    [9,   239,  68,  68, 195],
    [10,  220,  38,  38, 210],
  ];
  for (let i = 1; i < stops.length; i++) {
    if (q <= stops[i][0]) {
      const t = (q - stops[i - 1][0]) / (stops[i][0] - stops[i - 1][0]);
      return [
        Math.round(stops[i - 1][1] + t * (stops[i][1] - stops[i - 1][1])),
        Math.round(stops[i - 1][2] + t * (stops[i][2] - stops[i - 1][2])),
        Math.round(stops[i - 1][3] + t * (stops[i][3] - stops[i - 1][3])),
        Math.round(stops[i - 1][4] + t * (stops[i][4] - stops[i - 1][4])),
      ];
    }
  }
  return [220, 38, 38, 210];
}

/** Render forecast cells into a canvas image for use as a Mapbox image source.
 *  No canvas blur applied — Mapbox raster interpolation provides smooth display. */
function renderThermalCanvas(
  cells: ForecastCell[],
  bounds: { minLat: number; maxLat: number; minLon: number; maxLon: number },
): HTMLCanvasElement {
  const latRange = bounds.maxLat - bounds.minLat;
  const lonRange = bounds.maxLon - bounds.minLon;

  // Use ImageData for direct pixel writes — much faster than fillRect per cell.
  // Resolution: 1 pixel per ~0.015° ≈ 1.5km — roughly 2x the HRRR grid for
  // clean rendering without aliasing artifacts.
  const PX_PER_DEG = 66;
  const w = Math.round(lonRange * PX_PER_DEG);
  const h = Math.round(latRange * PX_PER_DEG);

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const imageData = ctx.createImageData(w, h);
  const data = imageData.data;

  // Build a fast spatial lookup: snap each cell to its nearest pixel
  // and store the quality value. Then fill the canvas from this grid.
  const grid = new Float32Array(w * h);

  for (const cell of cells) {
    const px = Math.round(((cell.lon - bounds.minLon) / lonRange) * (w - 1));
    const py = Math.round(((bounds.maxLat - cell.lat) / latRange) * (h - 1));
    if (px >= 0 && px < w && py >= 0 && py < h) {
      grid[py * w + px] = cell.quality_score;
    }
  }

  // Spread cell values to fill gaps — each cell covers ~2px at this resolution,
  // so fill a 2px radius around each point.
  const filled = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = grid[y * w + x];
      if (v > 0) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
              if (filled[ny * w + nx] < v) filled[ny * w + nx] = v;
            }
          }
        }
      }
    }
  }

  // Write RGBA pixels
  for (let i = 0; i < w * h; i++) {
    const [r, g, b, a] = qualityToRgba(filled[i]);
    const off = i * 4;
    data[off] = r;
    data[off + 1] = g;
    data[off + 2] = b;
    data[off + 3] = a;
  }

  ctx.putImageData(imageData, 0, 0);
  return canvas;
}

const LEGEND_ITEMS = [
  { label: "Weak", color: "#3b82f6", score: "0–2" },
  { label: "Moderate", color: "#22c55e", score: "3–4" },
  { label: "Good", color: "#eab308", score: "5–6" },
  { label: "Strong", color: "#f97316", score: "7–8" },
  { label: "Excellent", color: "#ef4444", score: "9–10" },
];

interface TaskMapProps {
  forecastCells: ForecastCell[];
  task: TaskRecommendation | null;
  turnpoints: TurnpointData[];
  airspace: AirspaceResponse | null;
  homePosition: [number, number]; // [lng, lat]
  onHomeChange: (pos: [number, number]) => void;
  hoverPoint: { lat: number; lon: number; landables: LandableField[] } | null;
}

export default function TaskMap({
  forecastCells,
  task,
  turnpoints,
  airspace,
  homePosition,
  onHomeChange,
  hoverPoint,
}: TaskMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<mapboxgl.Map | null>(null);
  const markersRef = useRef<mapboxgl.Marker[]>([]);
  const homeMarkerRef = useRef<mapboxgl.Marker | null>(null);
  const onHomeChangeRef = useRef(onHomeChange);
  onHomeChangeRef.current = onHomeChange;
  const turnpointsRef = useRef(turnpoints);
  turnpointsRef.current = turnpoints;
  const [mapReady, setMapReady] = useState(false);
  const [showLegend, setShowLegend] = useState(true);

  // Initialize map
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    if (!MAPBOX_TOKEN) return;

    mapboxgl.accessToken = MAPBOX_TOKEN;

    const map = new mapboxgl.Map({
      container: containerRef.current,
      style: "mapbox://styles/mapbox/dark-v11",
      center: homePosition,
      zoom: 7.5,
    });

    map.addControl(new mapboxgl.NavigationControl(), "top-right");

    // Draggable home marker
    const homeMarker = new mapboxgl.Marker({ color: "#ef4444", draggable: true })
      .setLngLat(homePosition)
      .setPopup(new mapboxgl.Popup().setText("Home — drag to move"))
      .addTo(map);

    homeMarker.on("dragend", () => {
      const lngLat = homeMarker.getLngLat();
      // Snap to nearest waypoint
      const tps = turnpointsRef.current;
      if (tps.length > 0) {
        let bestDist = Infinity;
        let bestTp = tps[0];
        for (const tp of tps) {
          const dlat = tp.lat - lngLat.lat;
          const dlon = tp.lon - lngLat.lng;
          const d = dlat * dlat + dlon * dlon;
          if (d < bestDist) {
            bestDist = d;
            bestTp = tp;
          }
        }
        homeMarker.setLngLat([bestTp.lon, bestTp.lat]);
        homeMarker.setPopup(new mapboxgl.Popup().setText(`Home: ${bestTp.name}`));
        onHomeChangeRef.current([bestTp.lon, bestTp.lat]);
      } else {
        onHomeChangeRef.current([lngLat.lng, lngLat.lat]);
      }
    });

    homeMarkerRef.current = homeMarker;

    map.on("load", () => {
      // Thermal image source will be created lazily when forecast data arrives.
      // Invisible circle layer for click interaction
      map.addSource("thermal-grid", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "thermal-click",
        type: "circle",
        source: "thermal-grid",
        paint: {
          "circle-radius": 10,
          "circle-opacity": 0,
        },
      });

      // Popup on click
      map.on("click", "thermal-click", (e) => {
        if (!e.features?.[0]) return;
        const p = e.features[0].properties!;
        new mapboxgl.Popup()
          .setLngLat(e.lngLat)
          .setHTML(
            `<div style="font-size:12px;line-height:1.5">` +
            `<b>Quality:</b> ${p.quality}/10<br/>` +
            `<b>Climb:</b> ${p.climb_kt} kt<br/>` +
            `<b>BL Top:</b> ${p.bl_ft} ft<br/>` +
            `<b>Wind:</b> ${p.wind_kt} kt</div>`
          )
          .addTo(map);
      });
      map.on("mouseenter", "thermal-click", () => {
        map.getCanvas().style.cursor = "pointer";
      });
      map.on("mouseleave", "thermal-click", () => {
        map.getCanvas().style.cursor = "";
      });

      // Task route
      map.addSource("task-route", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "task-route-line",
        type: "line",
        source: "task-route",
        paint: {
          "line-color": "#ffffff",
          "line-width": 2.5,
          "line-dasharray": [3, 2],
        },
      });

      // Airspace
      map.addSource("airspace-polygons", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "airspace-fill",
        type: "fill",
        source: "airspace-polygons",
        paint: {
          "fill-color": [
            "match",
            ["get", "class"],
            "B", "#ef4444",
            "C", "#8b5cf6",
            "#6b7280",
          ],
          "fill-opacity": 0.12,
        },
      });
      map.addLayer({
        id: "airspace-outline",
        type: "line",
        source: "airspace-polygons",
        paint: {
          "line-color": [
            "match",
            ["get", "class"],
            "B", "#ef4444",
            "C", "#a78bfa",
            "#9ca3af",
          ],
          "line-width": 1,
          "line-dasharray": [4, 3],
          "line-opacity": 0.6,
        },
      });

      // Turnpoint markers — rendered as circles via GeoJSON (performant for 443 points)
      map.addSource("turnpoint-markers", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "turnpoints-circle",
        type: "circle",
        source: "turnpoint-markers",
        paint: {
          "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 2, 9, 4, 12, 7],
          "circle-color": [
            "case",
            ["get", "is_control_point"], "#22d3ee",
            "#94a3b8",
          ],
          "circle-stroke-width": 1,
          "circle-stroke-color": "#1e293b",
          "circle-opacity": ["interpolate", ["linear"], ["zoom"], 6, 0.3, 8, 0.7],
        },
        minzoom: 7,
      });
      map.addLayer({
        id: "turnpoints-label",
        type: "symbol",
        source: "turnpoint-markers",
        layout: {
          "text-field": ["get", "name"],
          "text-size": ["interpolate", ["linear"], ["zoom"], 7, 9, 10, 12],
          "text-offset": [0, 1.0],
          "text-anchor": "top",
          "text-optional": true,
          "text-allow-overlap": false,
          "text-font": ["DIN Pro Medium", "Arial Unicode MS Regular"],
        },
        paint: {
          "text-color": "#e2e8f0",
          "text-halo-color": "#000000",
          "text-halo-width": 1.5,
        },
        minzoom: 7.5,
      });

      // Popup on turnpoint click
      map.on("click", "turnpoints-circle", (e) => {
        if (!e.features?.[0]) return;
        const p = e.features[0].properties!;
        new mapboxgl.Popup()
          .setLngLat(e.lngLat)
          .setHTML(
            `<div style="font-size:12px;line-height:1.6">` +
            `<b>${p.name}</b> ${p.code ? `(${p.code})` : ""}<br/>` +
            `${p.elevation_ft} ft · ${p.distance_nm} nm from 3B3<br/>` +
            (p.runway_length_ft ? `Runway: ${p.runway_length_ft} ft · ${p.landability}<br/>` : "") +
            (p.frequency ? `${p.frequency} MHz` : "") +
            `</div>`
          )
          .addTo(map);
      });
      map.on("mouseenter", "turnpoints-circle", () => {
        map.getCanvas().style.cursor = "pointer";
      });
      map.on("mouseleave", "turnpoints-circle", () => {
        map.getCanvas().style.cursor = "";
      });

      // Hover interaction sources (glider position + landable highlights)
      map.addSource("hover-glider", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "hover-glider-circle",
        type: "circle",
        source: "hover-glider",
        paint: {
          "circle-radius": 8,
          "circle-color": "#fbbf24",
          "circle-stroke-width": 2,
          "circle-stroke-color": "#ffffff",
        },
      });

      map.addSource("hover-landables", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "hover-landables-circle",
        type: "circle",
        source: "hover-landables",
        paint: {
          "circle-radius": 7,
          "circle-color": "#22c55e",
          "circle-stroke-width": 2,
          "circle-stroke-color": "#ffffff",
        },
      });
      map.addLayer({
        id: "hover-landables-label",
        type: "symbol",
        source: "hover-landables",
        layout: {
          "text-field": ["get", "name"],
          "text-size": 11,
          "text-offset": [0, 1.2],
          "text-anchor": "top",
          "text-font": ["DIN Pro Medium", "Arial Unicode MS Regular"],
        },
        paint: {
          "text-color": "#22c55e",
          "text-halo-color": "#000000",
          "text-halo-width": 1.5,
        },
      });

      setMapReady(true);
    });

    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      setMapReady(false);
    };
  }, []);

  // Update hover point (glider position + reachable landables)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    const gliderSource = map.getSource("hover-glider") as mapboxgl.GeoJSONSource;
    const landableSource = map.getSource("hover-landables") as mapboxgl.GeoJSONSource;
    if (!gliderSource || !landableSource) return;

    if (!hoverPoint) {
      gliderSource.setData({ type: "FeatureCollection", features: [] });
      landableSource.setData({ type: "FeatureCollection", features: [] });
      return;
    }

    gliderSource.setData({
      type: "FeatureCollection",
      features: [{
        type: "Feature",
        geometry: { type: "Point", coordinates: [hoverPoint.lon, hoverPoint.lat] },
        properties: {},
      }],
    });

    landableSource.setData({
      type: "FeatureCollection",
      features: hoverPoint.landables.map((f) => ({
        type: "Feature" as const,
        geometry: { type: "Point" as const, coordinates: [f.lon, f.lat] },
        properties: { name: f.name },
      })),
    });
  }, [hoverPoint, mapReady]);

  // Update turnpoint markers
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || turnpoints.length === 0) return;

    const features = turnpoints.map((tp) => ({
      type: "Feature" as const,
      geometry: {
        type: "Point" as const,
        coordinates: [tp.lon, tp.lat],
      },
      properties: {
        name: tp.name,
        code: tp.code,
        elevation_ft: tp.elevation_ft,
        distance_nm: tp.distance_nm,
        is_control_point: tp.is_control_point,
        runway_length_ft: tp.runway_length_ft,
        landability: tp.landability,
        frequency: tp.frequency,
      },
    }));

    const source = map.getSource("turnpoint-markers") as mapboxgl.GeoJSONSource;
    if (source) {
      source.setData({ type: "FeatureCollection", features });
    }
  }, [turnpoints, mapReady]);

  // Update thermal overlay (smooth image + invisible click layer)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || forecastCells.length === 0) return;

    // Compute bounds
    let minLat = 90, maxLat = -90, minLon = 180, maxLon = -180;
    for (const c of forecastCells) {
      if (c.lat < minLat) minLat = c.lat;
      if (c.lat > maxLat) maxLat = c.lat;
      if (c.lon < minLon) minLon = c.lon;
      if (c.lon > maxLon) maxLon = c.lon;
    }
    const pad = 0.05;
    minLat -= pad; maxLat += pad; minLon -= pad; maxLon += pad;

    const canvas = renderThermalCanvas(forecastCells, { minLat, maxLat, minLon, maxLon });
    const dataUrl = canvas.toDataURL();
    const coords: [[number, number], [number, number], [number, number], [number, number]] = [
      [minLon, maxLat],
      [maxLon, maxLat],
      [maxLon, minLat],
      [minLon, minLat],
    ];

    // Create or update image source
    const existing = map.getSource("thermal-image") as mapboxgl.ImageSource | undefined;
    if (existing) {
      existing.updateImage({ url: dataUrl, coordinates: coords });
    } else {
      map.addSource("thermal-image", {
        type: "image",
        url: dataUrl,
        coordinates: coords,
      });
      // Insert below the click layer so labels stay on top
      map.addLayer(
        {
          id: "thermal-heatmap",
          type: "raster",
          source: "thermal-image",
          paint: { "raster-opacity": 0.85, "raster-fade-duration": 0 },
        },
        "thermal-click", // insert below click layer
      );

      // Mask thermals over water — nobody flies gliders over the ocean.
      // Uses the base style's "water" source-layer from the composite tileset
      // to paint an opaque fill on top of the thermal raster.
      let waterColor = "#080e1c"; // fallback matching dark-v11
      try {
        const existing = map.getPaintProperty("water", "fill-color");
        if (existing) waterColor = existing as string;
      } catch { /* layer name may vary */ }
      map.addLayer(
        {
          id: "water-mask",
          type: "fill",
          source: "composite",
          "source-layer": "water",
          paint: {
            "fill-color": waterColor,
            "fill-opacity": 1,
          },
        },
        "thermal-click",
      );
    }

    // Update invisible click layer
    const features = forecastCells.map((cell) => ({
      type: "Feature" as const,
      geometry: {
        type: "Point" as const,
        coordinates: [cell.lon, cell.lat],
      },
      properties: {
        quality: cell.quality_score,
        climb_kt: cell.climb_rate_kt,
        bl_ft: cell.bl_top_ft,
        wind_kt: cell.wind_speed_kt,
      },
    }));
    const gjSource = map.getSource("thermal-grid") as mapboxgl.GeoJSONSource;
    if (gjSource) {
      gjSource.setData({ type: "FeatureCollection", features });
    }
  }, [forecastCells, mapReady]);

  // Update task route
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;

    // Clear previous turnpoint markers
    for (const m of markersRef.current) m.remove();
    markersRef.current = [];

    const features: GeoJSON.Feature[] = [];

    if (task) {
      const coords: [number, number][] = [];
      for (const leg of task.legs) {
        if (coords.length === 0) {
          const fromTp = turnpoints.find((t) => t.name === leg.from);
          coords.push(fromTp ? [fromTp.lon, fromTp.lat] : homePosition);
        }
        const toTp = turnpoints.find((t) => t.name === leg.to);
        coords.push(toTp ? [toTp.lon, toTp.lat] : homePosition);
      }

      if (coords.length > 1) {
        features.push({
          type: "Feature",
          geometry: { type: "LineString", coordinates: coords },
          properties: {},
        });
      }

      for (const tpName of task.turnpoints) {
        const tp = turnpoints.find((t) => t.name === tpName);
        if (tp) {
          const marker = new mapboxgl.Marker({ color: "#ffffff", scale: 0.7 })
            .setLngLat([tp.lon, tp.lat])
            .setPopup(
              new mapboxgl.Popup().setHTML(
                `<strong>${tp.name}</strong><br/>${tp.distance_nm} nm from Sterling`
              )
            )
            .addTo(map);
          markersRef.current.push(marker);
        }
      }
    }

    const source = map.getSource("task-route") as mapboxgl.GeoJSONSource;
    if (source) {
      source.setData({ type: "FeatureCollection", features });
    }
  }, [task, turnpoints, mapReady]);

  // Update airspace
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady || !airspace) return;

    const source = map.getSource("airspace-polygons") as mapboxgl.GeoJSONSource;
    if (source) {
      source.setData(airspace);
    }
  }, [airspace, mapReady]);

  if (!MAPBOX_TOKEN) {
    return (
      <div className="w-full h-full min-h-[400px] bg-gray-100 flex items-center justify-center">
        <div className="text-center text-gray-500 p-8 max-w-md">
          <p className="text-lg font-medium mb-2">Map unavailable</p>
          <p className="text-sm">
            Set <code className="bg-gray-200 px-1 rounded">NEXT_PUBLIC_MAPBOX_TOKEN</code> in{" "}
            <code className="bg-gray-200 px-1 rounded">frontend/.env.local</code> to enable
            the map.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="relative w-full h-full min-h-[400px]">
      <div ref={containerRef} className="w-full h-full" />

      {/* Legend */}
      {showLegend && forecastCells.length > 0 && (
        <div className="absolute bottom-6 left-3 bg-gray-950/90 backdrop-blur-md text-white rounded-xl px-3.5 py-2.5 text-xs shadow-xl border border-gray-800/40">
          <div className="flex items-center justify-between mb-2">
            <span className="font-semibold text-[10px] uppercase tracking-widest text-gray-400">
              Thermal Quality
            </span>
            <button
              onClick={() => setShowLegend(false)}
              className="text-gray-500 hover:text-white ml-4 text-sm leading-none transition-colors"
            >
              &times;
            </button>
          </div>
          <div className="space-y-1">
            {LEGEND_ITEMS.map((item) => (
              <div key={item.label} className="flex items-center gap-2">
                <span
                  className="w-2.5 h-2.5 rounded-sm inline-block shrink-0"
                  style={{ backgroundColor: item.color }}
                />
                <span className="text-gray-300 text-[11px]">{item.label}</span>
                <span className="text-gray-600 text-[11px] ml-auto tabular-nums">{item.score}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
