// Colours. Categorical slots follow the dataviz reference palette (validated for colour-vision
// deficiencies, light and dark). Categories get slots in a fixed order (by count over the whole
// dataset, from the server), never by rank in the current view; past 8 they are "Other".

const dark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;

export const CATEGORICAL = dark
  ? ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
  : ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
export const OTHER = dark ? "#6b6b6b" : "#b5b5b5";
export const TEXT = dark ? "#efefef" : "#191919";
export const TEXT2 = dark ? "#9c9c9c" : "#666666";
export const GRID = dark ? "#2a2a2a" : "#ececec";
export const SURFACE = dark ? "#191919" : "#ffffff";

// Sequential (magnitude): one hue, light -> dark (blue ramp, steps 250..700).
export const SEQUENTIAL = [
  [0, "#84b9f3"], [0.2, "#519ced"], [0.4, "#257de0"], [0.6, "#1b64be"], [0.8, "#0f4a96"], [1, "#0e3d7e"],
];

export function categoryColor(value, categories) {
  const i = categories.indexOf(value);
  return i >= 0 && i < CATEGORICAL.length ? CATEGORICAL[i] : OTHER;
}

// Band colour from its pivot wavelength [Angstrom]: fixed wavelength ranges, each its own slot,
// so a band keeps its colour in every survey (u violet ... far infrared aqua). Bands are also
// told apart by marker shape and the legend, never by colour alone.
const BAND_RANGES = [
  [3000, "#e24d8b"],   // < 300 nm: ultraviolet (magenta)
  [4000, "#6a4ce2"],   // 300-400 nm: u (violet)
  [5200, "#257de0"],   // 400-520 nm: g (blue)
  [6400, "#008a17"],   // 520-640 nm: r (green)
  [7800, "#f2a600"],   // 640-780 nm: i (yellow)
  [9500, "#f47230"],   // 780-950 nm: z / y (orange)
  [16000, "#ec4647"],  // 0.95-1.6 um: near infrared (red)
  [Infinity, "#00b894"], // > 1.6 um: infrared (aqua)
];
const SYMBOLS = ["circle", "square", "diamond", "triangle-up", "triangle-down", "cross", "x", "star"];

export function bandColor(pivot) {
  if (pivot === null || pivot === undefined || Number.isNaN(pivot)) return OTHER;
  for (const [hi, c] of BAND_RANGES) if (pivot < hi) return c;
  return OTHER;
}

export function bandSymbol(index) { return SYMBOLS[index % SYMBOLS.length]; }

export function plotLayout(extra = {}) {
  return {
    paper_bgcolor: SURFACE, plot_bgcolor: SURFACE, font: { color: TEXT, size: 12 },
    margin: { l: 60, r: 20, t: 30, b: 50 }, hovermode: "closest",
    xaxis: { gridcolor: GRID, zerolinecolor: GRID, linecolor: TEXT2 },
    yaxis: { gridcolor: GRID, zerolinecolor: GRID, linecolor: TEXT2 },
    legend: { itemsizing: "constant" },
    ...extra,
  };
}

export const PLOT_CONFIG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage"] };
