// App-specific configuration. Everything else in web/ is shared with MELLAN.
// Parameter defaults are read from the Python dataclass at start-up, so the
// CLI and the web app can never disagree about them.
export default {
  id: "ward",
  name: "WARD",
  tagline: "White-line woodcut portraits",
  pyFile: "woodcut_scratchboard.py",
  pyModule: "woodcut_scratchboard",
  pyParams: "WoodcutParams",
  pyRender: "render_woodcut_scratchboard",
  outputSuffix: "woodcut",
  busyText: "Carving…",
  params: [
    { key: "line_period", label: "Gouge spacing", min: 6, max: 20, step: 0.5, unit: "px",
      help: "Higher is bolder, lower is finer" },
    { key: "warp_strength", label: "Relief warp", min: 0, max: 50, step: 1, unit: "px",
      help: "How strongly gouges bend over the face" },
    { key: "white_clip", label: "White point", min: 0.5, max: 0.95, step: 0.01,
      help: "Lower turns more of the face to paper white" },
    { key: "black_clip", label: "Black point", min: 0, max: 0.4, step: 0.01,
      help: "Higher turns more shadow to solid ink" },
    { key: "contrast_gamma", label: "Contrast gamma", min: 0.6, max: 2, step: 0.05, advanced: true },
    { key: "wobble", label: "Gouge wobble", min: 0, max: 6, step: 0.1, unit: "px", advanced: true },
    { key: "primary_angle", label: "Gouge angle", min: -45, max: 45, step: 1, unit: "°", advanced: true },
    { key: "speckle_density", label: "Paper speckle", min: 0, max: 0.006, step: 0.0002, advanced: true,
      help: "Pinholes of paper showing through the ink" },
    { key: "border_frac", label: "Frame width", min: 0, max: 0.08, step: 0.002, advanced: true },
    { key: "work_dim", label: "Resolution", min: 800, max: 2400, step: 100, unit: "px", advanced: true,
      help: "Longest edge of the output" },
    { key: "seed", label: "Seed", min: 0, max: 99, step: 1, advanced: true },
  ],
};
