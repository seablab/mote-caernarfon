# Caernarfon & *Segontium* — 4-Era GIS Temporal Twin (`mote.gs` × Tornus)

A live, geographically surveyed **1:1 scale** digital archaeology & GIS temporal twin of **Caernarfon and Roman *Segontium* (North Wales, `EPSG:27700`)** built on top of [`@3merillon/mote`](https://github.com/3merillon/mote) (MIT License) and wrapped by [**Tornus**](https://github.com/seablab/tornus) with Runtime Dynamic **Staged Prefix Fusion (`SPxF`)**.

> **Inspiration & Attribution:** I built this showcase independently, taking inspiration from Peter Seabrook's [Esri Innovation Program](https://storymaps.arcgis.com/collections/63785929b75b4c7aa854e2bdea771397) entry, [*The Temporal Twin: Driving Unity with GIS – A Proof of Concept*](https://storymaps.arcgis.com/stories/10405931cb234bd084fd76af5e2cde65) (University of Maryland MSGIS, 2026), which demonstrated driving a spatially accurate 3D game engine directly from ArcGIS layers across the Eryri / Dinorwig landscape.

- **Quick Start (Download & Run):** [Jump straight to Quick Start](#quick-start)
- **Web showcase & interactive era switcher:** [lab.seabrook.co/tornus/#caernarfon](https://lab.seabrook.co/tornus/#caernarfon)
- **Tornus engine:** [github.com/seablab/tornus](https://github.com/seablab/tornus)
- **Upstream engine:** [`3merillon/mote`](https://github.com/3merillon/mote) (Gaussian splats generated on the GPU straight from a planetary density field in WebGPU)

<p align="center">
  <img src="docs/caernarfon-4era-timelapse.gif" alt="Locked-camera aerial timelapse clicking through 200 AD Roman, 1315 AD Medieval, 1890 Victorian, and 2026 Modern Caernarfon and Segontium" width="100%">
  <br>
  <em><b>One locked aerial camera (`SH 4747 6191`), 1,826 years on click:</b> Switching live between <code>200 AD Roman</code>, <code>1315 AD Medieval</code>, <code>1890 Victorian</code>, and <code>2026 Modern</code> without moving the camera. Try the interactive click-to-switch preview at <a href="https://lab.seabrook.co/tornus/#caernarfon">lab.seabrook.co/tornus/#caernarfon</a>.</em>
</p>

---

## What Is Built In

- **3-Tier Whole-Planet Earth Topography & Open Satellite Stack:**
  1. **Whole-Planet Earth (`6,371 km` radius sphere):** Global AWS Open Data Mapzen Terrarium elevation (`earth_dem.bin`) + NASA Blue Marble Next Generation (`earth_ortho.jpg`, Public Domain) + unified **Planetary Ocean Water** shading — zoom smoothly from street level in Caernarfon straight out to Anglesey, Wales, Great Britain, Ireland, and Europe with zero square lake or seam.
  2. **64 × 64 km North Wales Regional Patch:** Covers all of Anglesey (*Ynys Môn*), the full Menai Strait from Beaumaris & Bangor to Caernarfon Bay, *Ynys Llanddwyn*, Lleyn Peninsula, and the Snowdonia (*Eryri*) massif up to 1,048 m ODN (despiked via outer-ring median filter), draped with cloudless EU Copernicus Sentinel-2 L2A imagery (`ortho_regional.jpg`, `10 m/px`).
  3. **2 × 2 km 1.0 m Airborne LiDAR Core:** Welsh Government Natural Resources Wales `1.0 m` LiDAR DTM (`lidar_1m.bin`, OGL v3.0) paired with Copernicus Sentinel-2 L2A imagery (`ortho_core.jpg`) and photographed CC0 PBR ground micro-detail.
- **2,789 Conflict-Free Surveyed Building Footprints + Exact 1.0 m LiDAR DSM Heights:** OpenStreetMap API v0.6 (`2,079` footprints) fused with Overture Maps building footprints (`+733` gap-fill blocks, CDLA-Permissive-2.0 / ODbL) and Welsh Government `1.0 m` LiDAR DSM-minus-DTM eaves/ridge heights, cleaned by Tornus's `UrbanLayout` 2D spatial conflict resolver (`2,812 → 2,789` footprints, zero overlapping buildings, `2,610` shared terraced party walls and `6,859` street frontages tagged).
- **Street-Aware Architectural Facade PBR, 3D SDF Window Reveals & Pitched Welsh Slate Roofs:** World-space procedural facade shader in `src/shaders/props.wgsl` rendering solid masonry on shared party walls, dressed limestone corner quoins, painted Welsh front doors and multi-pane commercial shopfronts strictly on street-facing facades, raymarched 18 cm 3D stone window reveals with analytical reveal sun shadows, 3D interior room parallax, grazing Fresnel glazing, stone sills & lintels, dressed stone plinths, rainwater gutters, and 1315 AD half-timbered burgage facades, paired with principal-axis pitched Penrhyn/Dinorwig blue-grey Welsh slate roofs.
- **Native WGSL Visibility Bitmask Ambient Occlusion (VBAO), Multi-Bounce GI & Dual-Lobe Compute Bloom:** Single-dispatch screen-space compute pass in `src/shaders/vbao.wgsl` (zero storage buffers, zero extra textures) combining 32-bit hemisphere visibility bitmask contact shadows and single-bounce colour bleed across walls, kerbs, sidewalks, and bridge arches (`mote.ao(0..2)`) with a dual-lobe HDR highlight bloom (`mote.bloom(0..2.5)`), plus 14-step jittered secant Screen-Space Reflections on River Seiont and Menai Strait water.
- **9-Vertex Procedural UK Streets, Raised Granite Curbs, Flagstone Sidewalks & Welded Viaducts:** Continuous 9-vertex road ribbons (`verge skirt → flagstone sidewalk → 14 cm raised granite curb → gutter → crowned carriageway`) with flush `5.5 m` junction curb tapering, smooth continuous curved dressed-stone bridge parapets and viaduct fascias, and world-space procedural WGSL roadway PBR (weathered British asphalt with tire wear, dashed lane lines, double-yellows, and storm drains in 2026; granite cobbles and gleaming metallic Welsh Highland narrow-gauge steel rails in 1890; cobbled Roman highway in 200 AD).
- **4 Switchable Historical Eras:**
  - **`200 AD Roman`** — Surveyed `164 × 138 m` *Segontium* Auxiliary Fort aligned to real OSM Roman road & Constantine Road axes, smooth terrain-draped Sarn Helen ribbon road, timber wharf, vicus, and 760 GPU-instanced Welsh oaks.
  - **`1315 AD Medieval`** — Surveyed 9-tower Caernarfon Castle at 1:1 Cadw scale, 238-vertex `Muriau Tref` town walls & gates, intra-mural half-timbered burgage borough, cutwater stone bridge, and rigged wooden cogs reflecting in Beer-Lambert SSR River Seiont water.
  - **`1890 Victorian`** — North-Bank Slate Quay (*Cei Llechi*), North Victoria Dock (1870), Pont yr Aber Swing Bridge, Dinorwig narrow-gauge railway, iron jib cranes, rigged slate schooner, and historic 19th-century town envelope.
  - **`2026 Modern`** — EU Copernicus Sentinel-2 L2A imagery blended with CC0 PBR ground detail on 1.0 m Wales LiDAR + all 2,789 conflict-free surveyed OSM + Overture Maps buildings + complete 9-vertex procedural UK streets, curbs, sidewalks & viaducts + excavated *Segontium* Archaeological Park.
- **Drop-In GIS / Historical `SPxF` Datasets (`data/drop-in-samples/`):** Includes `segontium-mithraeum-and-watchtowers.geojson` (plus Roman, Medieval, and Victorian historical corpus briefs in `data/historical-corpus/`) ready to drag and drop into Tornus's live `SPxF` drawer.

---

## Requirements

- **Node.js 24+** — download the LTS installer from [nodejs.org](https://nodejs.org/) (matching upstream `mote`).
- **Browser:** Desktop **Google Chrome 157+ or Microsoft Edge 157+** with a compatible WebGPU GPU (`subgroups`, `texture-formats-tier1`, `float32-filterable`, and `maxComputeWorkgroupStorageSize >= 25 KB`; Safari, Firefox, and phones cannot run it yet).

**GPU compatibility notes (not extra requirements):** Neither `shader-f16` nor 64-bit atomics are required. Includes upstream `3merillon/mote` 32-bit atomic fallback (`#10`, `?atomics=32`) so **Apple M1 Macs and Intel/AMD GPUs without `atomic-vec2u-min-max`** draw the same picture bit-for-bit, alongside merged hull blocks (`#5`), row-based separable refine, smoother terrain shadows & rock lighting, and 2-halves-per-word field storage (`#1`).

---

## Quick Start

### Option A — Standalone Viewer (No API Key or Git Needed)

All pre-baked Caernarfon/Wales/Earth GIS elevation, open satellite imagery, and OSM + Overture Maps vector files are already included in `public/gis/caernarfon/`.

**Fastest way on Windows (no Git or terminal commands needed):**
1. Install [**Node.js 24 LTS**](https://nodejs.org/) (click through the standard installer with defaults).
2. [**Download the ZIP**](https://github.com/seablab/mote-caernarfon/archive/refs/heads/main.zip) (or click the green **`<> Code`** button above → **Download ZIP**) and right-click → **Extract All**.
3. Open the extracted folder and double-click **`Start-Caernarfon.bat`**.
   - On first run it automatically installs packages, downloads the ~65 MB of free CC0 Poly Haven textures & 3D ships/trees, starts the viewer, and opens `http://localhost:5200/?height=720` in your browser (use desktop **Chrome 157+** or **Edge 157+**).

**Command-line / Git (macOS, Linux, or Windows PowerShell):**
```bash
git clone https://github.com/seablab/mote-caernarfon.git
cd mote-caernarfon
npm install
npm run sync-assets   # downloads ~65 MB of CC0 Poly Haven PBR textures & glTF ships/flora
npm run dev           # starts the local server on port 5200
```

Then open **`http://localhost:5200/?height=720`** in desktop **Chrome 157+** or **Edge 157+** (`npm run dev` starts the local server in your terminal—it does not open a browser tab automatically, unlike `Start-Caernarfon.bat`).

### Option B — Live Voice / Text Editing & Dynamic `SPxF` GIS Datasets via Tornus

Wrap this repository with [**Tornus**](https://github.com/seablab/tornus) to edit shaders, structures, and terrain live by voice or text and drag-and-drop new `.geojson` / `.gpx` / `.csv` datasets straight into runtime `SPxF` prefix banks:

```bash
git clone https://github.com/seablab/tornus.git
cd tornus
npm install
cp .env.example .env.local   # paste SUBQ_API_KEY from https://console.subq.ai
npm run wrap -- ../mote-caernarfon --port 5174
```

Then open **`http://localhost:5174/?height=720`** in desktop **Chrome 157+** or **Edge 157+**.

Inside the browser HUD:
- Switch eras (`200 AD Roman`, `1315 AD Medieval`, `1890 Victorian`, `2026 Modern`) or jump directly to **`Walk: Castle`**, **`Walk: Segontium`**, **`Castle Air`**, **`Segontium Air`**, **`Snowdonia`**, or **`Menai / Wales`**.
- Press **`O`** to pull smoothly out to British Isles / Whole-Planet Earth orbit; **`WASD`** + mouse to fly or walk (`F` toggles walk mode); append `?world=procedural` to load stock procedural `mote`.
- Open Tornus's **`SPxF`** drawer and drag-and-drop `data/drop-in-samples/segontium-mithraeum-and-watchtowers.geojson` onto **`+ Drop GIS / Historical Dataset`**, then fire a prompt from **`Demo Prompts ▾`**.

---

## Data Sources & Attribution

- **Core WebGPU Gaussian Splat Engine:** [`3merillon/mote`](https://github.com/3merillon/mote) — MIT License (`Copyright (c) 2026 3merillon`; includes merged hull blocks & separable refine by `@HYowshi` in `#5`, optional `shader-f16` by `@gerrywastaken` in `#1`, and optional 64-bit atomics 32-bit fallback by `@diesdaas` in `#10`).
- **1.0 m Airborne LiDAR DTM & DSM:** Natural Resources Wales / Welsh Government DataMapWales (Open Government Licence v3.0).
- **Regional & Global Elevation:** AWS Open Data Mapzen Terrarium tiles.
- **Whole-Planet Satellite Imagery:** NASA Visible Earth / Blue Marble Next Generation (Public Domain).
- **Regional & Core Satellite Imagery:** Contains modified Copernicus Sentinel data 2026 (ESA / AWS Open Data Sentinel-2 L2A COGs, EU Copernicus Open Data).
- **Supplemental Building Footprints:** Overture Maps Foundation (CDLA-Permissive-2.0 / ODbL).
- **Vector Footprints, Roads & Historic Sites:** © OpenStreetMap contributors (ODbL).
- **PBR Surface Textures & 3D `glTF 2.0` Ships/Flora:** [Poly Haven](https://polyhaven.com) (CC0 1.0 Public Domain).
