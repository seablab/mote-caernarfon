# Caernarfon & *Segontium* — 4-Era GIS Temporal Twin (`mote.gs` × Tornus)

A live, geographically surveyed **1:1 scale** digital archaeology & GIS temporal twin of **Caernarfon and Roman *Segontium* (North Wales, `EPSG:27700`)** built on top of [`@3merillon/mote`](https://github.com/3merillon/mote) (MIT License) and wrapped by [**Tornus**](https://github.com/seablab/tornus) with Runtime Dynamic **Staged Prefix Fusion (`SPxF`)**.

> **Inspiration & Attribution:** The *Temporal Twin* concept and North Wales setting for this showcase are inspired by Peter Seabrook's [UMD Esri Innovation Program award-winning project](https://geog.umd.edu/featured-content/msgis-student-peter-seabrook-nominated-esri-innovation-program-award), [*The Temporal Twin: Driving Unity with GIS – A Proof of Concept*](https://storymaps.arcgis.com/stories/10405931cb234bd084fd76af5e2cde65) (University of Maryland MSGIS, 2026), which demonstrated driving a spatially accurate 3D game engine directly from ArcGIS layers across the Eryri / Dinorwig landscape.

- **Web showcase & captures:** [lab.seabrook.co/tornus/#caernarfon](https://lab.seabrook.co/tornus/#caernarfon)
- **Tornus engine:** [github.com/seablab/tornus](https://github.com/seablab/tornus)
- **Upstream engine:** [`3merillon/mote`](https://github.com/3merillon/mote) (Gaussian splats generated on the GPU straight from a planetary density field in WebGPU)

---

## What Is Built In

- **3-Tier Whole-Planet Earth Topography & Satellite Stack:**
  1. **Whole-Planet Earth (`6,371 km` sphere):** Global AWS Open Data Mapzen Terrarium elevation (`earth_dem.bin`) + Esri World Imagery (`earth_ortho.jpg`) + unified **Planetary Ocean Water** shading — zoom smoothly from street level in Caernarfon straight out to Anglesey, Wales, Great Britain, Ireland, and Europe with zero square lake or seam.
  2. **64 × 64 km North Wales Regional Patch:** Covers all of Anglesey (*Ynys Môn*), the full Menai Strait from Beaumaris & Bangor to Caernarfon Bay, *Ynys Llanddwyn*, Lleyn Peninsula, and the Snowdonia (*Eryri*) massif up to 1,048 m ODN (despiked via outer-ring median filter).
  3. **2 × 2 km 1.0 m Airborne LiDAR Core:** Welsh Government Natural Resources Wales `1.0 m` LiDAR DTM (`lidar_1m.bin`) paired with Esri `z17` (`~0.72 m/px`) orthophotography (`ortho_core.jpg`).
- **2,672 Surveyed Building Footprints + Exact 1.0 m LiDAR DSM Heights:** OpenStreetMap API v0.6 (`2,079` footprints) fused with Esri World Basemap v2 `z15` MVT `Building` polygons (`+593` terraced blocks) and Welsh Government `1.0 m` LiDAR DSM-minus-DTM eaves/ridge heights.
- **Zero-Extra-Triangle Architectural Facade PBR & Pitched Welsh Slate Roofs:** World-space procedural facade shader in `src/shaders/props.wgsl` rendering multi-storey Georgian sash windows, stone sills & lintels, dressed stone plinths, rainwater gutters, painted Welsh front doors, multi-pane commercial shopfronts, and 1315 AD half-timbered burgage facades, paired with principal-axis pitched Penrhyn/Dinorwig blue-grey Welsh slate roofs.
- **4 Switchable Historical Eras:**
  - **`200 AD Roman`** — Surveyed `164 × 138 m` *Segontium* Auxiliary Fort aligned to real OSM Roman road & Constantine Road axes, smooth terrain-draped Sarn Helen ribbon road, timber wharf, vicus, and 760 GPU-instanced Welsh oaks.
  - **`1315 AD Medieval`** — Surveyed 9-tower Caernarfon Castle at 1:1 Cadw scale, 238-vertex `Muriau Tref` town walls & gates, intra-mural half-timbered burgage borough, cutwater stone bridge, and rigged wooden cogs reflecting in Beer-Lambert SSR River Seiont water.
  - **`1890 Victorian`** — North-Bank Slate Quay (*Cei Llechi*), North Victoria Dock (1870), Pont yr Aber Swing Bridge, Dinorwig narrow-gauge railway, iron jib cranes, rigged slate schooner, and historic 19th-century town envelope.
  - **`2026 Modern`** — Real Esri World Imagery draped on 1.0 m Wales LiDAR + all 2,672 surveyed OSM/MVT buildings + excavated *Segontium* Archaeological Park.
- **Drop-In GIS / Historical `SPxF` Datasets (`data/drop-in-samples/`):** Includes `segontium-mithraeum-and-watchtowers.geojson` (plus Roman, Medieval, and Victorian historical corpus briefs in `data/historical-corpus/`) ready to drag and drop into Tornus's live `SPxF` drawer.

---

## Requirements

- **Google Chrome 157+ or Microsoft Edge 157+** on desktop with a WebGPU GPU supporting 64-bit atomics (`atomic-vec2u-min-max`, e.g., Apple Silicon or desktop NVIDIA/AMD GPU). Safari, Firefox, and mobile browsers do not yet support 64-bit WebGPU atomics.
- **Node.js 24+** (matching upstream `mote`).

---

## Quick Start

### Option A — Standalone Viewer (No API key needed)

All 47 MB of pre-baked Caernarfon/Wales/Earth GIS elevation, orthophoto, and OSM+MVT vector files are already included in `public/gis/caernarfon/`.

```bash
git clone https://github.com/seablab/mote-caernarfon.git
cd mote-caernarfon
npm install
npm run sync-assets   # downloads ~65 MB of CC0 Poly Haven PBR textures & glTF ships/flora
npm run dev           # open http://localhost:5200/?height=720 in Chrome 157+
```

### Option B — Live Voice / Text Editing & Dynamic `SPxF` GIS Datasets via Tornus

Wrap this repository with [**Tornus**](https://github.com/seablab/tornus) to edit shaders, structures, and terrain live by voice or text and drag-and-drop new `.geojson` / `.gpx` / `.csv` datasets straight into runtime `SPxF` prefix banks:

```bash
git clone https://github.com/seablab/tornus.git
cd tornus
npm install
cp .env.example .env.local   # paste SUBQ_API_KEY from https://console.subq.ai
npm run wrap -- ../mote-caernarfon --port 5174
# Open http://localhost:5174/?height=720 in Chrome 157+
```

Inside the browser HUD:
- Switch eras (`200 AD Roman`, `1315 AD Medieval`, `1890 Victorian`, `2026 Modern`) or jump directly to **`Walk: Castle`**, **`Walk: Segontium`**, **`Castle Air`**, **`Segontium Air`**, **`Snowdonia`**, or **`Menai / Wales`**.
- Press **`O`** to pull smoothly out to British Isles / Whole-Planet Earth orbit; **`WASD`** + mouse to fly or walk (`F` toggles walk mode); append `?world=procedural` to load stock procedural `mote`.
- Open Tornus's **`SPxF`** drawer and drag-and-drop `data/drop-in-samples/segontium-mithraeum-and-watchtowers.geojson` onto **`+ Drop GIS / Historical Dataset`**, then fire a prompt from **`Demo Prompts ▾`**.

---

## Data Sources & Attribution

- **Core WebGPU Gaussian Splat Engine:** [`3merillon/mote`](https://github.com/3merillon/mote) — MIT License (`Copyright (c) 2026 3merillon`).
- **1.0 m Airborne LiDAR DTM & DSM:** Natural Resources Wales / Welsh Government DataMapWales (Open Government Licence v3.0).
- **Regional & Global Elevation:** AWS Open Data Mapzen Terrarium tiles.
- **Satellite Imagery & MVT Building Footprints:** Esri World Imagery & Esri World Basemap v2 VectorTileServer.
- **Vector Footprints, Roads & Historic Sites:** © OpenStreetMap contributors (ODbL).
- **PBR Surface Textures & 3D `glTF 2.0` Ships/Flora:** [Poly Haven](https://polyhaven.com) (CC0 1.0 Public Domain).
