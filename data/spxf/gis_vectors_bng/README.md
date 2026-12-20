# Caernarfon & Segontium GIS Vectors Bank (`gis_vectors_bng`)

This SPxF bank holds authentic British National Grid (`EPSG:27700`, OSGB 1936) vector layers extracted directly from OpenStreetMap API v0.6 and paired with the 24 × 24 km AWS Terrarium z13 elevation model (`public/gis/caernarfon/dem.bin`, `2048 × 2048` Float32, `11.72 m/px`).

## Coordinate Projection & Runtime Placement API

All coordinates in these GeoJSON files are projected in **EPSG:27700 metres** (`[easting, northing]`), with WGS84 centroids included in `properties.wgs84Centroid`.

To spawn any 3D structure, marker, sightline, or path from these vectors inside `src/world/spawns.ts`:

```ts
import { bngToPlanetWorld, bngTangentBasis, placePropAtBng } from './spawns.ts';

// Sample exact real-world elevation (metres ODN) from the GPU-backed DEM:
const elevM = ctx.gis!.sampleElevation(easting, northing);

// Convert EPSG:27700 -> mote planetary Float64 world position:
const worldPos = bngToPlanetWorld(easting, northing, elevM);

// Or place any MeshBuilder prop directly grounded at BNG coordinates:
const prop = placePropAtBng(ctx.gis!, 'my-feature', easting, northing, mesh, { yaw: 0.4 });
```

## Included Vector Layers
- `caernarfon_landmarks_bng.geojson` — Verified control points (Caernarfon Castle, Segontium Roman Fort, River Seiont Crossing, Slate Quay, Walled Town, Roman Vicus, Dinorwig Quarry, Yr Wyddfa / Snowdon).
- `caernarfon_historic_structures_bng.geojson` — Real OSM historic footprints (castle, town walls, archaeological earthworks, monuments).
- `caernarfon_roads_railways_bng.geojson` — Primary/secondary roads, bridges, Welsh Highland & narrow-gauge railway corridors.
- `caernarfon_waterways_estuary_bng.geojson` — Coastline, Menai Strait, River Seiont, and Afon Cadnant waterways.
- `caernarfon_buildings_sample_bng.geojson` — Sampled real OSM modern town building polygons around Caernarfon & Segontium.
