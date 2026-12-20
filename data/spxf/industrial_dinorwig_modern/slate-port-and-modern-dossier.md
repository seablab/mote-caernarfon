# Industrial Slate Port & Modern Caernarfon (1890–2026) Dossier

## 1. The Victorian Slate Boom & Caernarfon Slate Quay
- By the late 19th century (peak **1870–1900**), North Wales produced over two-thirds of the world's roofing slate. Caernarfon transformed from a quiet medieval borough into one of the busiest coastal slate-export ports in Britain.
- **Slate Quay (`SH 4774 6252`, `E 247740, N 362520`):** Long dressed-stone wharf constructed along the south bank of the River Seiont directly opposite Caernarfon Castle's south curtain wall. Equipped with **hand- and steam-powered iron jib cranes**, brick-and-slate shipping warehouses, weighing offices, and towering stacks of blue-purple Ordovician roofing slates awaiting export to Liverpool, London, Hamburg, and Boston.
- **Victoria Dock (`SH 4767 6275`):** Enclosed stone harbour basin constructed north-west of the medieval town walls to accommodate coastal **two- and three-masted Welsh slate schooners** and steam colliers.
- **Aber Swing Bridge (`SH 4776 6254`):** Iron swing bridge spanning the mouth of the River Seiont connecting Slate Quay directly to the castle promenade while swinging open to pass masted schooners into the inner estuary.

## 2. Narrow-Gauge Slate Railways & Dinorwig Quarry Corridor
- **Dinorwig Slate Quarry (`SH 5920 6040`, `E 259200, N 360400`, ~285 m ODN):** Vast terraced blue-purple slate galleries carved into Elidir Fawr above Llyn Padarn (~11 km east of Caernarfon), employing over 3,000 quarrymen at peak.
- **Nantlle Railway (1828) & Welsh Highland / LNWR Slate Lines:** Narrow-gauge (3 ft 6 in and 2 ft / 597 mm) and standard-gauge sidings ran directly onto **Caernarfon Slate Quay**, where compact saddle-tank quarry steam locomotives (e.g., Hunslet `0-4-0ST` painted crimson/black with brass steam domes) shunted trains of timber-and-iron slate wagons right alongside the schooner berths.
- Today, the **Welsh Highland Railway** still operates heritage narrow-gauge steam locomotives from Caernarfon station right beside the Castle and across the Seiont along the historic slate corridor toward Beddgelert and Porthmadog.

## 3. Modern Caernarfon (2026) & OpenStreetMap Urban Footprint
- **UNESCO World Heritage Site (1986):** Caernarfon Castle and the Medieval Town Walls stand preserved as a centerpiece of the *Castles and Town Walls of King Edward in Gwynedd* UNESCO inscription.
- **Modern Town Expansion (`320 real OSM buildings` in `public/gis/caernarfon/osm-buildings.json`):** Victorian terraced stone streets, civic buildings around *Y Maes* (Castle Square), and 20th-century residential estates now completely surround the historic core and climb the hillside to encircle the **Segontium Archaeological Park (`SH 4852 6241`)**.
- **Segontium Heritage Site:** Maintained by Cadw as an open-air excavated archaeological park displaying the exposed stone footings of the *principia*, *praetorium*, granaries, and bathhouse, accompanied by a compact visitor museum pavilion.
- **Modern Transport:** The **A487 coastal highway** sweeps across the modern Seiont Bridge (`SH 4796 6244`), while the **A4085 (Llanbeblig Road)** runs directly past Segontium toward Beddgelert and the western flanks of **Yr Wyddfa / Snowdon (`SH 6098 5437`, 1,085 m ODN)**.

## 4. Runtime Dataset Streaming Guide (`/api/tornus/datasets/`)
When a user drags-and-drops a new `.geojson`, `.gpx`, `.kml`, or `.csv` GIS dataset into Tornus's `SPxF` HUD dropper, Tornus mounts it as a frozen `SPxF` bank AND immediately serves the raw file at:
- `GET /api/tornus/datasets/` (JSON catalog of all dropped banks & file URLs)
- `GET /api/tornus/datasets/<bankId>/<filename>` (raw file stream, zero CORS)
So `src/world/spawns.ts` can `fetch()` the full geometry at runtime and project every feature directly onto the real Caernarfon DEM via `bngToPlanetWorld()` / `wgs84ToPlanetWorld()`!
