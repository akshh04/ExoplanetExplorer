# Exoplanet Explorer UI

| Area | What the dashboard offers |
| --- | --- |
| Visual design | "Plate archive": one Prussian-blue ink on cool paper (a cyanotype negative in dark mode), Bricolage Grotesque for display and Public Sans for text. Colour is kept for data: each planet is a disc sized against a dashed Earth ring and tinted by equilibrium temperature, with a track showing its orbit against the star's habitable zone. |
| Phones and tablets | The selection overview sits above the catalogue. Search, filters, options, and Discover stay together above the planet cards. On phones the top bar stays pinned, charts use the full width with colour scales and legends above the plot, and the 3D page opens on its flat view. |
| Laptop | A five-stat strip sits above a full-width catalogue, with a shared search toolbar and a grid of planet cards with labeled measurements. |
| Catalogue controls | Configurable table columns, quick planet previews, keyboard shortcuts, and a comparison tray |
| Exploration | Presets and guided searches under Discover, curated collections, 2D and 3D plots, a sky map, and facility timelines |
| Profiles | Measurement coverage, uncertainty and source links, similar planets, a system schematic, and image exports |
| Personalization | Browser-local saved collections, named filter sets, theme and unit preferences |
| Reliability | Validated last-known-good data, a visible fetch timestamp, retry controls, and automated regression and Chromium checks |

The test fixture models common catalogue records and missing values. Live verification also
uses NASA's Planetary Systems Composite Parameters table and the release dates in its
Planetary Systems table. Sky positions and orbit schematics use different coordinate systems
and are labeled accordingly.
