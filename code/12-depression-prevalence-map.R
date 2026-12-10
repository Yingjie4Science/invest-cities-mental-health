# ============================================================================
# Geographic distribution of depression prevalence in US cities
#   - reads CDC PLACES 2021 tract-level depression prevalence (DEPRESS, %)
#   - aggregates to the city level as a POPULATION-WEIGHTED mean
#   - maps each city as a point: colour = prevalence, size = population density
# Output: ./figures/fig_depression_map_<date>.png (publication quality)
# ============================================================================

library(sf)
library(dplyr)
library(ggplot2)
library(readr)

ymd  <- format(Sys.time(), "%Y%m%d")
dir.g <- "/Users/yingjiel/Library/CloudStorage/GoogleDrive-yingjiel@stanford.edu/Shared drives"
dir.risk <- file.path(dir.g, "invest-health/data/0_input_data/risk")
dir.500  <- file.path(dir.g, "invest-health/City500")   # model outputs (selected-city list)

# ---- 1. Tract-level depression prevalence -----------------------------------
# DEPRESS = depression prevalence (%), TtlPplt = tract population, GEOID = tract
prev <- st_read(file.path(dir.risk, "prevalence_rate_usa_2021.shp"), quiet = TRUE) %>%
  filter(!is.na(DEPRESS)) %>%
  st_transform(5070)                      # US Albers Equal Area

# interior point of each tract, used for a clean point-in-polygon join
prev_pt <- st_point_on_surface(prev)

# ---- 2. City (place) polygons -----------------------------------------------
places <- st_read(file.path(dir.g, "invest-health/shp/places_in_or_touching_metros_487.shp"),
                  quiet = TRUE) %>%
  st_transform(5070) %>%
  select(GEOID_PLAC, NAME_PLACE, STUSPS, STATE)

# ---- 3. Assign tracts to cities and take a population-weighted mean ----------
city_dep <- st_join(prev_pt, places, join = st_within, left = FALSE) %>%
  st_drop_geometry() %>%
  group_by(GEOID_PLAC, NAME_PLACE, STUSPS, STATE) %>%
  summarise(
    depress_pw = weighted.mean(DEPRESS, w = TtlPplt, na.rm = TRUE),  # pop-weighted
    n_tracts   = dplyr::n(),
    .groups    = "drop"
  )
write_csv(city_dep, file.path("./data/data_desc", paste0("city_depression_", ymd, ".csv")))

# ---- 4. City points + population density ------------------------------------
# aoi487_polylabel carries an interior point per city and POP_KM2_le (density)
pts <- st_read(file.path(dir.g, "invest-health/shp/aoi487_polylabel.gpkg"), quiet = TRUE) %>%
  st_transform(5070) %>%
  select(GEOID_PLAC, NAME_PLACE, POP_KM2_le)

map_df <- pts %>%
  inner_join(city_dep %>% select(GEOID_PLAC, depress_pw), by = "GEOID_PLAC") %>%
  filter(!is.na(POP_KM2_le), POP_KM2_le > 0)

# ---- 5. CONUS basemap -------------------------------------------------------
states <- st_read(file.path(dir.g, "invest-health/shp/cb_2020_us_state_500k/cb_2020_us_state_500k.shp"),
                  quiet = TRUE) %>%
  filter(!STUSPS %in% c("AK","HI","PR","VI","GU","MP","AS")) %>%
  st_transform(5070)

# ---- 6. Publication-quality map ---------------------------------------------
title_i   <- "Geographic distribution of depression prevalence in US cities"
caption_i <- sprintf("Each point is a city (n = %d). 
                     \nColour = population-weighted mean depression prevalence (CDC PLACES 2021 tract estimates aggregated to city)", 
                     nrow(map_df))

p_depr <- ggplot() +
  geom_sf(data = states, fill = "#f4f4f4", colour = "white", linewidth = 0.4) +
  # shape 21 = filled circle with a thin black edge; fill = prevalence, size = density
  geom_sf(data = map_df, aes(fill = depress_pw, size = POP_KM2_le),
          shape = 21, colour = "black", stroke = 0.2, alpha = 0.6) +
  scale_fill_distiller(palette = "YlOrRd", direction = 1,
                       name = "Depression\nprevalence (%)") +
  scale_size_area(max_size = 11, breaks = c(1000, 2000, 4000, 6000, 8000),
                  name = "Population density\n(persons per km²)") +
  guides(fill = guide_colourbar(order = 1, barheight = grid::unit(3, "cm")),
         size = guide_legend(order = 2, override.aes = list(fill = NA))) +
  labs(title = title_i,
       caption = caption_i) +
  coord_sf(expand = FALSE) +
  theme_void(base_size = 10) +
  theme(plot.title   = element_text(face = "bold", hjust = 0),
        #plot.caption = element_text(size = 8, colour = "grey40", hjust = 0),
        legend.position = "right")

print(p_depr)
ggsave(file.path("./figures", paste0("fig_depression_map_", ymd, ".png")),
       p_depr, width = 7, height = 5, dpi = 300)

# ---- 7. Second map: only the selected study cities --------------------------
# GEOIDs of the study cities come from the model output (the `city` column)
f_sel <- file.path(dir.500, "Cost_NDVI_TCCAdjusted_LowFirst_withDC_PDfix_TCCcap_PopFix_20261110",
  "V1/abs10pp/PD_Results/results_with_pd_v1_abs10pp_a_20261110_165947_PDfix_TCCcap_PopFix.csv")
sel_ids <- read_csv(f_sel, show_col_types = FALSE)$city |>
  as.character() |> (\(x) formatC(as.numeric(x), width = 7, flag = "0", format = "d"))() |> unique()

map_sel <- map_df %>% filter(GEOID_PLAC %in% sel_ids)
message(nrow(map_sel), " of ", length(sel_ids), " selected cities have prevalence + density")

# reusable plotting function so both maps share identical styling AND scales
depr_map <- function(df, subtitle = "", caption = NULL) {
  ggplot() +
    geom_sf(data = states, fill = "#f4f4f4", colour = "white", linewidth = 0.4) +
    geom_sf(data = df, aes(fill = depress_pw, size = POP_KM2_le),
            shape = 21, colour = "black", stroke = 0.2, alpha = 0.6) +
    scale_fill_distiller(palette = "YlOrRd", direction = 1,
                         limits = range(map_df$depress_pw), # to be comparable to the national range
                         name = "Depression\nprevalence (%)") +
    scale_size_area(max_size = 11, 
                    limits = range(map_df$POP_KM2_le), # to be comparable to the national range
                    breaks = c(1000, 2000, 4000, 6000, 8000), 
                    name = "Population density\n(persons per km²)") +
    coord_sf(expand = FALSE) + 
    labs(subtitle = subtitle,
         caption = caption) +
    guides(
      fill = guide_colorbar(order = 1, barheight = unit(3, "cm")),
      size = guide_legend(order = 2)
    ) +
    theme_void(base_size = 10) +
    theme(plot.subtitle = element_text(face = "bold"))
}


#p_sel <- depr_map(map_sel, subtitle = title_i, caption = NA)
p_sel <- depr_map(map_sel, subtitle = NULL, caption = NULL)
ggsave(file.path("./figures", paste0("fig_depression_map_selected_", ymd, ".png")),
       p_sel, width = 7, height = 4, dpi = 300)


## combine both maps -- optional 
p_sel <- depr_map(map_sel, subtitle = sprintf("Selected study cities (n = %d)", nrow(map_sel)))
p_all <- depr_map(map_df,  subtitle = sprintf("All cities with data (n = %d)", nrow(map_df)))

# combined two-panel figure (a: all cities, b: selected), one shared legend
if (requireNamespace("patchwork", quietly = TRUE)) {
  library(patchwork)
  p_two <- p_all / p_sel +
    plot_layout(guides = "collect") +
    plot_annotation(title = "Geographic distribution of depression prevalence in US cities",
                    tag_levels = "a",
                    theme = theme(plot.title = element_text(face = "bold", size = 12)))
  print(p_two)
  ggsave(file.path("./figures", paste0("fig_depression_map_2panel_", ymd, ".png")),
         p_two, width = 7, height = 8, dpi = 300)
}

# ---- notes ------------------------------------------------------------------
# * Aggregation uses tracts whose interior point falls within a city polygon;
#   swap `join = st_within` for `st_intersects` to also count boundary tracts.
# * depress_pw is population-weighted; use mean(DEPRESS) for an unweighted mean.
# * For area-true point sizing, scale_size_area maps density to circle AREA.
