## Project setup: paths, model run, and core packages.
## Every R script / Rmd starts with:  source(here::here("code", "_dir_packages.R"))
## Paths come from the project root (via `here`), so results land in the same
## place whichever folder you knit from.

library(here)

## ---- Local folders (inside this repo) ---------------------------------------
dir.figures <- here("results", "figures")   # figures (git-ignored)
dir.desc    <- here("data", "derived")      # derived tables (git-ignored)
dir.tables  <- here("results", "tables")    # final tables (tracked)
for (d in c(dir.figures, dir.desc)) if (!dir.exists(d)) dir.create(d, recursive = TRUE)

## ---- Shared drive with model inputs and outputs -----------------------------
## Set INVEST_SHARED_DRIVE to your local "Shared drives" folder in .Renviron
## (copy .Renviron.example at the project root), then restart R.
## R only reads .Renviron from the folder it starts in, so load the project one
## explicitly in case R was started elsewhere (e.g. knitting from inside code/).
if (!nzchar(Sys.getenv("INVEST_SHARED_DRIVE")) && file.exists(here(".Renviron"))) {
  readRenviron(here(".Renviron"))
}
dir.g <- Sys.getenv("INVEST_SHARED_DRIVE")
if (!nzchar(dir.g) || !dir.exists(dir.g)) {
  warning("INVEST_SHARED_DRIVE is not set or does not exist; shared-drive inputs ",
          "will not load. Copy .Renviron.example to .Renviron and set the path.")
}
dir.batch <- file.path(dir.g, "invest-health", "City")
dir.500   <- file.path(dir.g, "invest-health", "City500")   # model runs
dir.shp   <- file.path(dir.g, "invest-health", "shp")

## ---- Model run behind all current results -----------------------------------
## Change these three lines when a new run lands (e.g. the wetland-excluded re-run).
run_name   <- "Cost_NDVI_TCCAdjusted_LowFirst_withDC_PDfix_TCCcap_PopFix_20261110"
run_stamp  <- "20261110_165947"           # timestamp in the PD_Results file names
run_suffix <- "_PDfix_TCCcap_PopFix"      # suffix in the PD_Results file names

## Tract-level result file for one scenario.
##   pp      absolute tree-cover increase in percentage points (5, 10, 15, 20, 50); vectorised
##   version "V1" (NLCD 22 excluded) or "V2" (NLCD 22 plantable)
##   gam     "a" or "b" (TCC -> NDVI GAM version)
run_file <- function(pp, version = "V1", gam = "a") {
  file.path(dir.500, run_name, version, sprintf("abs%02dpp", pp), "PD_Results",
            sprintf("results_with_pd_%s_abs%02dpp_%s_%s%s.csv",
                    tolower(version), pp, gam, run_stamp, run_suffix))
}

## ---- Packages -----------------------------------------------------------------
library(readr)
library(dplyr)
library(tidyr)
library(stringr)
library(ggplot2)
