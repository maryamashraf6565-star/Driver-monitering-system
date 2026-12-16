# Installs the R packages of the dashboard that are missing (used by setup.ps1)
packages <- c("shiny", "shinydashboard", "DT", "jsonlite", "processx", "ps", "openssl")
missing  <- packages[!vapply(packages, requireNamespace, NA, quietly = TRUE)]
if (length(missing)) {
  lib <- Sys.getenv("R_LIBS_USER")                     # the user's own library: no admin rights needed
  dir.create(lib, showWarnings = FALSE, recursive = TRUE)
  .libPaths(c(lib, .libPaths()))
  install.packages(missing, lib = lib, repos = "https://cloud.r-project.org")
}
failed <- packages[!vapply(packages, requireNamespace, NA, quietly = TRUE)]
if (length(failed)) stop("Could not install: ", paste(failed, collapse = ", "))
cat("R packages ready\n")
