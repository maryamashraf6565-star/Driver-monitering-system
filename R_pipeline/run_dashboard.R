# Opens the dashboard in the browser. Normally started by start.ps1.
# In RStudio: open this file and click "Source". Stop it with Esc / Ctrl+C.
# DMS_HOST = 0.0.0.0 lets other devices in the network open it, DMS_PORT = another port
gui <- c("R_pipeline/GUI/shiny_GUI_skelton.R", "GUI/shiny_GUI_skelton.R", "shiny_GUI_skelton.R")
shiny::runApp(gui[file.exists(gui)][1],
              host = Sys.getenv("DMS_HOST", "127.0.0.1"),
              port = as.integer(Sys.getenv("DMS_PORT", "7788")),
              launch.browser = Sys.getenv("DMS_BROWSER", "yes") == "yes")
