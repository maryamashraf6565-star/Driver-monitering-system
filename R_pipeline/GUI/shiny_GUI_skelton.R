# ============================================================================
# shiny_GUI_skelton.R  —  DMS · Driver Monitoring System (with login)
# ============================================================================
library(shiny); library(shinydashboard); library(DT)

source(Filter(file.exists, c("../paths.R", "R_pipeline/paths.R", "paths.R"))[1])
source(file.path(R_DIR, "rules.R"))
source(file.path(R_DIR, "analysis.R"))
source(file.path(R_DIR, "weekly_summary.R"))
source(file.path(R_DIR, "charts.R"))

source(file.path(GUI_DIR, "settings.R"))  # accounts, drivers, cameras
source(file.path(GUI_DIR, "login.R"))     # login page, first start
source(file.path(GUI_DIR, "drive.R"))     # sessions per user, start / stop of app/main.py
source(file.path(GUI_DIR, "admin.R"))     # MANAGE and ACCOUNT tabs
init_settings()

# ---- Automotive state palette ----------------------------------------------
STATE_COL <- c(
  "Normal"      = "#4ade80",
  "Drowsy"      = "#f59e0b",
  "Distracted"  = "#fb923c",
  "Using Phone" = "#ef4444",
  "Eating"      = "#ec4899",
  "Drinking"    = "#a855f7",
  "Smoking"     = "#94a3b8",
  "No Face"     = "#64748b"
)

CLOSED_EYE_SVG <- HTML('
  <svg viewBox="0 0 80 45" width="80" height="45" fill="none"
       stroke="rgba(255,255,255,0.55)" stroke-width="3.2"
       stroke-linecap="round" stroke-linejoin="round">
    <path d="M 12 26 Q 40 13 68 26"/>
    <line x1="18" y1="22" x2="12" y2="12"/>
    <line x1="30" y1="18" x2="27" y2="7"/>
    <line x1="40" y1="17" x2="40" y2="5"/>
    <line x1="50" y1="18" x2="53" y2="7"/>
    <line x1="62" y1="22" x2="68" y2="12"/>
  </svg>
')

AUTO_CSS <- tags$head(tags$style(HTML("
  body, .wrapper, .content-wrapper, .main-header, .main-sidebar,
  .box, .btn, .form-control, .sidebar-menu > li > a,
  table.dataTable, .small-box h3, .small-box p, h5 {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto,
                 'Helvetica Neue', Arial, sans-serif !important;
  }
  body, .wrapper, .content-wrapper {
    background: #0b1220 !important; color: #e2e8f0 !important;
  }
  hr { border-top: 1px solid #1f2c44 !important; }

  .main-header .logo, .main-header .logo:hover {
    background: #050810 !important; color: #f59e0b !important;
    letter-spacing: 1.5px; font-weight: 700; font-size: 15px;
  }
  .main-header .navbar { background: #050810 !important; }
  .main-sidebar { background: #111b2e !important; }
  .sidebar-menu > li > a { color: #94a3b8 !important; letter-spacing: 0.3px; font-weight: 500; }
  .sidebar-menu > li.active > a, .sidebar-menu > li:hover > a {
    background: #0b1220 !important; border-left: 3px solid #f59e0b !important;
    color: #e2e8f0 !important;
  }
  .sidebar .shiny-input-container label {
    color: #94a3b8 !important; font-size: 11px; letter-spacing: 0.5px;
    text-transform: uppercase; font-weight: 600;
  }
  .sidebar h5 {
    color: #f59e0b !important; letter-spacing: 1px; font-weight: 700;
    text-transform: uppercase; font-size: 11px; margin-top: 4px;
  }
  .sidebar select.form-control {
    background: #0b1220 !important; color: #e2e8f0 !important;
    border: 1px solid #1f2c44 !important;
  }

  .box {
    background: #111b2e !important; border: 1px solid #1f2c44 !important;
    border-top: 2px solid #f59e0b !important; border-radius: 6px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.4);
  }
  .box-header { color: #f59e0b !important; }
  .box-header .box-title { letter-spacing: 0.8px; font-weight: 700;
                           text-transform: uppercase; font-size: 13px; }
  .box-body { color: #e2e8f0; }

  .small-box { border-radius: 6px; box-shadow: 0 4px 12px rgba(0,0,0,0.4); }
  .small-box h3 { font-weight: 700; font-variant-numeric: tabular-nums; }
  .small-box p { letter-spacing: 1px; text-transform: uppercase; font-size: 11px; font-weight: 600; }
  .small-box .icon { top: 2px; right: 12px; }
  .small-box .icon svg { width: 78px; height: 44px; display: block; }
  .small-box.bg-black  { background: #050810 !important; color: #94a3b8 !important; }
  .small-box.bg-green  { background: #16a34a !important; color: #fff !important; }
  .small-box.bg-yellow { background: #d97706 !important; color: #fff !important; }
  .small-box.bg-red    { background: #dc2626 !important; color: #fff !important; }
  .small-box.bg-orange { background: #ea580c !important; color: #fff !important; }
  .small-box.bg-aqua   { background: #0891b2 !important; color: #fff !important; }

  .btn { font-weight: 600; letter-spacing: 0.4px; }
  .btn-primary { background: #f59e0b !important; border-color: #f59e0b !important; color: #000 !important; }
  .btn-primary:hover { background: #d97706 !important; border-color: #d97706 !important; }
  .btn-default { background: transparent !important; color: #e2e8f0 !important;
                 border: 1px solid #1f2c44 !important; }
  .btn-default:hover { background: #1f2c44 !important; color: #f59e0b !important; }

  table.dataTable { background: #111b2e !important; color: #e2e8f0 !important;
                    font-size: 12px; font-variant-numeric: tabular-nums; }
  table.dataTable tbody tr { background: #111b2e !important; color: #e2e8f0 !important; }
  table.dataTable tbody tr:nth-child(even) { background: #0b1220 !important; }
  table.dataTable tbody tr:hover { background: #1f2c44 !important; cursor: pointer; }
  table.dataTable tbody tr.selected { background: #f59e0b !important; color: #000 !important; }
  table.dataTable thead th {
    background: #050810 !important; color: #f59e0b !important;
    letter-spacing: 0.6px; text-transform: uppercase; font-size: 11px;
    border-bottom: 2px solid #f59e0b !important;
  }
  table.dataTable thead td, table.dataTable thead th { border-color: #1f2c44 !important; }
  table.dataTable tbody td { border-color: #1f2c44 !important; }

  .help-block { color: #94a3b8 !important; font-size: 11px; font-style: italic; }
  .checkbox label { color: #e2e8f0 !important; }
")))

# ============================================================================
# UI
# ============================================================================
ui <- function(request) {
  dashboardPage(
    skin = "black",
    dashboardHeader(
      title      = tagList(icon("car"), " DMS · Driver Monitoring System"),
      titleWidth = 320
    ),
    dashboardSidebar(
      width = 280,
      uiOutput("sidebar_ui")        # rendered only after login
    ),
    dashboardBody(
      AUTO_CSS,
      LIVE_JS,
      uiOutput("body_ui")           # login screen OR dashboard tabs
    )
  )
}

# ============================================================================
# Server
# ============================================================================
server <- function(input, output, session) {

  # ---------------------------------------------------------------------------
  # Authentication gate
  # ---------------------------------------------------------------------------
  auth         <- reactiveVal(FALSE)
  current_user <- reactiveVal(NULL)
  login_error  <- reactiveVal(NULL)

  observeEvent(input$do_login, {
    res <- authenticate_user(input$username, input$password)
    if (isTRUE(res$ok)) {
      login_error(NULL)
      current_user(res$user)
      auth(TRUE)
      show_tab(session, "live")
      showNotification(paste0("Welcome, ", res$user$username, "."),
                       type = "message", duration = 3)
    } else {
      login_error(res$error)
      auth(FALSE)
    }
  })

  log_out <- function(message = NULL) {
    auth(FALSE)
    current_user(NULL)
    login_error(message)
  }
  observeEvent(input$logout, log_out())

  # First start: nobody is admin yet
  observeEvent(input$do_setup, {
    req(!has_admin(), is_local(session))
    tryCatch({
      if (!identical(input$setup_password, input$setup_repeat)) stop("The two passwords are different.")
      add_account(input$setup_username, input$setup_password, "admin")
      login_error(NULL)
      current_user(authenticate_user(input$setup_username, input$setup_password)$user)
      auth(TRUE)
      show_tab(session, "manage")
      showNotification("Welcome. Add your drivers and cameras here.", type = "message", duration = 8)
    }, error = function(e) login_error(conditionMessage(e)))
  })

  # Account removed while logged in -> out
  observeEvent(SETTINGS_CHANGED(), {
    user <- current_user(); u <- users_table()
    if (!is.null(user) && !any(u$username == user$username & u$role %in% user$role))
      log_out("This account was removed.")
  }, ignoreInit = TRUE)

  admin_server(input, output, session, current_user)

  # ---------------------------------------------------------------------------
  # Sessions of the logged-in user + start / stop (drive.R)
  # ---------------------------------------------------------------------------
  # all running sessions, checked every 2 s; changes only when a session starts or ends
  running  <- reactiveVal(list())
  launched <- list()                     # what was started from this browser window
  observe({
    invalidateLater(2000)
    running(running_sessions())
    for (x in launched) if (!x$process$is_alive() && !identical(x$process$get_exit_status(), 0L))
      showNotification(paste0("The session of ", x$driver_id, " stopped with an error. ",
                              if (is_admin(isolate(current_user())))
                                paste0("See data/", basename(app_log(x$driver_id)), ": ", hide_login(
                                  tail(c("", readLines(app_log(x$driver_id), warn = FALSE)), 1)))
                              else "Please tell your admin."),
                       type = "error", duration = 15)
    launched <<- Filter(function(x) x$process$is_alive(), launched)
  })
  # what this user may see: saved sessions (updated when a session ends) and running ones
  my_sessions <- reactive({
    req(isTRUE(auth()))
    sessions_for(current_user(), names(running()))
  })
  my_live <- reactive({
    req(isTRUE(auth()))
    live_for(current_user(), running())
  })
  observeEvent(my_sessions(), {
    ids <- my_sessions()
    sel <- if (isTRUE(input$session_id %in% ids)) input$session_id else head(ids, 1)
    updateSelectInput(session, "session_id", choices = ids, selected = sel)
  }, ignoreInit = TRUE)

  # Sidebar: choose a camera (admin: also a driver) and start
  output$drive_ui <- renderUI({
    req(isTRUE(auth())); SETTINGS_CHANGED()
    user <- current_user(); runs <- running()
    if (!is_admin(user) && length(my_live()) > 0)
      return(div(style = "padding: 0 15px; color:#4ade80; font-weight:600;",
                 paste0("● ", names(my_live())[1], " running")))
    used    <- vapply(runs, function(s) as.character(s$source), "")
    cameras <- camera_choices(user); cameras <- cameras[!cameras %in% used]
    drivers <- driver_choices()
    drivers <- drivers[!drivers %in% vapply(runs, function(s) s$driver_id, "")]
    tagList(
      if (is_admin(user)) div(style = "padding: 0 15px; color:#4ade80; font-weight:600;",
                              paste("●", length(runs), "running now")),
      if (length(cameras) == 0)
        div(style = "padding: 8px 15px; color:#94a3b8;", "No free camera.")
      else if (is_admin(user) && length(drivers) == 0)
        div(style = "padding: 8px 15px; color:#94a3b8;", "No free driver. Add drivers in MANAGE.")
      else tagList(
        if (is_admin(user)) selectInput("drive_as", "DRIVER", choices = drivers,
                                        selected = isolate(input$drive_as)),
        # only the names: an address may hold a password. The last choice stays selected
        selectInput("drive_camera", "CAMERA", choices = names(cameras),
                    selected = isolate(input$drive_camera)),
        div(style = "padding: 0 15px;",
            actionButton("start_drive", "START SESSION", icon = icon("play"),
                         class = "btn-primary", width = "100%"))
      )
    )
  })

  observeEvent(input$start_drive, {
    req(isTRUE(auth()))
    user   <- current_user()
    id     <- if (is_admin(user)) input$drive_as else user$driver_id
    camera <- unname(camera_choices(user)[req(input$drive_camera)])      # name -> source
    busy   <- busy_now()
    if (!isTRUE(id %in% driver_choices())) {
      showNotification("This account has no driver.", type = "error")
    } else if (!isTRUE(camera %in% camera_choices(user))) {
      showNotification("Choose a camera from the list.", type = "error")
    } else if (id %in% busy$drivers) {
      showNotification("A session of this driver is already running or starting.", type = "warning")
    } else if (camera %in% busy$cameras) {
      showNotification("This camera is already in use.", type = "warning")
    } else tryCatch({
      launched <<- c(launched, list(start_drive(id, camera)))
      show_tab(session, "live")
      showNotification("Starting the camera ... look at it with your eyes open.", duration = 8)
    }, error = function(e) showNotification(conditionMessage(e), type = "error", duration = 8))
  })

  # ---------------------------------------------------------------------------
  # LIVE tab: driver = own camera, admin = all cameras
  # ---------------------------------------------------------------------------
  output$live_ui <- renderUI({
    runs <- my_live()
    if (length(runs) == 0)
      return(fluidRow(box(width = 12, title = "NO OPEN SESSION",
                          helpText("Choose a camera on the left and press START SESSION."))))
    cards <- lapply(unname(runs), live_card, user = current_user(), wide = length(runs) == 1)
    rows  <- split(cards, (seq_along(cards) - 1) %/% 2)          # two cameras next to each other
    tagList(lapply(unname(rows), function(r) do.call(fluidRow, r)))
  })

  observe({
    req(isTRUE(auth()), identical(input$sidebarMenu, "live"))
    runs <- my_live()
    req(length(runs) > 0)
    invalidateLater(200)                                          # about 5 pictures per second
    for (id in names(runs)) {
      src <- live_frame(id)
      if (!is.null(src)) session$sendCustomMessage("live_frame", list(id = id, src = src))
    }
  })

  # buttons under a camera. The rule is checked again here: the browser could send any ID
  observeEvent(input$live_command, {
    req(isTRUE(auth()))
    id <- input$live_command$id; command <- input$live_command$command
    req(isTRUE(id %in% names(live_for(current_user(), running_sessions()))),
        isTRUE(command %in% c("stop", "ok", "wheel")))
    send_command(id, command)
    if (command != "ok")
      showNotification(if (command == "stop") "Stopping and saving the session ..."
                       else "Put your hands on the wheel ...", duration = 5)
  })

  # Sidebar: empty until authenticated
  output$sidebar_ui <- renderUI({
    if (!isTRUE(auth())) return(NULL)
    sids <- isolate(my_sessions())
    default_sel <- if (length(sids) > 0) sids[1] else NULL

    tagList(
      sidebarMenu(
        id = "sidebarMenu",
        menuItem(if (is_admin(current_user())) "LIVE CAMERAS" else "LIVE",
                 tabName = "live", icon = icon("video")),
        menuItem("SESSIONS",         tabName = "sessions", icon = icon("list")),
        menuItem("FLEET · STATS",    tabName = "stats",    icon = icon("chart-bar")),
        menuItem("SESSION ANALYSIS", tabName = "session",  icon = icon("chart-line")),
        menuItem("WEEKLY SUMMARY",   tabName = "weekly",   icon = icon("calendar")),
        if (is_admin(current_user()))
          menuItem("MANAGE",         tabName = "manage",   icon = icon("users-cog")),
        menuItem("ACCOUNT",          tabName = "account",  icon = icon("key"))
      ),
      hr(),
      selectInput("session_id", "QUICK SELECT",
                  choices  = sids,
                  selected = default_sel),
      hr(),
      uiOutput("drive_ui"),
      hr(),
      div(style = "padding: 0 15px;",
          actionButton("logout", "LOGOUT", icon = icon("sign-out-alt"),
                       class = "btn-default", width = "100%"))
    )
  })

  # Body: login screen or dashboard tabs
  output$body_ui <- renderUI({
    if (!isTRUE(auth())) {
      SETTINGS_CHANGED()
      return(if (has_admin()) login_ui(error = login_error())
             else setup_ui(error = login_error(), local = is_local(session)))
    }
    admin <- is_admin(isolate(current_user()))
    tabItems(
      tabItem(tabName = "live", uiOutput("live_ui")),
      tabItem(tabName = "manage", if (admin) manage_ui()),
      tabItem(tabName = "account", account_ui()),
      tabItem(tabName = "sessions",
        fluidRow(
          box(width = 12, title = if (is_admin(current_user())) "ALL SESSIONS" else "MY SESSIONS",
              helpText("Click a row to open it in SESSION ANALYSIS."),
              DTOutput("sessionList"))
        )
      ),
      tabItem(tabName = "stats",
        fluidRow(
          box(width = 6, title = "EVENT FREQUENCY",       plotOutput("freqPlot", height = 320)),
          box(width = 6, title = "RATES PER MINUTE",      plotOutput("ratePlot", height = 320))
        ),
        fluidRow(
          box(width = 6, title = "DURATION DISTRIBUTION", plotOutput("durPlot",  height = 320)),
          box(width = 6, title = "TIME PATTERN",          plotOutput("timePlot", height = 320))
        ),
        fluidRow(
          box(width = 7, title = "SESSION COMPARISON",    DTOutput("sessTable")),
          box(width = 5, title = "BEHAVIOR FREQUENCIES",  DTOutput("freqTable"))
        )
      ),
      tabItem(tabName = "session",
        fluidRow(
          valueBoxOutput("vb_score",    width = 4),
          valueBoxOutput("vb_drowsy",   width = 4),
          valueBoxOutput("vb_seatbelt", width = 4)
        ),
        fluidRow(
          box(width = 8, title = "EAR TIMELINE", plotOutput("earPlot")),
          box(width = 4, title = "TIME SHARE",   plotOutput("statePie"))
        ),
        fluidRow(
          box(width = 12, title = "VIOLATIONS & REMINDERS",
              DTOutput("violTable"),
              helpText("reliable = FALSE: seatbelt / hands-on-wheel detection is still too",
                       "weak, so those rows don't count for the score."))
        ),
        fluidRow(
          box(width = 12, title = "CONFIDENCE BY (STATE, SOURCE)", DTOutput("confTable"))
        )
      ),
      tabItem(tabName = "weekly",
        fluidRow(
          box(width = 12, title = "WEEKLY SUMMARY",
              DTOutput("weeklyTable"),
              helpText("The seatbelt and hands-off columns are only a rough indication."))
        )
      )
    )
  })

  # ---------------------------------------------------------------------------
  # Reactive chain (all guarded by auth)
  # ---------------------------------------------------------------------------
  session_data <- reactive({
    req(isTRUE(auth()), input$session_id, nzchar(input$session_id),
        input$session_id %in% my_sessions())
    tryCatch(load_session(input$session_id), error = function(e) {
      showNotification(conditionMessage(e), type = "error", duration = 8)
      NULL
    })
  })

  meta <- reactive({
    s <- session_data(); req(s)
    session_meta(s$events)
  })

  violations <- reactive({
    s <- session_data(); m <- meta(); req(s, m)
    driver_violations(s$events, session_length_s = m$session_length_s)
  })

  score <- reactive({
    v <- violations(); m <- meta(); req(v, m)
    safety_score(v, m$session_length_s)
  })

  # ---------------------------------------------------------------------------
  # Session-analysis outputs (registered once)
  # ---------------------------------------------------------------------------
  output$vb_score <- renderValueBox({
    sc <- score(); m <- meta(); req(m)
    if (is.null(sc) || length(sc) == 0 || is.na(sc)) {
      return(valueBox("N/A", "SAFETY SCORE", color = "black", icon = icon("car")))
    }
    color <- if (sc >= 80) "green" else if (sc >= 50) "yellow" else "red"
    valueBox(paste0(sc, "/100"), "SAFETY SCORE", color = color, icon = icon("car"))
  })

  output$vb_drowsy <- renderValueBox({
    s <- session_data(); m <- meta(); req(s, m)
    ts  <- time_share(s$events, m$session_length_s)
    pct <- if (is.null(ts) || nrow(ts) == 0) 0 else {
      x <- ts$pct[ts$state == "Drowsy"]; if (length(x) == 0) 0 else x[1]
    }
    valueBox(paste0(pct, "%"), "DROWSY TIME",
             color = "orange", icon = tags$i(CLOSED_EYE_SVG))
  })

  output$vb_seatbelt <- renderValueBox({
    s <- session_data(); req(s)
    pct <- round(100 * seatbelt_compliance(s$samples), 1)
    txt <- if ("No Seatbelt" %in% UNRELIABLE) "not reliable"
           else if (length(pct) == 0 || is.na(pct)) "not checked"
           else paste0(pct, "%")
    valueBox(txt, "SEATBELT", color = "aqua", icon = icon("shield"))
  })

  output$violTable <- renderDT({
    v <- violations(); req(v)
    if (nrow(v) == 0) return(datatable(data.frame(note = "No violations in this session."),
                                       rownames = FALSE, options = list(dom = "t")))
    keep <- intersect(
      c("priority", "behavior", "n_events", "total_duration_s",
        "max_duration_s", "severity", "reminder", "escalated", "reliable"),
      names(v))
    datatable(v[, keep, drop = FALSE], rownames = FALSE,
              options = list(pageLength = 20, dom = "t", scrollX = TRUE))
  })

  output$confTable <- renderDT({
    s <- session_data(); req(s)
    datatable(confidence_by_source(s$samples), rownames = FALSE,
              options = list(pageLength = 20, dom = "t", scrollX = TRUE))
  })

  output$earPlot <- renderPlot({
    s <- session_data(); m <- meta(); req(s, m)
    sam <- s$samples[!is.na(s$samples$ear), ]
    if (nrow(sam) == 0) return(invisible())
    par(bg = "#111b2e", fg = "#e2e8f0",
        col.axis = "#94a3b8", col.lab = "#e2e8f0",
        col.main = "#f59e0b", font.main = 2, mar = c(4, 4, 3, 1))
    ylim <- range(c(sam$ear, m$close_thresh), na.rm = TRUE)
    plot(sam$time_s, sam$ear, type = "n",
         xlab = "Session time (s)", ylab = "EAR",
         main = "EAR TIMELINE", ylim = ylim)
    grid(col = "#1f2c44", lty = 1)
    lines(sam$time_s, sam$ear, col = "#64748b", lwd = 1)
    cols <- STATE_COL[sam$state]; cols[is.na(cols)] <- "#94a3b8"
    points(sam$time_s, sam$ear, pch = 16, cex = 0.7, col = cols)
    if (!is.na(m$close_thresh))
      abline(h = m$close_thresh, lty = 2, lwd = 2, col = "#ef4444")
    present <- intersect(names(STATE_COL), unique(sam$state))
    if (length(present))
      legend("topright", legend = present, col = STATE_COL[present],
             pch = 16, bty = "n", text.col = "#e2e8f0", cex = 0.8)
  })

  output$statePie <- renderPlot({
    s <- session_data(); m <- meta(); req(s, m)
    ts <- time_share(s$events, m$session_length_s)
    if (is.null(ts) || nrow(ts) == 0) return(invisible())

    ts <- ts[order(-ts$duration_s), ]
    cols <- STATE_COL[ts$state]; cols[is.na(cols)] <- "#94a3b8"

    op <- par(no.readonly = TRUE)
    on.exit({ par(op); layout(1) }, add = TRUE)

    layout(matrix(1:2, nrow = 1), widths = c(1.7, 1.3))

    par(bg = "#111b2e", fg = "#e2e8f0",
        col.main = "#f59e0b", font.main = 2,
        mar = c(1, 1, 2, 1))
    pie(ts$pct,
        labels = rep("", nrow(ts)),
        col    = cols,
        border = "#0b1220",
        radius = 0.9)

    par(mar = c(1, 0, 1, 1))
    plot.new()
    legend("left",
           legend   = paste0(ts$state, "  ", ts$pct, "%"),
           fill     = cols,
           border   = NA,
           bty      = "n",
           text.col = "#e2e8f0",
           cex      = 0.75,
           y.intersp = 1.15)
  })

  # Toast the top violation reminder when a session loads
  observeEvent(violations(), {
    v <- violations()
    if (!is.null(v) && nrow(v) > 0)
      showNotification(top_reminder(v), type = "warning", duration = 5)
  }, ignoreInit = FALSE)

  # ---------------------------------------------------------------------------
  # SESSIONS tab
  # ---------------------------------------------------------------------------
  sessions_overview <- reactive({
    req(isTRUE(auth()))
    sids <- my_sessions()
    if (length(sids) == 0) return(data.frame())
    rows <- lapply(sids, function(sid) tryCatch({     # an unreadable session is left out
      s <- load_session(sid)
      m <- session_meta(s$events)
      v <- driver_violations(s$events, m$session_length_s)
      data.frame(
        session_id    = sid,
        driver_id     = m$driver_id,
        date          = as.character(m$date),
        duration_min  = round(m$session_length_s / 60, 1),
        safety_score  = safety_score(v, m$session_length_s),
        drowsy_events = sum(s$events$behavior == "Drowsy", na.rm = TRUE),
        total_events  = nrow(s$events),
        stringsAsFactors = FALSE
      )
    }, error = function(e) NULL))
    do.call(rbind, rows)
  })

  output$sessionList <- renderDT({
    ov <- sessions_overview()
    if (is.null(ov) || nrow(ov) == 0)
      return(datatable(data.frame(note = "No sessions yet. Press START SESSION."),
                       rownames = FALSE, options = list(dom = "t")))
    datatable(ov, selection = "single", rownames = FALSE,
              options = list(pageLength = 20, dom = "t", scrollX = TRUE))
  })

  observeEvent(input$sessionList_rows_selected, {
    req(isTRUE(auth()))
    idx <- input$sessionList_rows_selected
    if (length(idx) != 1) return()
    ov  <- sessions_overview()
    sid <- ov$session_id[idx]
    updateSelectInput(session, "session_id", selected = sid)
    show_tab(session, "session")
  })

  # ---------------------------------------------------------------------------
  # FLEET · STATS tab
  # ---------------------------------------------------------------------------
  all_events <- reactive({
    req(isTRUE(auth()))
    ev <- load_all_events()
    ev <- ev[ev$session_id %in% my_sessions(), ]
    validate(need(nrow(ev) > 0, "No sessions yet."))
    ev
  })

  simple_table <- function(x, n = 10) {
    datatable(x, rownames = FALSE,
              options = list(pageLength = n, dom = "t", scrollX = TRUE))
  }

  output$sessTable <- renderDT(simple_table(session_comparison(all_events()), n = 50))
  output$freqTable <- renderDT(simple_table(behavior_frequency(all_events())))
  output$freqPlot  <- renderPlot(plot_frequency(all_events()))
  output$ratePlot  <- renderPlot(plot_session_rates(all_events()))
  output$durPlot   <- renderPlot(plot_durations(all_events()))
  output$timePlot  <- renderPlot(plot_time_pattern(all_events()))

  # ---------------------------------------------------------------------------
  # WEEKLY tab
  # ---------------------------------------------------------------------------
  output$weeklyTable <- renderDT({
    req(isTRUE(auth()))
    events_all <- all_events()
    weekly <- build_weekly_summary(events_all)
    validate(need(nrow(weekly) > 0, "No sessions yet."))
    weekly <- weekly_trend(weekly)
    drop <- intersect(c("seatbelt_delta", "improved_seatbelt"), names(weekly))
    if (length(drop)) weekly[drop] <- NULL
    datatable(weekly, options = list(pageLength = 10, scrollX = TRUE))
  })
}

shinyApp(ui, server)
