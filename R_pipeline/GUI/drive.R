# ============================================================================
# drive.R  —  Connects the login to the sessions: who may see what, start / stop,
#             live video. Every running session has its own files (app/live_view.py).
# ============================================================================
LIVE_DIR     <- file.path(Sys.getenv("LOCALAPPDATA", file.path(ROOT, "data")), "dms_live")

# Programs started by this dashboard, shared by everybody who is logged in: a camera is
# already "in use" in the seconds before its session appears in LIVE_DIR.
LAUNCHED <- new.env()
LAUNCHED$list <- list()

# Driver_ID of every session (session_info.csv; a crashed session: first row of its samples)
session_owner <- function(ids) {
  info  <- load_session_info()
  owner <- as.character(info$driver_id)[match(ids, info$session_id)]
  for (i in which(is.na(owner))) {
    row <- read_clean(file.path(DATA_DIR, paste0(ids[i], "_samples.csv")), nrows = 1)
    if (nrow(row)) owner[i] <- as.character(row$driver_id[1])
  }
  owner
}

is_admin <- function(user) !is.null(user) && identical(user$role, "admin")

# Admin: all sessions. Driver: only their own. The sessions running now are left out.
sessions_for <- function(user, running_ids = NULL) {
  ids <- setdiff(list_sessions(), running_ids)
  if (is.null(user)) return(character(0))
  if (is_admin(user)) return(ids)
  ids[session_owner(ids) %in% user$driver_id & !is.na(user$driver_id)]
}

# The same rule for the sessions running now (and so for their cameras)
live_for <- function(user, running) {
  if (is.null(user)) return(list())
  if (is_admin(user)) return(running)
  Filter(function(s) isTRUE(s$driver_id == user$driver_id), running)
}

# named IDs for the admin's driver list: "D1 - Omar" = "D1"
driver_choices <- function() {
  d <- drivers_table()
  setNames(d$driver_id, ifelse(is.na(d$nickname), d$driver_id,
                               paste(d$driver_id, "-", d$nickname)))
}

# Cameras this user may start: the admin all, a driver the shared ones and their own
camera_choices <- function(user = list(role = "admin")) {
  d <- cameras_table()
  if (!is_admin(user)) d <- d[is.na(d$driver_id) | d$driver_id %in% user$driver_id, ]
  setNames(trimws(d$source), d$camera_name)
}

# "rtsp://name:password@10.0.0.5" -> "rtsp://***@10.0.0.5"
hide_login <- function(source) sub("//[^/@]*@", "//***@", source)

camera_name <- function(source) {
  cams <- camera_choices()
  hit  <- names(cams)[cams == source]
  if (length(hit)) hit[1] else hide_login(source)
}

# All sessions running now: list(S12 = list(session_id, driver_id, source, pid, ...), ...)
# The process is checked too: the files of a killed session are deleted here.
running_sessions <- function() {
  runs <- list()
  for (f in sort(list.files(LIVE_DIR, pattern = "^[A-Za-z0-9_-]+\\.json$", full.names = TRUE))) {
    s <- tryCatch(suppressWarnings(jsonlite::fromJSON(f)), error = function(e) NULL)
    if (is.null(s$pid)) next
    alive <- tryCatch({
      p <- ps::ps_handle(as.integer(s$pid))
      ps::ps_is_running(p) && grepl("python", ps::ps_name(p), ignore.case = TRUE)
    }, error = function(e) FALSE)
    if (alive) runs[[s$session_id]] <- s
    else unlink(Sys.glob(sub("json$", "*", f)))
  }
  runs
}

# Drivers and cameras that cannot start now (running, or just being started)
busy_now <- function() {
  LAUNCHED$list <- Filter(function(x) x$process$is_alive(), LAUNCHED$list)
  all <- c(unname(running_sessions()), LAUNCHED$list)
  list(drivers = unique(as.character(unlist(lapply(all, `[[`, "driver_id")))),
       cameras = unique(as.character(unlist(lapply(all, `[[`, "source")))))
}

# Runs app/main.py for this driver; the video goes to the LIVE tab, not to a window.
# Messages of the app go to data/app_log_D1.txt
app_log <- function(driver_id) file.path(ROOT, "data", paste0("app_log_", driver_id, ".txt"))

start_drive <- function(driver_id, source) {
  python <- Filter(file.exists, file.path(ROOT, ".venv", c("Scripts/python.exe", "bin/python")))[1]
  if (is.na(python)) stop("Python is not installed in .venv. Run setup.ps1 first.")
  p <- processx::process$new(python, c("-u", file.path(ROOT, "app", "main.py"), "--no-window",
                                       "--location", "car", "--driver", driver_id,
                                       paste0("--source=", source)),
                             wd = ROOT, stdout = app_log(driver_id), stderr = "2>&1",
                             cleanup = FALSE)      # closing the dashboard does not kill the session
  launch <- list(driver_id = driver_id, source = source, process = p)
  LAUNCHED$list <- c(LAUNCHED$list, list(launch))
  launch
}

# "stop" = save everything and close, "ok" = I am OK (SPACE), "wheel" = learn the wheel area again
send_command <- function(session_id, command) {
  stopifnot(command %in% c("stop", "ok", "wheel"))
  file.create(file.path(LIVE_DIR, paste0(session_id, ".", command)))
}

# ---- Live video -------------------------------------------------------------
# The newest frame as text for an <img>; NULL if there is none yet
live_frame <- function(session_id) {
  f <- file.path(LIVE_DIR, paste0(session_id, ".jpg"))
  tryCatch({
    raw <- suppressWarnings(readBin(f, "raw", n = file.size(f)))
    if (length(raw)) paste0("data:image/jpeg;base64,", gsub("\n", "", jsonlite::base64_enc(raw)))
  }, error = function(e) NULL)
}

# Opens a tab. The menu is created after the login, so shinydashboard does not select a tab
# itself: the script below waits until the menu is there and clicks it.
show_tab <- function(session, tab) session$sendCustomMessage("show_tab", tab)

LIVE_JS <- tags$script(HTML("
  function showTab(tab, tries) {
    var link = document.querySelector('a[href=\\'#shiny-tab-' + tab + '\\']');
    if (link && document.getElementById('shiny-tab-' + tab)) link.click();
    else if (tries > 0) setTimeout(function() { showTab(tab, tries - 1); }, 100);
  }
  Shiny.addCustomMessageHandler('show_tab', function(tab) { showTab(tab, 50); });
  Shiny.addCustomMessageHandler('live_frame', function(m) {
    var img = document.getElementById('live_' + m.id);
    if (!img) return;
    img.src = m.src;
    img.style.display = 'block';
    img.nextElementSibling.style.display = 'none';
  });
  function liveCommand(id, command) {
    Shiny.setInputValue('live_command', {id: id, command: command}, {priority: 'event'});
  }
  // SPACE = I am OK, for the driver's own session (and it must not press a focused button)
  document.addEventListener('keydown', function(e) {
    var own = document.querySelector('.live-own');
    if (e.code !== 'Space' || !own || own.offsetParent === null) return;
    if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    e.preventDefault();
    if (document.activeElement) document.activeElement.blur();
    if (!e.repeat) liveCommand(own.dataset.id, 'ok');
  });
"))

live_card <- function(s, user, wide = FALSE) {
  button <- function(label, command, ic, class = "btn-default")
    tags$button(type = "button", class = paste("btn", class), style = "margin-right:8px;",
                onclick = sprintf("liveCommand('%s','%s')", s$session_id, command), icon(ic), label)
  who <- if (nzchar(s$nickname %||% "")) paste(s$driver_id, "-", s$nickname) else s$driver_id
  box(width = if (wide) 8 else 6, title = paste0("● ", s$session_id, " · ", who),
    div(class = if (!is_admin(user)) "live-own", `data-id` = s$session_id,
      tags$img(id = paste0("live_", s$session_id), alt = paste("Live camera of", who),
               style = "display:none; width:100%; border-radius:4px;"),
      div(style = "padding:80px 0; text-align:center; color:#94a3b8;",
          "Loading the models and the camera ...")),
    helpText(paste0("Camera: ", camera_name(s$source), " · started ", s$started)),
    button("I AM OK", "ok", "check", "btn-primary"),
    button("LEARN WHEEL AGAIN", "wheel", "sync"),
    button("STOP SESSION", "stop", "stop")
  )
}
