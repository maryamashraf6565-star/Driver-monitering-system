# ============================================================================
# analysis.R  —  Per-session and fleet-wide analysis (base R)
# ============================================================================
source(Filter(file.exists, c("paths.R", "R_pipeline/paths.R", "../paths.R"))[1])

# --- Load one session (both CSVs) -------------------------------------------
load_session <- function(session_id, dir = DATA_DIR) {
  sp <- file.path(dir, paste0(session_id, "_samples.csv"))
  ep <- file.path(dir, paste0(session_id, "_events.csv"))
  if (!file.exists(sp)) stop("Missing: ", sp)
  if (!file.exists(ep)) stop("Missing: ", ep)

  s <- read_clean(sp); e <- read_clean(ep)
  if (nrow(s) == 0 || nrow(e) == 0) stop("Session ", session_id, " has no data.")
  s$date          <- as.Date(s$date)
  s$session_start <- as.POSIXct(s$session_start)
  s$timestamp     <- s$session_start + s$time_s
  e$date          <- as.Date(e$date)
  e$session_start <- as.POSIXct(e$session_start)
  e$timestamp     <- as.POSIXct(e$timestamp)
  list(samples = s, events = merge_interruptions(e))
}

# --- All events files (sessions in SESSIONS) --------------------------------
load_all_events <- function(dir = DATA_DIR) {
  files <- file.path(dir, sprintf("%s_events.csv", list_sessions()))
  if (length(files) == 0) return(data.frame())
  do.call(rbind, lapply(files, read_clean))
}

# --- Session metadata -------------------------------------------------------
session_meta <- function(events) {
  sid  <- events$session_id[1]
  info <- load_session_info()
  row  <- info[info$session_id == sid, ]
  lens <- session_lengths(events, info)
  list(session_id       = sid,
       driver_id        = if (nrow(row)) row$driver_id[1] else events$driver_id[1],
       session_length_s = lens$session_length_s[lens$session_id == sid][1],
       date             = events$date[1],
       close_thresh     = if (nrow(row) && "close_thresh" %in% names(row))
                            as.numeric(row$close_thresh[1]) else NA_real_)
}

# --- % of time per main state (denominator = session_length_s) -------------
time_share <- function(events, session_length_s) {
  ev <- events[events$behavior %in% MAIN_STATES, ]
  g  <- split(ev$duration_s, ev$behavior)
  out <- data.frame(state      = names(g),
                    duration_s = round(sapply(g, sum, na.rm = TRUE), 1))
  out$pct <- round(100 * out$duration_s / session_length_s, 1)
  out[order(-out$duration_s), ]
}

validate_time_share <- function(events, session_length_s, tol = 0.5) {
  total <- sum(events$duration_s[events$behavior %in% MAIN_STATES], na.rm = TRUE)
  if (abs(total - session_length_s) > tol)
    warning(sprintf("Main states sum (%.1f) != Session_Length_s (%.1f)",
                    total, session_length_s))
  total
}

# --- Confidence, grouped by (state, source) ---------------------------------
confidence_by_source <- function(samples) {
  d <- samples[!is.na(samples$confidence), ]
  d$state_source <- ifelse(is.na(d$state_source) | d$state_source == "",
                           "(none)", d$state_source)
  g <- split(d$confidence, paste(d$state, d$state_source, sep = "|"))
  do.call(rbind, lapply(names(g), function(k) {
    v <- g[[k]]; kv <- strsplit(k, "\\|")[[1]]
    data.frame(state = kv[1], state_source = kv[2], n = length(v),
               conf_mean   = round(mean(v),   3),
               conf_median = round(median(v), 3),
               conf_min    = round(min(v),    3),
               conf_max    = round(max(v),    3))
  }))
}

# --- Seatbelt compliance ----------------------------------------------------
seatbelt_compliance <- function(samples) {
  chk <- samples$seatbelt[!is.na(samples$seatbelt) & samples$seatbelt %in% c("On", "Off")]
  if (length(chk) == 0) return(NA_real_)
  mean(chk == "On")
}

# --- Fleet: frequency of unsafe behaviors -----------------------------------
behavior_frequency <- function(events) {
  ev <- events[events$behavior %in% UNSAFE_STATES, ]
  if (nrow(ev) == 0) return(data.frame())
  g <- split(ev$duration_s, ev$behavior)
  out <- data.frame(behavior = names(g),
                    n        = sapply(g, length),
                    total_s  = round(sapply(g, sum),    1),
                    median_s = round(sapply(g, median), 2))
  out$pct <- round(100 * out$n / sum(out$n), 1)
  out[order(-out$n), ]
}

# --- Fleet: rate per minute with Poisson CI ---------------------------------
session_comparison <- function(events) {
  by_sess <- do.call(rbind, lapply(split(events, events$session_id), function(g) {
    u <- g$behavior %in% UNSAFE_STATES
    data.frame(session_id    = g$session_id[1],
               unsafe_events = sum(u),
               unsafe_s      = sum(g$duration_s[u], na.rm = TRUE))
  }))
  out <- merge(by_sess, session_lengths(events), by = "session_id",
               all.x = TRUE, sort = FALSE)
  out$minutes    <- round(out$session_length_s / 60, 2)
  out$per_minute <- round(60 * out$unsafe_events / out$session_length_s, 2)
  out$ci_low     <- round(60 * qchisq(0.025, 2 * out$unsafe_events)     / 2 / out$session_length_s, 2)
  out$ci_high    <- round(60 * qchisq(0.975, 2 * out$unsafe_events + 2) / 2 / out$session_length_s, 2)
  out$unsafe_pct <- round(100 * out$unsafe_s / out$session_length_s, 1)
  out$unsafe_s   <- NULL
  out$session_length_s <- NULL

  info <- load_session_info()
  cols <- intersect(c("session_id", "driver_id", "lighting", "location"), names(info))
  if (length(cols) > 1) out <- merge(out, info[, cols], by = "session_id", all.x = TRUE)

  out[order(-out$per_minute), ]
}