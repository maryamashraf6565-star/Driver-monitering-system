# ============================================================================
# weekly_summary.R  —  Week-over-week aggregation (base R)
# ============================================================================
source(Filter(file.exists, c("paths.R", "R_pipeline/paths.R", "../paths.R"))[1])

# Monday of the week containing date d
week_floor_monday <- function(d) {
  as.Date(d) - (as.integer(format(d, "%u")) - 1)
}

build_weekly_summary <- function(events_all) {
  # somebody else drove with this login: the session says nothing about the driver
  mismatch   <- unique(events_all$session_id[events_all$behavior == "Login Mismatch"])
  events_all <- events_all[!events_all$session_id %in% mismatch, ]
  if (nrow(events_all) == 0) return(data.frame())

  info   <- load_session_info()
  owners <- if (nrow(info) > 0) {
    d <- info[, c("session_id", "driver_id")]; names(d)[2] <- "owner"; d
  } else data.frame(session_id = character(), owner = character())

  # Step 1: one row per session
  sessions <- do.call(rbind, lapply(split(events_all, events_all$session_id), function(g) {
    g <- g[order(g$session_time_s), ]
    data.frame(session_id   = g$session_id[1],
               first_driver = g$driver_id[1],
               date         = as.Date(g$date[1]))
  }))
  sessions <- merge(sessions, owners, by = "session_id", all.x = TRUE, sort = FALSE)
  sessions <- merge(sessions, session_lengths(events_all, info),
                    by = "session_id", all.x = TRUE, sort = FALSE)
  sessions$driver_id <- ifelse(is.na(sessions$owner), sessions$first_driver, sessions$owner)
  sessions$week      <- week_floor_monday(sessions$date)

  # Step 2: per-week sessions
  pws <- do.call(rbind, lapply(split(sessions, paste(sessions$week, sessions$driver_id, sep = "|")),
    function(g) data.frame(week = g$week[1], driver_id = g$driver_id[1],
                           sessions = nrow(g),
                           total_s  = sum(g$session_length_s, na.rm = TRUE))))
  pws$total_drive_min <- round(pws$total_s / 60, 1)

  # Step 3: per-week behavior counts
  ev <- events_all[!grepl("^Guest_", events_all$driver_id), ]
  ev$driver_id <- NULL
  ev <- merge(ev, sessions[, c("session_id", "driver_id", "week")], by = "session_id")
  pwb <- do.call(rbind, lapply(split(ev, paste(ev$week, ev$driver_id, sep = "|")), function(g) {
    b <- g$behavior; d <- g$duration_s
    data.frame(week                = g$week[1],
               driver_id           = g$driver_id[1],
               drowsy_events       = sum(b == "Drowsy",       na.rm = TRUE),
               drowsy_min          = round(sum(d[b == "Drowsy"],       na.rm = TRUE) / 60, 1),
               phone_events        = sum(b == "Using Phone",  na.rm = TRUE),
               seatbelt_off_events = sum(b == "No Seatbelt",  na.rm = TRUE),
               seatbelt_off_min    = round(sum(d[b == "No Seatbelt"], na.rm = TRUE) / 60, 1),
               hands_off_events    = sum(b == "Hands Off Wheel", na.rm = TRUE),
               distracted_events   = sum(b == "Distracted",   na.rm = TRUE),
               eating_events       = sum(b == "Eating",       na.rm = TRUE),
               drinking_events     = sum(b == "Drinking",     na.rm = TRUE),
               smoking_events      = sum(b == "Smoking",      na.rm = TRUE),
               no_face_events      = sum(b == "No Face",      na.rm = TRUE),
               belt_off_s          = sum(d[b == "No Seatbelt"], na.rm = TRUE),
               alerts_fired        = sum(g$alert_triggered,   na.rm = TRUE))
  }))

  out <- merge(pws, pwb, by = c("week", "driver_id"), all.x = TRUE)
  out$drowsy_per_hour  <- round(3600 * out$drowsy_events / out$total_s, 1)
  out$seatbelt_off_pct <- round(100 * out$belt_off_s / out$total_s, 1)
  out$total_s <- NULL; out$belt_off_s <- NULL
  out
}

weekly_trend <- function(weekly) {
  weekly <- weekly[order(weekly$driver_id, weekly$week), ]
  weekly$drowsy_delta   <- ave(weekly$drowsy_per_hour,  weekly$driver_id,
                               FUN = function(x) c(NA, diff(x)))
  weekly$seatbelt_delta <- ave(weekly$seatbelt_off_pct, weekly$driver_id,
                               FUN = function(x) c(NA, diff(x)))
  weekly$improved_drowsy   <- weekly$drowsy_delta   < 0
  weekly$improved_seatbelt <- weekly$seatbelt_delta < 0
  weekly
}