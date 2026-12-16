# ============================================================================
# charts.R  —  Base-R charts (needs analysis.R loaded first)
# ============================================================================
BLUE <- "#257de0"; INK <- "#191919"; GREY <- "#666666"

plot_frequency <- function(events) {
  bf <- behavior_frequency(events)
  if (nrow(bf) == 0) return(invisible())
  bf <- bf[order(bf$n), ]
  par(mar = c(4, 9, 3, 2), col.axis = GREY, col.lab = GREY, col.main = INK)
  barplot(bf$n, names.arg = bf$behavior, horiz = TRUE, las = 1,
          col = BLUE, border = NA,
          main = "Number of unsafe events per behavior",
          xlab = "Events (all sessions)")
}

plot_session_rates <- function(events) {
  sc <- session_comparison(events)
  if (nrow(sc) == 0) return(invisible())
  x <- seq_len(nrow(sc))
  par(mar = c(4, 4, 3, 2), col.axis = GREY, col.lab = GREY, col.main = INK)
  plot(x, sc$per_minute, pch = 16, cex = 1.5, col = BLUE,
       xaxt = "n", xlab = "Session", ylab = "Events per minute",
       ylim = c(0, max(sc$ci_high, na.rm = TRUE) * 1.1),
       main = "Unsafe events per minute (with 95% CI)")
  axis(1, at = x, labels = sc$session_id)
  segments(x, sc$ci_low, x, sc$ci_high, col = BLUE, lwd = 2)
}

plot_durations <- function(events) {
  set.seed(1)
  d <- events[events$behavior %in% UNSAFE_STATES, ]
  if (nrow(d) == 0) return(invisible())
  meds <- tapply(d$duration_s, d$behavior, median)
  ord  <- order(meds)
  d$behavior <- factor(d$behavior, levels = names(meds)[ord])
  x <- pmax(d$duration_s, 0.05)
  y <- as.numeric(d$behavior) + runif(nrow(d), -0.2, 0.2)
  par(mar = c(4, 9, 3, 2), col.axis = GREY, col.lab = GREY, col.main = INK)
  plot(x, y, log = "x", pch = 16, cex = 1.5, col = rgb(0.15, 0.49, 0.88, 0.45),
       yaxt = "n", ylab = "", xlab = "Seconds (log scale)",
       main = "Duration of each event (black line = median)")
  axis(2, at = seq_along(levels(d$behavior)),
       labels = levels(d$behavior), las = 1)
  med_ord <- meds[ord]
  for (i in seq_along(med_ord)) {
    m <- pmax(med_ord[i], 0.05)
    segments(m, i - 0.35, m, i + 0.35, lwd = 2, col = INK)
  }
}

plot_time_pattern <- function(events) {
  main <- events[events$behavior %in% MAIN_STATES, ]
  if (nrow(main) == 0) return(invisible())
  lims <- do.call(rbind, lapply(split(main, main$session_id), function(g) {
    data.frame(session_id = g$session_id[1],
               t0 = min(g$session_time_s),
               t1 = max(g$session_time_s + g$duration_s))
  }))
  grid <- do.call(rbind, lapply(seq_len(nrow(lims)), function(i) {
    r <- lims[i, ]
    mins <- seq(floor(r$t0 / 60), floor(r$t1 / 60))
    data.frame(session_id = r$session_id, minute = mins,
               exposure_s = pmin(r$t1, (mins + 1) * 60) - pmax(r$t0, mins * 60))
  }))
  grid <- grid[grid$exposure_s >= 1, ]

  unsafe <- events[events$behavior %in% UNSAFE_STATES, ]
  unsafe$minute <- floor(unsafe$session_time_s / 60)
  agg <- if (nrow(unsafe)) aggregate(list(n = unsafe$session_id),
                                     by = list(session_id = unsafe$session_id, minute = unsafe$minute),
                                     FUN = length) else
         data.frame(session_id = character(), minute = numeric(), n = integer())
  g <- merge(grid, agg, by = c("session_id", "minute"), all.x = TRUE)
  g$n[is.na(g$n)] <- 0

  tot <- aggregate(g[, c("n", "exposure_s")], by = list(minute = g$minute), FUN = sum)
  cnt <- aggregate(g$session_id, by = list(minute = g$minute),
                   FUN = function(x) length(unique(x)))
  names(cnt)[2] <- "sessions"
  tot <- merge(tot, cnt, by = "minute")
  tot$rate <- 60 * tot$n / tot$exposure_s
  tot <- tot[tot$sessions >= 2, ]
  tot$minute <- tot$minute + 1
  if (nrow(tot) == 0) return(invisible())

  par(mar = c(4, 4, 3, 2), col.axis = GREY, col.lab = GREY, col.main = INK)
  plot(tot$minute, tot$rate, type = "b", pch = 16, col = BLUE, lwd = 1.5,
       xlab = "Minute of the session", ylab = "Events per minute",
       main = "Unsafe events during the session")
}

save_all_charts <- function(dir = OUT_DIR) {
  dir.create(dir, showWarnings = FALSE, recursive = TRUE)
  ev <- load_all_events()
  for (nm in c("frequency", "session_rates", "durations", "time_pattern")) {
    png(file.path(dir, paste0(nm, ".png")), 1400, 800, res = 150)
    get(paste0("plot_", nm))(ev)
    dev.off()
  }
}