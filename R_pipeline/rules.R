# ============================================================================
# rules.R  —  Violations table + safety score
# ============================================================================
source(Filter(file.exists, c("paths.R", "R_pipeline/paths.R", "../paths.R"))[1])

rule_catalogue <- data.frame(
  behavior         = c("No Seatbelt", "Unauthorized Driver", "Drowsy",
                       "Using Phone", "Hands Off Wheel", "Drinking",
                       "Smoking", "No Face", "Distracted",
                       "Unknown Driver", "Eating", "Login Mismatch"),
  severity         = c(5, 5, 4, 4, 4, 3, 3, 2, 2, 2, 1, 5),
  escalate_after_s = c(30, 0, 10, 5, 5, 3, 5, 5, 5, 10, NA, 0),
  reminder         = c("Please fasten your seatbelt before driving.",
                       "This driver was not confirmed — stop the car.",
                       "You seem drowsy — pull over and take a break.",
                       "Put the phone away while driving.",
                       "Keep your hands on the wheel.",
                       "Do not drink while driving.",
                       "Do not smoke while driving.",
                       "Camera cannot see your face — adjust the camera.",
                       "Keep your eyes on the road.",
                       "New face detected — the first driver must confirm.",
                       "Avoid eating while driving.",
                       "The face does not match the login — sign in with your own account."),
  stringsAsFactors = FALSE)

UNRELIABLE <- c("No Seatbelt", "Hands Off Wheel")

valid_length <- function(x) length(x) == 1 && !is.na(x) && x > 0

driver_violations <- function(events, session_length_s) {
  if (is.null(events) || nrow(events) == 0) return(data.frame())
  ev <- events[events$behavior %in% rule_catalogue$behavior, ]
  if (nrow(ev) == 0) return(data.frame())

  out <- do.call(rbind, lapply(split(ev, ev$behavior), function(g) {
    data.frame(behavior        = g$behavior[1],
               n_events         = nrow(g),
               total_duration_s = round(sum(g$duration_s, na.rm = TRUE), 1),
               max_duration_s   = round(max(g$duration_s, na.rm = TRUE), 1),
               alerts_fired     = sum(g$alert_triggered, na.rm = TRUE))
  }))
  i <- match(out$behavior, rule_catalogue$behavior)
  out$severity         <- rule_catalogue$severity[i]
  out$escalate_after_s <- rule_catalogue$escalate_after_s[i]
  out$reminder         <- rule_catalogue$reminder[i]
  out$escalated        <- ifelse(is.na(out$escalate_after_s),
                                 out$alerts_fired > 0,
                                 out$max_duration_s >= out$escalate_after_s)
  out$duration_share   <- if (valid_length(session_length_s))
                            round(out$total_duration_s / session_length_s, 3) else NA_real_
  out$reliable         <- !(out$behavior %in% UNRELIABLE)
  out <- out[order(-as.integer(out$reliable), -out$severity, -out$total_duration_s), ]
  out$priority <- seq_len(nrow(out))
  out
}

safety_score <- function(violations, session_length_s) {
  if (!valid_length(session_length_s)) return(NA_real_)
  if (is.null(violations) || nrow(violations) == 0) return(100)
  v <- violations[violations$reliable, ]
  round(max(0, 100 - sum(v$severity * v$duration_share * 10, na.rm = TRUE)), 1)
}

top_reminder <- function(violations) {
  if (is.null(violations) || !any(violations$reliable)) return("All clear — drive safe.")
  violations$reminder[1]
}