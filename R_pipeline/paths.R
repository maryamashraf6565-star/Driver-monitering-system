# ============================================================================
# paths.R  —  Paths, constants, CSV cleaning, session helpers
# ============================================================================

# snake_case column names (base-R replacement for janitor::clean_names)
clean_names <- function(df) {
  n <- tolower(names(df))
  n <- gsub("[^a-z0-9]+", "_", n)
  names(df) <- gsub("^_+|_+$", "", n)
  df
}

read_clean <- function(path, ...) {
  clean_names(read.csv(path, stringsAsFactors = FALSE,
                       na.strings = c("", "NA"), ...))
}

# Walk up until data/raw/ is found
find_project_root <- function(start = getwd(), max_up = 10) {
  p <- normalizePath(start, winslash = "/", mustWork = FALSE)
  for (i in seq_len(max_up)) {
    if (dir.exists(file.path(p, "data", "raw"))) return(p)
    parent <- dirname(p); if (parent == p) break; p <- parent
  }
  stop("No data/raw found upward from ", start)
}

ROOT      <- find_project_root()
DATA_DIR  <- file.path(ROOT, "data", "raw")
INFO_FILE <- file.path(ROOT, "data", "session_info.csv")
OUT_DIR   <- file.path(ROOT, "outputs")
R_DIR     <- file.path(ROOT, "R_pipeline")
GUI_DIR   <- file.path(R_DIR, "GUI")

SESSIONS      <- NULL
MAIN_STATES   <- c("Normal", "Drowsy", "Distracted", "Using Phone",
                   "Eating", "Drinking", "Smoking", "No Face")
UNSAFE_STATES <- setdiff(MAIN_STATES, c("Normal", "No Face"))

# --- Join split pieces of the same unsafe behavior --------------------------
MAX_GAP_S <- 1
merge_interruptions <- function(events, max_gap = MAX_GAP_S) {
  per_session <- function(ev) {
    ev <- ev[order(ev$session_time_s), ]
    main <- which(ev$behavior %in% MAIN_STATES)
    end  <- ev$session_time_s + ev$duration_s
    keep <- rep(TRUE, nrow(ev))
    open <- NA; gap <- integer(0)
    for (i in main) {
      if (!ev$behavior[i] %in% UNSAFE_STATES) { gap <- c(gap, i); next }
      if (!is.na(open) && ev$behavior[i] == ev$behavior[open] &&
          ev$session_time_s[i] - end[open] < max_gap) {
        end[open]                  <- end[i]
        ev$duration_s[open]        <- end[i] - ev$session_time_s[open]
        ev$alert_triggered[open]   <- ev$alert_triggered[open] | ev$alert_triggered[i]
        keep[c(gap, i)]            <- FALSE
      } else open <- i
      gap <- integer(0)
    }
    ev[keep, ]
  }
  if (nrow(events) == 0) return(events)
  do.call(rbind, lapply(split(events, events$session_id), per_session))
}

# --- session_info.csv + session_length_s ------------------------------------
load_session_info <- function(path = INFO_FILE) {
  if (!file.exists(path)) return(data.frame(session_id = character()))
  info <- read_clean(path)
  info$session_id <- as.character(info$session_id)
  info[!duplicated(info$session_id, fromLast = TRUE), ]
}

session_lengths <- function(events, info = load_session_info()) {
  main <- events[events$behavior %in% MAIN_STATES, ]
  sums <- aggregate(list(sum_states = main$duration_s),
                    by = list(session_id = main$session_id),
                    FUN = sum, na.rm = TRUE)
  if (!"session_length_s" %in% names(info)) info$session_length_s <- rep(NA_real_, nrow(info))
  out <- merge(sums, info[, c("session_id", "session_length_s")],
               by = "session_id", all.x = TRUE, sort = FALSE)
  out$session_length_s <- ifelse(is.na(as.numeric(out$session_length_s)),
                                 out$sum_states, as.numeric(out$session_length_s))
  out[, c("session_id", "session_length_s")]
}

# --- Sessions that have both CSVs -------------------------------------------
list_sessions <- function() {
  s <- list.files(DATA_DIR, pattern = "_samples\\.csv$")
  e <- list.files(DATA_DIR, pattern = "_events\\.csv$")
  ids <- sort(intersect(sub("_samples\\.csv$", "", s),
                        sub("_events\\.csv$",  "", e)))
  if (is.null(SESSIONS)) ids[grepl("^S", ids)] else intersect(ids, SESSIONS)
}